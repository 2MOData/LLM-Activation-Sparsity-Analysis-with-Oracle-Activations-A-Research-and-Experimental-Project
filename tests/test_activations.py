"""Tests of the activation files. No model is loaded: they only use small random tensors.

The extraction itself (hooks on a real model) is checked in
notebooks/tutorial_saving_activations.ipynb, on a Colab GPU.
"""

import json
from types import SimpleNamespace

import pytest
import torch

from procom.activations import (
    PROJECT_LAYERS,
    Activations,
    adapters_disabled,
    load_activations,
    quantization_of,
    read_index,
    read_metadata,
    tokenize_prompt,
    uses_generation_prompt,
    write_activations,
    write_index,
)
from procom.activations.saving import _check_examples, _settings_match, last_positions
from procom.dataset.chat_format import USER_INSTRUCTION, to_conversation


def make_activations(layers=(16, 17, 18), n_tokens=30, n_positions=20, d_model=8):
    positions = last_positions(n_tokens, n_positions)
    acts = {layer: torch.randn(len(positions), d_model, dtype=torch.bfloat16) for layer in layers}
    metadata = {
        "id": "facts-001",
        "model": "Qwen/Qwen3-8B",
        "n_last_tokens": n_positions,
        "add_generation_prompt": False,
        "quantization": "none",
        "prompt": [{"role": "user", "content": "Hello"}],
        "extra": {"subject": "facts"},
    }
    return Activations(acts, torch.arange(n_tokens), positions, metadata)


def test_project_layers():
    assert PROJECT_LAYERS == tuple(range(16, 31))


def test_last_positions():
    assert last_positions(30, 20).tolist() == list(range(10, 30))
    assert last_positions(5, 20).tolist() == list(range(5))  # prompt shorter than 20 tokens
    assert last_positions(5, None).tolist() == list(range(5))
    with pytest.raises(ValueError):
        last_positions(5, 0)


def test_round_trip(tmp_path):
    original = make_activations()
    path = write_activations(tmp_path / "facts-001.safetensors", original)
    loaded = load_activations(path)
    assert loaded.layers == [16, 17, 18]
    for layer in original.layers:
        assert loaded.acts[layer].dtype == torch.bfloat16
        assert torch.equal(loaded.acts[layer], original.acts[layer])
    assert torch.equal(loaded.input_ids, original.input_ids)
    assert torch.equal(loaded.positions, original.positions)
    assert loaded.metadata["prompt"] == original.metadata["prompt"]
    assert loaded.metadata["extra"] == {"subject": "facts"}
    assert loaded.metadata["n_last_tokens"] == 20
    assert not (tmp_path / "facts-001.safetensors.tmp").exists()


def test_load_some_layers(tmp_path):
    path = write_activations(tmp_path / "a.safetensors", make_activations())
    assert load_activations(path, layers=[18, 16]).layers == [16, 18]
    with pytest.raises(KeyError):
        load_activations(path, layers=[19])


def test_index(tmp_path):
    for i, subject in enumerate(["facts", "calculation"]):
        activations = make_activations(n_tokens=10 + i)
        activations.metadata["id"] = f"{subject}-000"
        activations.metadata["extra"] = {"subject": subject}
        write_activations(tmp_path / f"{subject}-000.safetensors", activations)
    write_index(tmp_path)
    rows = read_index(tmp_path)
    assert [row["id"] for row in rows] == ["calculation-000", "facts-000"]
    assert rows[0]["subject"] == "calculation"
    assert rows[0]["n_tokens"] == 11 and rows[0]["n_positions"] == 11
    assert json.loads(json.dumps(rows))  # plain JSON
    assert read_metadata(tmp_path / "facts-000.safetensors")["layers"] == [16, 17, 18]


def test_check_examples():
    _check_examples([{"id": "a-1", "prompt": "x"}, {"id": "a-2", "prompt": "y"}])
    with pytest.raises(ValueError):
        _check_examples([{"id": "a", "prompt": "x"}, {"id": "a", "prompt": "y"}])
    with pytest.raises(ValueError):
        _check_examples([{"id": "a/b", "prompt": "x"}])
    with pytest.raises(ValueError):
        _check_examples([{"id": "a"}])


def test_quantization_of():
    plain = SimpleNamespace(config=SimpleNamespace())
    assert quantization_of(plain) == "none"
    int8 = SimpleNamespace(config=SimpleNamespace(quantization_config={"load_in_8bit": True}))
    assert quantization_of(int8) == "bitsandbytes-int8"


def test_uses_generation_prompt():
    user_last = [{"role": "user", "content": "Hi"}]
    assistant_last = user_last + [{"role": "assistant", "content": "Hello"}]
    assert uses_generation_prompt(user_last)  # AObench's rule
    assert not uses_generation_prompt(assistant_last)
    assert not uses_generation_prompt(user_last, add_generation_prompt=False)
    assert not uses_generation_prompt("raw text", add_generation_prompt=True)


class EchoTokenizer:
    """Renders a conversation as "role: content" lines, the final one left open on request, and
    tokenizes one id per character."""

    def __init__(self, strip_final=False):
        self.strip_final = strip_final  # stands for transformers versions that strip it

    def apply_chat_template(
        self, messages, tokenize, add_generation_prompt, continue_final_message, enable_thinking
    ):
        lines = [f"{m['role']}: {m['content']}" for m in messages]
        if continue_final_message:
            if self.strip_final:
                lines[-1] = lines[-1].rstrip()
            return "\n".join(lines)
        return "\n".join(lines) + "<end>" + ("\nassistant:" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens):
        return SimpleNamespace(input_ids=[ord(c) for c in text])


def test_tokenize_prompt_continue_final_message():
    tokenizer = EchoTokenizer()
    conversation = to_conversation("33 + 48 = ")
    ids = tokenize_prompt(tokenizer, conversation, continue_final_message=True)
    assert "".join(map(chr, ids)) == f"user: {USER_INSTRUCTION}\nassistant: 33 + 48 = "
    closed = "".join(map(chr, tokenize_prompt(tokenizer, conversation)))
    assert closed.endswith("<end>")  # default: the final message is closed

    with pytest.raises(ValueError, match="end of the final message"):
        tokenize_prompt(EchoTokenizer(strip_final=True), conversation, continue_final_message=True)
    with pytest.raises(ValueError, match="raw text"):
        tokenize_prompt(tokenizer, "33 + 48 = ", continue_final_message=True)
    with pytest.raises(ValueError, match="ending with the assistant"):
        tokenize_prompt(tokenizer, conversation[:1], continue_final_message=True)
    with pytest.raises(ValueError, match="incompatible"):
        tokenize_prompt(
            tokenizer, conversation, add_generation_prompt=True, continue_final_message=True
        )


def test_qwen3_dataset_chat_format():
    """The dataset format with the real Qwen3 tokenizer (only the tokenizer, skipped if absent)."""
    transformers = pytest.importorskip("transformers")
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            "Qwen/Qwen3-8B", local_files_only=True
        )
    except OSError:
        pytest.skip("Qwen3-8B tokenizer not in the Hugging Face cache")
    head = (
        f"<|im_start|>user\n{USER_INSTRUCTION}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    head_ids = tokenizer(head, add_special_tokens=False).input_ids
    assert len(head_ids) == 16
    for prompt in ["The capital of Japan is", "33 + 48 = "]:  # with a trailing space too
        ids = tokenize_prompt(tokenizer, to_conversation(prompt), continue_final_message=True)
        assert tokenizer.decode(ids) == head + prompt
        # The prompt is tokenized as alone, and the 3 tokens TEAL keeps dense are the template's
        assert ids == head_ids + tokenizer(prompt, add_special_tokens=False).input_ids
        assert tokenizer.decode(ids[:3]) == "<|im_start|>user\n"


def test_settings_of_files_before_continue_final_message(tmp_path):
    old = make_activations()  # metadata without continue_final_message, as files written before
    path = write_activations(tmp_path / "facts-001.safetensors", old)
    settings = {"n_last_tokens": 20, "add_generation_prompt": False}
    _settings_match(path, {**settings, "continue_final_message": False})
    with pytest.raises(ValueError, match="other settings"):
        _settings_match(path, {**settings, "continue_final_message": True})

    new = make_activations()
    new.metadata["continue_final_message"] = True
    path = write_activations(tmp_path / "facts-002.safetensors", new)
    assert read_metadata(path)["continue_final_message"] is True
    _settings_match(path, {**settings, "continue_final_message": True})


class TransformersAdapters:
    """Stands for a model whose LoRA was attached by transformers' `load_adapter` (AObench)."""

    _hf_peft_config_loaded = True

    def __init__(self):
        self.enabled = True

    def disable_adapters(self):
        self.enabled = False

    def enable_adapters(self):
        self.enabled = True


def test_adapters_disabled():
    model = TransformersAdapters()
    with adapters_disabled(model):
        assert not model.enabled
    assert model.enabled
    with pytest.raises(RuntimeError), adapters_disabled(model):
        raise RuntimeError
    assert model.enabled  # re-enabled after an error too
    with adapters_disabled(SimpleNamespace()):  # a model without adapters
        pass
