"""How a dataset prompt is given to the target model: the same user turn for every example, then
the prompt as the beginning of the assistant's answer, left open so that the model continues it.

With Qwen3 and thinking disabled, "The capital of Japan is" is rendered as (one line, cut here)

    <|im_start|>user\\nContinue the text.<|im_end|>\\n
    <|im_start|>assistant\\n<think>\\n\\n</think>\\n\\nThe capital of Japan is

(16 tokens before the prompt, which are tokenized exactly as the prompt alone). The dataset files
keep the prompt alone: this format is applied when the model reads it, with
`procom.activations.extract_activations(..., continue_final_message=True)` or
`tokenize_prompt(..., continue_final_message=True)`. The reasons for this format are in
CONTEXTE.md (§2, "Format des prompts du jeu").
"""

from __future__ import annotations

# The user turn of every example. Changing it changes every activation: do not.
USER_INSTRUCTION = "Continue the text."


def to_conversation(prompt: str) -> list[dict[str, str]]:
    """The conversation for one dataset prompt: the fixed user turn, then the prompt as the
    assistant's answer (to be left open, with continue_final_message=True)."""
    return [
        {"role": "user", "content": USER_INSTRUCTION},
        {"role": "assistant", "content": prompt},
    ]
