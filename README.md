# LLM Activation Sparsity Analysis with Oracle Activations: A Research and Experimental Project

> What does an LLM lose when its activations are made sparse? We ask an *Activation Oracle*,
> an LLM that can read another LLM's activations, to tell us in natural language.

PROCOM project by Momo, Raph, Max and Léo.

## The idea

**Activation sparsity** methods speed up inference by zeroing out part of the LLM's activations. We know
how to measure their overall cost (perplexity, accuracy), but not **which information** disappears, nor
**in which layers**. We study one of them, **TEAL** (Liu et al., 2025,
[arXiv:2408.14690](https://arxiv.org/abs/2408.14690)), on Qwen3-8B.

**Activation Oracles** (Karvonen et al., 2025, [arXiv:2512.15674](https://arxiv.org/abs/2512.15674),
following LatentQA) are LLMs trained to read a model's activations and answer questions about
what they contain ("What topic is the text about?", "What is the answer to the calculation?"...).

Our idea: **query the oracle on the dense activations, then on the sparse activations**, and look at
what changes. If the oracle can no longer recover a piece of information after sparsification, the
method has erased it.

## How we go about it

```
prompt ──► target LLM ──► dense activations ─────────────► oracle ──► dense answer
                     └──► TEAL ──► sparse activations ───► oracle ──► sparse answer
                                                                    comparison ◄──┘
```

1. **Dataset**: prompts grouped by theme (facts, context, calculation, predictable text...) and, for
   each theme, questions to ask the oracle.
2. **Extraction**: PyTorch hooks that capture the target LLM's activations, layer by layer.
3. **Sparsification**: TEAL, which zeroes the small inputs of the 7 linear projections of each layer
   (`q`, `k`, `v`, `o`, `gate`, `up`, `down`). The thresholds are those published for Qwen3-8B-Base by
   RoShift ([arXiv:2611.20549](https://arxiv.org/abs/2611.20549)), in `RoShift_thresholds/`. A quick test
   found that they also work on Qwen3-8B (`notebooks/test_base_thresholds.ipynb`).
   The code is in `src/procom/sparsity/`, with a demo in `notebooks/tutorial_teal_sparsity.ipynb`.
   `scripts/aobench_sparsity_sweep.py` runs the oracle's benchmark (AObench) on the sparse model.
4. **Querying the oracle** on the dense and sparse versions, and checking its reliability on sparse
   activations, which it never saw during training.
5. **Analysis**: layer × theme heatmaps of the information loss, compared with standard measures
   (KL divergence between dense and sparse outputs, activation patching).

**Research questions**
- Silent losses: when the output stays correct, does the oracle still lose signals such as missing
  information, backtracking or sycophancy, or the intermediate steps of a multi-hop reasoning?
- Where does the error start: when the sparse model is wrong, was the concept erased in the middle layers,
  or does the wording degrade at the end of the network?
- What is cut: can the oracle describe the difference between dense and sparse activations?

A lack of correlation between the oracle and the standard metrics would also be a result.


## Installation (once)

The environment is managed by **[uv](https://docs.astral.sh/uv/)**: `pyproject.toml` lists the dependencies,
`uv.lock` pins every version (including indirect dependencies) and `.python-version` sets Python 3.11.
So everyone has exactly the same environment.

1. Install uv:
   - macOS / Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh`
   - Windows (PowerShell): `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
2. Clone and install:
   ```bash
   git clone <repo-url>
   cd <project-name>
   uv sync          # creates .venv/ with the right Python version and the exact versions from the lock
   uv run python scripts/check_env.py
   uv run pre-commit install   # automatic formatting before each commit
   ```

uv downloads Python 3.11 itself if needed. No need to activate the venv: prefix commands with `uv run`
(or `source .venv/bin/activate` if you prefer).

## torch and CUDA

- **Linux / Windows**: torch is installed from the PyTorch **CUDA 12.6** index (see `[tool.uv.sources]`
  in `pyproject.toml`). Works with a recent NVIDIA driver (≥ 560); without a GPU, torch still runs on CPU.
- **macOS**: standard torch (CPU + MPS on Apple silicon).
- To change the CUDA version (e.g. `cu128` on a school server), change the index URL **in the
  repo**, rerun `uv lock`, and commit: never run `pip install torch` by hand.

## Team rules

- Adding a library: `uv add <package>` (or `uv add --dev <package>` for a tool), then **commit
  `pyproject.toml` and `uv.lock` together**.
- After a `git pull` that changes `uv.lock`: `uv sync`.
- Never use `pip install` in the project (except on Colab).
- Data, activations and model weights do not go into Git (see `.gitignore` and `data/README.md`).
- One branch per task, then a pull request to `main`.

## Structure

```
src/procom/
  oracle/        # loading and querying the Activation Oracle (Max, Léo)
  activations/   # activation extraction via PyTorch hooks (Max, Léo)
  dataset/       # prompt themes and questions asked to the oracle (Raph, Momo)
  sparsity/      # TEAL sparsity (Raph, Momo)
scripts/         # runnable scripts (uv run python scripts/...)
  slurm/         # jobs for the school GPU cluster: read its README.md first
notebooks/       # explorations (outputs stripped automatically by nbstripout)
configs/         # YAML config files for experiments
tests/           # uv run pytest
results/         # results of the experiments that are done
RoShift_thresholds/  # TEAL thresholds of Qwen3-8B-Base, one CSV per sparsity target
data/            # local only, not versioned
```

## Useful commands

```bash
uv run pytest            # tests
uv run ruff check .      # lint
uv run ruff format .     # formatting
uv run jupyter lab       # notebooks (after `uv add --dev jupyterlab`)
```
