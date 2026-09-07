# GPT-OSS from scratch

Reimplementing GPT-OSS step by step. Theory and PyTorch side by side, in
fully executed, tested notebooks. Code is written for understanding, not
speed — optimized only where it matters, with both versions benchmarked.

Each phase folder holds the phase's theory (PDF) and one folder per weekly
release of notebooks. New releases roughly bi-weekly.

## Contents

- `phase_1_dense_transformer/`
  - `phase_1_theory.pdf` — theory and equations for the phase
  - `week_1_attention_rope/` — causal multi-head attention, RoPE
  - `week_2_rmsnorm_mlp_block/` — RMSNorm, the gated MLP (SwiGLU), and the
    pre-norm transformer block that wires all four pieces together
- `handbook/`
  - `theory_handbook.pdf` — the complete theory and equations handbook
    (all phases + appendices); each phase folder carries just its chapter
  - `reading_list.pdf` — the full reference list ([R1]–[R38]) cited
    throughout the theory

## Setup

Requires [uv](https://docs.astral.sh/uv/):

```bash
uv sync
uv run jupyter lab
```

## License

MIT
