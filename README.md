# GPT-OSS from scratch

Reimplementing GPT-OSS step by step. Each notebook pairs the theory with
small PyTorch examples, a reusable implementation and tests. The focus is
on understanding each operation, with benchmarks where optimization matters.

Each phase has a theory chapter and numbered week folders.

## Contents

- `phase_1_dense_transformer/`
  - `phase_1_theory.pdf` — theory and equations for the phase
  - `week_1_attention_rope/` — causal multi-head attention, RoPE
  - `week_2_rmsnorm_mlp_block/` — RMSNorm, the gated MLP (SwiGLU), and the
    pre-norm transformer block that wires all four pieces together
- [`phase_2_gpt_oss_architecture/`](phase_2_gpt_oss_architecture/README.md)
  - [Phase 2 theory](phase_2_gpt_oss_architecture/phase_2_theory.pdf) — architecture and equations
  - Week 1 · [Grouped-query attention](phase_2_gpt_oss_architecture/week_1_grouped_query_attention/01_grouped_query_attention.ipynb) — shared keys and values, a causal attention layer and seven tests
- `handbook/`
  - [Theory handbook](handbook/theory_handbook.pdf) — all phases and appendices
  - [Reading list](handbook/reading_list.pdf) — references [R1]–[R38]

## Setup

Install [uv](https://docs.astral.sh/uv/) and run these commands from the repository root.

```sh
uv sync --locked
uv run --locked jupyter lab
```

Open a notebook with the project kernel and run the cells in order.

### Platform compatibility

The repository selects Python 3.12. The table describes the current lockfile.
The notebooks can run on CPU. Device checks also use CUDA or Apple MPS
when available.

| Platform | Verification |
|---|---|
| macOS 14 or later on Apple silicon | The notebooks ran on macOS 26.5.2 with CPU and MPS. The locked packages also resolved for macOS 14. |
| Linux with glibc, x86-64 or ARM64 | The locked packages resolved for both architectures. The x86-64 check included glibc 2.28. |
| Windows x86-64 | The locked packages resolved for 64-bit Intel and AMD processors. |

A resolution check confirms that uv can select prebuilt packages for the
target. Linux and Windows execution remains unverified. The current lockfile
lacks a complete set of compatible wheels for Intel Macs, macOS 13 on Apple
silicon, 32-bit or ARM64 Windows, and musl-based Linux on x86-64.

To preview package selection on your machine without changing the environment,
run `uv sync --locked --dry-run --no-build`. The Linux environment includes
NVIDIA dependencies even when running on CPU.

## License

MIT
