# Phase 2 · GPT-OSS architecture

[Repository overview](../README.md) · [Theory chapter](phase_2_theory.pdf) · [Phase 1 attention](../phase_1_dense_transformer/week_1_attention_rope/01_attention.ipynb)

## Week 1 · Grouped-query attention

[Open the worked notebook](week_1_grouped_query_attention/01_grouped_query_attention.ipynb)

If six query heads share two sets of keys and values, how many vectors
does each token contribute to the output projection? Follow query head 4
from its first dot product to its two coordinates in the merged tensor.

The notebook uses four tokens and a model width of eight. Each query head
produces two features. Merging the six heads gives 12 features per token,
which the final projection maps back to eight.

### What the tests check

| Test | What to look for |
|---|---|
| 1. Walkthrough | The class reproduces the attention probabilities and projected outputs using identical parameters. |
| 2. KV sharing | Shifting value head 1 affects query heads 3, 4 and 5 before the output projection. |
| 3. Causality | Changing the final token leaves earlier outputs and the other sequence unchanged. |
| 4. Grouped attention | PyTorch's grouped attention agrees with the worked example. |
| 5. Multi-head attention | Equal head counts recover the Phase 1 case. |
| 6. Input limits | Short prefixes agree with the full run and invalid inputs raise errors. |
| 7. Gradients | The input and every projection receive finite gradients on the selected device. |

## Roadmap

The next step is to change which keys a query may see. The later topics
build on this first layer.

| Weeks | Topic |
|---|---|
| 2–3 | Sliding windows, attention sinks, split-half RoPE, YaRN and the complete attention branch |
| 4–5 | Modified SwiGLU, top-k routing, the expert mixture and routing diagnostics |
| 6 | The transformer block, a small decoder and a fixed-batch learning check |

The [theory chapter](phase_2_theory.pdf) covers grouped-query attention
in §2.1, the remaining attention mechanisms in §§2.2–2.4 and the mixture
of experts in §§2.5–2.7. KV caching comes later in Phase 8, §8.5 of the
[full handbook](../handbook/theory_handbook.pdf).

## Reference points

The small dimensions are teaching choices. Compare the architecture with [OpenAI’s PyTorch implementation](https://github.com/openai/gpt-oss/blob/main/gpt_oss/torch/model.py) and the [GPT-OSS-20B configuration](https://huggingface.co/openai/gpt-oss-20b/blob/main/original/config.json) when checking conventions and model settings.
