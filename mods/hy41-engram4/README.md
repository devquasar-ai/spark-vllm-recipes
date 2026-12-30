# hy41-engram4

Lets the vLLM in the official `vllm/vllm-openai:hy41-flash` image read Hy4.1-flash checkpoints with **4-bit Engram tables**, like
[DevQuasar/tencent.Hy4.1-flash-NVFP4](https://huggingface.co/DevQuasar/tencent.Hy4.1-flash-NVFP4). vLLM itself reads BF16 and FP8 tables.

`engram_fp4_embedding: true` in the model's `text_config` turns it on. Each table row of 96 values is stored as

| Tensor | Type | Shape |
|---|---|---|
| `embedding.weight` | U8, two E2M1 values per byte, low half first | rows x 48 |
| `embedding.weight_scale` | FP8 E4M3, one scale per 16 values | rows x 6 |
| `embedding.weight_scale_inv` | BF16, one scale per row | rows |

and a value is `e2m1 * weight_scale * weight_scale_inv`. The lookup kernel unpacks the rows it gathers. BF16 and FP8 tables work as before.

The files in `files/` replace four files of `vllm/models/hy_v4_flash`. `run.sh` first checks the hashes of the originals (`original.sha256`)
and stops if the vLLM version is a different one.

License: Apache-2.0, like vLLM (`LICENSE-Apache-2.0`).
