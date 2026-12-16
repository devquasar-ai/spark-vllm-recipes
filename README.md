# spark-vllm-recipes

Community recipes for running large models on NVIDIA DGX Spark clusters with
[spark-vllm-docker](https://github.com/eugr/spark-vllm-docker). Each recipe was run and measured
on real hardware; its header documents why it's configured the way it is.

*Not affiliated with NVIDIA, DeepSeek or the spark-vllm-docker project.*

## Recipes

| Recipe | Model | Hardware | Notes |
|---|---|---|---|
| [`2x-spark-pair/qwen4-35b-a3b-nvfp4-tp2.yaml`](recipes/2x-spark-pair/qwen4-35b-a3b-nvfp4-tp2.yaml) | [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | 2x DGX Spark, direct 200G cable | TP=2, NVFP4 KV cache, MTP k=3, 1M context, ~50–54 tok/s |
| [`4x-spark-cluster/deepseek-v4.1-flash-1214-tp4-lan.yaml`](recipes/4x-spark-cluster/deepseek-v4.1-flash-1214-tp4-lan.yaml) | [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | 4x DGX Spark, **no 200G switch** (10 GbE) | TP=4, DSpark k=7, 1M context, engram tables on NVMe |

## DeepSeek-V4.1-Flash-1214 on 4x DGX Spark over 10 GbE

For four Sparks without a 200G QSFP switch. The upstream 4x recipe assumes all four can reach
each other over RoCE; this one runs NCCL over TCP on the 10 GbE port instead.

**Measured (December 2026):**

| | |
|---|---|
| Single stream | 24.5–27 tok/s code, ~18 explanations, ~12.6 open chat |
| 16 parallel streams | ~110 tok/s sustained total |
| Time to first token | ~0.5 s short prompt, ~5 s at 6k tokens |
| Context | 1,048,576 tokens; ~15M tokens of KV cache cluster-wide |
| Memory per Spark | 74.2 GiB weights, 16.0 GiB KV cache, ~16 GiB free |

The 10 GbE link is the bottleneck through **latency, not bandwidth**: ~12% of the link is
used during decode, but each of the ~550 sequential all-reduce hops per step costs ~0.3 ms
through the kernel TCP stack. RDMA between all four Sparks (a 200G switch, or a switchless
ring) should be several times faster.

### Requirements

- 4x DGX Spark on a shared 10 GbE network, with passwordless SSH from the head node
- spark-vllm-docker with the B12X image (`./build-and-copy.sh --exp-b12x`, which pulls a
  prebuilt image and copies it to the other nodes)
- The model in the Hugging Face cache **on every node**:
  `hf download deepseek-ai/DeepSeek-V4.1-Flash-1214` (~510 GB), or download once and copy
  `~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214` to the others
- ~520 GB free disk per node; the engram tables (~203 GB) are read from local NVMe at runtime

### Run

```bash
cd spark-vllm-docker
cp /path/to/spark-vllm-recipes/recipes/4x-spark-cluster/deepseek-v4.1-flash-1214-tp4-lan.yaml \
   recipes/4x-spark-cluster/
cp /path/to/spark-vllm-recipes/env/tp4-lan.env.example .env.tp4   # then fill in your IPs
./run-recipe.sh recipes/4x-spark-cluster/deepseek-v4.1-flash-1214-tp4-lan.yaml \
    --config .env.tp4 --no-ray -d --name dsv41tp4
```

The API comes up on the head node at `http://<head-ip>:8000/v1`, model name `dsv41-flash`.
Expect 15–30 minutes on the first start while the B12X kernels calibrate (cached afterwards,
~5 minutes on later starts).

### Tuning notes

- **`num_speculative_tokens: 7`** was the best of a 1–11 sweep on this setup. Re-sweep if your
  network differs: the optimum shifts when the per-step cost changes.
- **`max_num_seqs: 16`** costs nothing for a single user and gives ~4x total throughput under
  load. Raising it triggers a new one-time kernel calibration.
- **With a 200G switch**, remove `NCCL_IB_DISABLE` and set `VLLM_ENABLE_ROCE_ALLREDUCE=1`,
  which turns this into the upstream recipe.

## Qwen4-35B-A3B-NVFP4 on a 2x DGX Spark pair

For two Sparks joined by a direct 200G QSFP cable. It's upstream's single-node
`qwen4-35b-a3b-nvfp4.yaml` stretched to TP=2, which gives a bigger KV pool and faster decode.

**Measured:** ~50–54 tok/s single-stream decode (vs ~35 on one Spark), a 3.83M-token KV pool
at `gpu_memory_utilization` 0.4 (3.65x the full 1,048,576 context), 5/5 needles at 163K
tokens.

**Requirements:**
- Two Sparks with a direct CX7 cable, addressed (MTU 9000), with passwordless SSH between them
- The `vllm/vllm-openai:qwen4` image (the recipe pulls it); Qwen4 MoE isn't in vLLM main yet
- The mods `use-official-vllm` and `fix-cake-qsa-sm121`, both shipped with spark-vllm-docker.
  The second makes the NVFP4 KV cache work on the Spark's compute capability 12.1; the first
  start JIT-compiles its kernels (cached in `~/.cache/flashinfer`).

```bash
cd spark-vllm-docker
cp /path/to/spark-vllm-recipes/recipes/2x-spark-pair/qwen4-35b-a3b-nvfp4-tp2.yaml recipes/2x-spark-pair/
cp /path/to/spark-vllm-recipes/env/pair-200g.env.example .env.pair   # then fill in your IPs
./run-recipe.sh recipes/2x-spark-pair/qwen4-35b-a3b-nvfp4-tp2.yaml --config .env.pair \
    -d -- --served-model-name qwen4-35b-a3b
```

Ready in ~4 minutes once the kernels are cached; API at `http://<head-ip>:8000/v1`.
