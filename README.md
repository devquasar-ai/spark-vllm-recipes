# spark-vllm-recipes

Community recipes for running large models on NVIDIA DGX Spark clusters with
[spark-vllm-docker](https://github.com/eugr/spark-vllm-docker). Each recipe was run and measured
on real hardware; its header documents why it's configured the way it is.

*Not affiliated with NVIDIA, DeepSeek or the spark-vllm-docker project.*

## Recipes

| Recipe | Model | Hardware | Notes |
|---|---|---|---|
| [`2x-spark-pair/qwen4-35b-a3b-nvfp4-tp2.yaml`](recipes/2x-spark-pair/qwen4-35b-a3b-nvfp4-tp2.yaml) | [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | 2x DGX Spark, direct 200G cable | TP=2, NVFP4 KV cache, MTP k=3, 1M context, ~50–54 tok/s |
| [`4x-spark-cluster/glm-5.4-nvfp4-tp4-ring.yaml`](recipes/4x-spark-cluster/glm-5.4-nvfp4-tp4-ring.yaml) | [DevQuasar/zai-org.GLM-5.4-BF16-NVFP4](https://huggingface.co/DevQuasar/zai-org.GLM-5.4-BF16-NVFP4) | 4x DGX Spark, **switchless 200G RDMA ring** | TP=4, 262K context, text only, prebuilt vLLM PR image plus a mod; proof of concept, ~9 tok/s |
| [`4x-spark-cluster/deepseek-v4.1-flash-1214-tp4-ring.yaml`](recipes/4x-spark-cluster/deepseek-v4.1-flash-1214-tp4-ring.yaml) | [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | 4x DGX Spark, **switchless 200G RDMA ring** (4 QSFP56 cables) | TP=4, DSpark k=7, 1M context, vision; **~66 tok/s single, ~216 sustained at 16** |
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
ring) is several times faster: see the next section.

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

## DeepSeek-V4.1-Flash-1214 on 4x DGX Spark over a switchless 200G ring

Four QSFP56 cables, no switch: Port0 of each Spark to Port1 of the next, back to the first. NCCL's
ring all-reduce only ever talks to its two neighbours, and each neighbour is at the other end of a
cable, so stock NCCL runs at full cable speed. Opposite Sparks have no cable, which is why the recipe
forces the ring algorithm and lazy connection (details in its header).

**Measured (December 2026), same model and settings as the 10 GbE recipe:**

| | 10 GbE (TCP) | 200G ring (RDMA) | |
|---|---|---|---|
| Single stream, mean of code/explain/chat | 18.4 tok/s | **65.9 tok/s** (83 on code) | 3.6× |
| Time to first token, short prompt | ~0.5 s | **~0.2 s** | 2.5× |
| 16 streams, sustained total | ~110 tok/s | **~216 tok/s** | 2× |
| 4-way all-reduce, 64 KB | 1549 µs | **58.7 µs** | 26× |
| Per cable | – | 195.5 Gb/s, 1.45 µs | |

**Setup:**

1. Power the Sparks off, cable the loop, power on (a port cabled while running can stay slow until a reboot).
2. Address the ring with spark-vllm-docker's helper, nodes listed in cable order (dry run first, then `--yes`):
   ```bash
   ./setup-cluster.sh --topology ring --env-file .env.ring --dry-run <n1> <n2> <n3> <n4>
   ```
   It writes `.env.ring` (see [`env/tp4-ring.env.example`](env/tp4-ring.env.example)) and can undo itself with `--restore`.
3. Check each cable: `ib_write_bw` on both PCIe halves at once should give ~98 + 98 Gb/s.
4. Launch from the first node:
   ```bash
   ./run-recipe.sh recipes/4x-spark-cluster/deepseek-v4.1-flash-1214-tp4-ring.yaml \
       --config .env.ring --no-ray -d --name dsv41ring
   ```
   The log should show NCCL 2.30 or newer and all four RoCE devices.

Credit: the ring settings follow the NVIDIA developer-forum write-up "Switchless 4× DGX Spark at TP=4
with Stock NCCL", and the addressing is spark-vllm-docker's `setup-cluster.sh --topology ring`.

## GLM-5.4 NVFP4 on 4x DGX Spark over a switchless 200G ring

A proof that the 442.6 GB [NVFP4 checkpoint](https://huggingface.co/DevQuasar/zai-org.GLM-5.4-BF16-NVFP4)
runs on four Sparks. Weights take 100 GiB of each node's memory, so the KV cache is stored in 4 bits and
split over the nodes to reach 262K context. It is not tuned for speed.

**Measured (December 2026):**

| | |
|---|---|
| Single stream decode | 8.5–9.0 tok/s |
| Time to first token | ~0.5–0.9 s short prompt, ~10 s at 4K tokens, ~39 s at 15K, ~12.5 min at 257K |
| Context | 262,144 tokens, up to 32 parallel requests; 268,580 tokens of KV cache |
| Memory per Spark | 100.4 GiB weights; 2.2 GiB free on the first node at the lowest point, 3.3 GiB or more on the others |
| Startup | ~6 minutes |

Parallel requests, with ~510-token prompts and 256 tokens of output, all started together:

| Users | Per user, 262K | Total, 262K | First token, 262K | Per user, 16K option | Total, 16K option |
|---:|---:|---:|---:|---:|---:|
| 1 | 8.6 tok/s | 8.2 tok/s | 1.6 s | 10.2 tok/s | 9.8 tok/s |
| 2 | 8.0 | 14.9 | 2.4 s | 8.8 | 16.6 |
| 4 | 6.8 | 24.7 | 3.8 s | 6.9 | 25.9 |
| 8 | 4.6 | 33.1 | 6.4 s | 5.1 | 37.9 |
| 16 | 2.8 | 39.7 | 11.4 s | 3.5 | 50.3 |
| 32 | 2.0 | 53.3 | 21.8 s | 2.5 | 69.5 |

Per user is the mean decode speed after the first token. Total is all output tokens over the whole run, including the time spent reading prompts. All requests share one KV cache.

Checked with short math, code and tool-call prompts, and with 3 facts hidden in 4K, 16K, 60K and 257K-token
prompts (all found). No quality benchmark has been run. Images, video and speculative decoding (MTP) are off.
For short prompts, the header of the recipe lists options for a 16K-context setup that is faster (~10 tok/s, ~615 tok/s prompt processing).

**Setup:**

1. Cable and address the ring as in steps 1–3 of the DeepSeek ring section above.
2. The image needs no action: the recipe pulls
   [`devquasarai/vllm-glm54-dgx-spark:pr77220-f7cfc345-sm121`](https://hub.docker.com/r/devquasarai/vllm-glm54-dgx-spark)
   (arm64, 27 GB) and copies it to the other nodes. GLM-5.4 is not in vLLM main yet, so it is a build of
   [PR #77220](https://github.com/vllm-project/vllm/pull/77220). To build it yourself, run this and add
   `--container vllm-glm54` to the launch command:
   ```bash
   ./build-and-copy.sh -t vllm-glm54 --vllm-repo https://github.com/JaredforReal/vllm.git \
       --vllm-ref f7cfc345b990792972fa1fbde2c08fbc2e52ae18 --flashinfer-ref v0.7.4 --gpu-arch 12.1a
   ```
3. Put the model in the Hugging Face cache **on every node**: `hf download DevQuasar/zai-org.GLM-5.4-BF16-NVFP4`
   once, then copy `~/.cache/huggingface/hub/models--DevQuasar--zai-org.GLM-5.4-BF16-NVFP4` to the others.
4. Stop everything else that uses memory on the Sparks, then launch from the first node:
   ```bash
   cd spark-vllm-docker
   cp -r /path/to/spark-vllm-recipes/mods/glm54-sm12x mods/
   cp /path/to/spark-vllm-recipes/recipes/4x-spark-cluster/glm-5.4-nvfp4-tp4-ring.yaml recipes/4x-spark-cluster/
   ./run-recipe.sh recipes/4x-spark-cluster/glm-5.4-nvfp4-tp4-ring.yaml \
       --config .env.ring --no-ray -d --name glm54ring
   ```

The API comes up at `http://<head-ip>:8000/v1`, model name `glm-5.4`.

[`mods/glm54-sm12x`](mods/glm54-sm12x) is required: it adds sparse attention kernels that run on the
Spark, fixes per-layer quantization for GLM-5.4's looped layers, and reads this checkpoint's scale tensors
with the right type (without it the output is gibberish). Its README lists each change. The attention
kernels are from [tonyd2wild/glm-5.4-int4-int8mix-4x-dgx-spark](https://github.com/tonyd2wild/glm-5.4-int4-int8mix-4x-dgx-spark) (Apache-2.0).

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
