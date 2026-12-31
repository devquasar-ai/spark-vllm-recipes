# spark-vllm-recipes

Community recipes for running large models on NVIDIA DGX Spark clusters with
[spark-vllm-docker](https://github.com/eugr/spark-vllm-docker). Each recipe was run and measured
on real hardware; its header documents why it's configured the way it is.

*Not affiliated with NVIDIA, DeepSeek or the spark-vllm-docker project.*

## Recipes

| Recipe | Model | Hardware | Notes |
|---|---|---|---|
| [`2x-spark-pair/qwen4-35b-a3b-nvfp4-tp2.yaml`](recipes/2x-spark-pair/qwen4-35b-a3b-nvfp4-tp2.yaml) | [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | 2x DGX Spark, direct 200G cable | TP=2, NVFP4 KV cache, MTP k=3, 1M context, ~50–54 tok/s |
| [`2x-spark-pair/intellect-4-nvfp4-tp2.yaml`](recipes/2x-spark-pair/intellect-4-nvfp4-tp2.yaml) | [DevQuasar/PrimeIntellect.INTELLECT-4-NVFP4](https://huggingface.co/DevQuasar/PrimeIntellect.INTELLECT-4-NVFP4) | 2x DGX Spark, direct 200G cable | TP=2, MTP k=2, 1M context, prebuilt vLLM image plus a mod; **~39 tok/s single, ~252 total at 32 users** |
| [`2x-spark-pair/hy4.1-flash-nvfp4-tp2.yaml`](recipes/2x-spark-pair/hy4.1-flash-nvfp4-tp2.yaml) | [DevQuasar/tencent.Hy4.1-flash-NVFP4](https://huggingface.co/DevQuasar/tencent.Hy4.1-flash-NVFP4) | 2x DGX Spark, direct 200G cable | TP=2, DFly k=4, 1M context, images, 4-bit Engram tables, official vLLM image plus a mod; **~45 tok/s single, ~191 total at 32 users** |
| [`4x-spark-cluster/intellect-4-nvfp4-tp4-ring.yaml`](recipes/4x-spark-cluster/intellect-4-nvfp4-tp4-ring.yaml) | [DevQuasar/PrimeIntellect.INTELLECT-4-NVFP4](https://huggingface.co/DevQuasar/PrimeIntellect.INTELLECT-4-NVFP4) | 4x DGX Spark, **switchless 200G RDMA ring** | The same at TP=4; **~57 tok/s single, ~374 total at 32 users** |
| [`4x-spark-cluster/ling-3.3-flash-nvfp4-tp4-ring.yaml`](recipes/4x-spark-cluster/ling-3.3-flash-nvfp4-tp4-ring.yaml) | [DevQuasar/inclusionAI.Ling-3.3-flash-NVFP4](https://huggingface.co/DevQuasar/inclusionAI.Ling-3.3-flash-NVFP4) | 4x DGX Spark, switchless 200G ring | TP=4, DSpark k=5, 262K context, images, official vLLM nightly image plus a mod; **~44 tok/s single, ~107 total at 16 users** |
| [`4x-spark-cluster/glm-5.4-nvfp4-tp4-ring.yaml`](recipes/4x-spark-cluster/glm-5.4-nvfp4-tp4-ring.yaml) | [DevQuasar/zai-org.GLM-5.4-NVFP4](https://huggingface.co/DevQuasar/zai-org.GLM-5.4-NVFP4) | 4x DGX Spark, **switchless 200G RDMA ring** | TP=4, MTP k=3, 262K context, text only, prebuilt vLLM PR image plus a mod; **~21 tok/s single, ~62 total at 32 users** |
| [`4x-spark-cluster/glm-5.4-nvfp4-tp4-ring-vision.yaml`](recipes/4x-spark-cluster/glm-5.4-nvfp4-tp4-ring-vision.yaml) | [DevQuasar/zai-org.GLM-5.4-NVFP4](https://huggingface.co/DevQuasar/zai-org.GLM-5.4-NVFP4) | 4x DGX Spark, **switchless 200G RDMA ring** | The recipe above with **image input** (up to 4 images per request) |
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

A proof that the 428.4 GB [NVFP4 checkpoint](https://huggingface.co/DevQuasar/zai-org.GLM-5.4-NVFP4)
runs on four Sparks. Weights take 102 GiB of each node's memory, so the KV cache is stored in 4 bits and
split over the nodes to reach 262K context. MTP speculative decoding and CUDA graphs are on.

**Measured (December 2026):**

| | |
|---|---|
| Decode, one request | ~21.5 tok/s on average, 12.3 without MTP |
| Time to first token | ~0.5–1.5 s short prompt, ~12 s at 4K tokens; ~13 min at 257K |
| Context | 262,144 tokens, up to 32 parallel requests |
| KV cache | 264,371 tokens, 4-bit (`nvfp4_ds_mla`), split over the 4 Sparks |
| Memory per Spark | ~102 GiB weights; 4.0 GiB free on the first node at the lowest point with 32 users, 5.4 GiB or more on the others |
| Startup | ~6 minutes |

### Benchmarks

All at 262,144 tokens of context on four DGX Sparks. The recipe uses 3 MTP tokens.

**Parallel requests** (~510-token prompts, 256 tokens of output, all started together):

| Users | Per user | Total | First token | Total with 4 MTP tokens |
|---:|---:|---:|---:|---:|
| 1 | 13.9 tok/s | **12.8 tok/s** | 1.6 s | 13.2 tok/s |
| 2 | 10.8 tok/s | **19.2 tok/s** | 2.4 s | 18.5 tok/s |
| 4 | 7.4 tok/s | **25.8 tok/s** | 3.9 s | 25.6 tok/s |
| 8 | 5.5 tok/s | **36.6 tok/s** | 7.2 s | 32.5 tok/s |
| 16 | 3.7 tok/s | **47.1 tok/s** | 12.8 s | 44.5 tok/s |
| 32 | 2.6 tok/s | **62.2 tok/s** | 24.4 s | 57.8 tok/s |

Per user is the mean decode speed after the first token. Total is all output tokens over the whole run, including the time spent reading prompts. All requests share one KV cache.

**One user, by type of text** (decode speed, mean of two runs):

| Text | 3 MTP tokens | 4 MTP tokens |
|---|---:|---:|
| Prose | 17.8 tok/s | 17.3 tok/s |
| Code | 20.7 tok/s | 20.5 tok/s |
| Math | 22.4 tok/s | 20.8 tok/s |
| JSON | 25.2 tok/s | 24.7 tok/s |
| **Average** | **21.5** tok/s | **20.8** tok/s |

**MTP sweep** (single runs, 128 tokens of output for the totals, so small differences may be noise):

| MTP tokens | One user, average | 4 users, total | 8 users, total |
|---:|---:|---:|---:|
| off | 12.3 tok/s | – | – |
| 2 | 20.9 | 25.1 | 34.1 |
| **3 (default)** | 21.4 | 24.8 | 32.5 |
| 4 | 22.6 | 24.0 | 29.3 |
| 5 | 20.3 | 21.7 | 27.7 |
| 6 | 19.0 | 19.4 | 27.0 |
| 7 | 18.8 | 20.7 | 25.2 |

Checked with short math, code and tool-call prompts and a fact hidden in a 4K-token prompt, and
with 3 facts hidden in a 257K-token prompt (all found). No quality benchmark has been run.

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
3. Put the model in the Hugging Face cache **on every node**: `hf download DevQuasar/zai-org.GLM-5.4-NVFP4`
   once, then copy `~/.cache/huggingface/hub/models--DevQuasar--zai-org.GLM-5.4-NVFP4` to the others.
4. Stop everything else that uses memory on the Sparks, then launch from the first node:
   ```bash
   cd spark-vllm-docker
   cp -r /path/to/spark-vllm-recipes/mods/glm54-sm12x mods/
   cp /path/to/spark-vllm-recipes/recipes/4x-spark-cluster/glm-5.4-nvfp4-tp4-ring.yaml recipes/4x-spark-cluster/
   ./run-recipe.sh recipes/4x-spark-cluster/glm-5.4-nvfp4-tp4-ring.yaml \
       --config .env.ring --no-ray -d --name glm54ring
   ```

The API comes up at `http://<head-ip>:8000/v1`, model name `glm-5.4`.

**With images:** launch [`glm-5.4-nvfp4-tp4-ring-vision.yaml`](recipes/4x-spark-cluster/glm-5.4-nvfp4-tp4-ring-vision.yaml) instead; the setup is the same.
It keeps the 262K context and the text speed, and accepts up to 4 images per request (no video). Images are limited to
2,048 tokens each, because the first node has little memory left and prepares all incoming images at once. Avoid sending
many large images in parallel. Checked with simple images (shapes, an invoice, a chart, small text); no vision benchmark
has been run.

[`mods/glm54-sm12x`](mods/glm54-sm12x) is required: it adds sparse attention kernels that run on the
Spark, fixes per-layer quantization for GLM-5.4's looped layers, and lets vLLM load the NVFP4 MTP layer.
Its README lists each change. The attention
kernels are from [tonyd2wild/glm-5.4-int4-int8mix-4x-dgx-spark](https://github.com/tonyd2wild/glm-5.4-int4-int8mix-4x-dgx-spark) (Apache-2.0).

## INTELLECT-4 NVFP4 on 2x or 4x DGX Spark

The 170 GB [NVFP4 checkpoint](https://huggingface.co/DevQuasar/PrimeIntellect.INTELLECT-4-NVFP4) of INTELLECT-4 (284B, 13B active,
text only) with its full 1M context and MTP speculative decoding, on a directly cabled pair or a switchless ring of four.

**Measured (December 2026), 2 MTP tokens:**

| | 2x DGX Spark | 4x DGX Spark |
|---|---:|---:|
| Decode, one request (average of prose, code, math, JSON) | **39.0 tok/s** | **56.9 tok/s** |
| The same without MTP | 24.2 tok/s | 33.0 tok/s |
| 32 parallel requests, total | **252 tok/s** | **374 tok/s** |
| Context per request | 1,048,576 tokens | 1,048,576 tokens |
| KV cache (FP8) | 1.75M tokens | 5.75M tokens |
| Weights per Spark | ~81 GiB | ~41 GiB |
| Free memory per Spark, lowest point | 4 GiB | 28 GiB |
| 999K-token prompt | read in 18 min, then 35 tok/s | read in 16 min, then 41 tok/s |
| Startup | ~4 minutes | ~4 minutes |

**Parallel requests** (2 MTP tokens, ~510-token prompts, 256 tokens of output, all started together).

Four Sparks:

| Users | Per user | Total | First token |
|---:|---:|---:|---:|
| 1 | 52.5 tok/s | **47.9 tok/s** | 0.5 s |
| 2 | 43.2 tok/s | **76.6 tok/s** | 0.5 s |
| 4 | 41.8 tok/s | **132.7 tok/s** | 0.9 s |
| 8 | 29.3 tok/s | **175.3 tok/s** | 1.9 s |
| 16 | 21.5 tok/s | **256.7 tok/s** | 2.4 s |
| 32 | 15.8 tok/s | **373.6 tok/s** | 3.9 s |

Two Sparks:

| Users | Per user | Total | First token |
|---:|---:|---:|---:|
| 1 | 35.9 tok/s | **33.3 tok/s** | 0.6 s |
| 2 | 34.0 tok/s | **59.3 tok/s** | 0.6 s |
| 8 | 20.4 tok/s | **129.0 tok/s** | 1.9 s |
| 16 | 14.4 tok/s | **180.3 tok/s** | 3.0 s |
| 32 | 10.4 tok/s | **252.0 tok/s** | 5.0 s |

Per user is the mean decode speed after the first token. Total is all output tokens over the whole run, including the time spent reading prompts.

**MTP sweep** (tok/s, single runs, so a few percent either way may be noise):

| MTP tokens | 2 Sparks, one user | 2 Sparks, 32 users total | 4 Sparks, one user | 4 Sparks, 32 users total |
|---:|---:|---:|---:|---:|
| off | 24.2 | 190 | 33.0 | 303 |
| 1 | 35.8 | 230 | – | – |
| **2 (default)** | 39.0 | 252 | 56.9 | 374 |
| 3 | 40.0 | 241 | 58.1 | 366 |
| 4 | 36.3 | 235 | 55.5 | 335 |
| 6 | 31.6 | 210 | – | – |

Checked with GSM8K (148 of 150) and MMLU (160 of 175) subsets, tool calls, and 3 facts hidden in a 999K-token prompt (all found on
both setups).

**Setup:**

1. **Network:** two Sparks need a direct 200G cable, addressed, with passwordless SSH
   ([`env/pair-200g.env.example`](env/pair-200g.env.example)). For four, cable and address the ring as in steps 1–3 of the DeepSeek
   ring section above.
2. **Image:** the recipes pull
   [`devquasarai/vllm-glm54-dgx-spark:pr77220-f7cfc345-sm121`](https://hub.docker.com/r/devquasarai/vllm-glm54-dgx-spark)
   (arm64, 27 GB), the same vLLM build as the GLM-5.4 recipes, and copy it to the other nodes.
3. **Model:** put it in the Hugging Face cache **on every node**: `hf download DevQuasar/PrimeIntellect.INTELLECT-4-NVFP4` once, then
   copy `~/.cache/huggingface/hub/models--DevQuasar--PrimeIntellect.INTELLECT-4-NVFP4` to the others.
4. **Launch** from the first node:
   ```bash
   cd spark-vllm-docker
   cp -r /path/to/spark-vllm-recipes/mods/intellect4-sm12x mods/
   mkdir -p recipes/2x-spark-pair recipes/4x-spark-cluster

   # two Sparks
   cp /path/to/spark-vllm-recipes/recipes/2x-spark-pair/intellect-4-nvfp4-tp2.yaml recipes/2x-spark-pair/
   ./run-recipe.sh recipes/2x-spark-pair/intellect-4-nvfp4-tp2.yaml \
       --config .env.pair --no-ray -d --name intellect4

   # four Sparks
   cp /path/to/spark-vllm-recipes/recipes/4x-spark-cluster/intellect-4-nvfp4-tp4-ring.yaml recipes/4x-spark-cluster/
   ./run-recipe.sh recipes/4x-spark-cluster/intellect-4-nvfp4-tp4-ring.yaml \
       --config .env.ring --no-ray -d --name intellect4
   ```

The API comes up at `http://<head-ip>:8000/v1`, model name `intellect-4`. On two Sparks, stop everything else that uses memory first, or
add `-- --kv-cache-memory-bytes 8000000000` to leave ~13 GiB per node for another model (still one full 1M context).

[`mods/intellect4-sm12x`](mods/intellect4-sm12x) is required: it adds the INTELLECT-4 chat format, reasoning parser and tool-call parser
from vLLM [PR #73587](https://github.com/vllm-project/vllm/pull/73587), which was merged after this image was built.

## Hy4.1-flash NVFP4 on 2x DGX Spark

The 137 GB [NVFP4 checkpoint](https://huggingface.co/DevQuasar/tencent.Hy4.1-flash-NVFP4) of Hy4.1-flash (~220B, ~12B active, text and images)
with 4-bit Engram tables, its full 1M context and the built-in DFly drafter, on a directly cabled pair.

**Measured (December 2026), thinking off:**

| | |
|---|---:|
| Generation, one user (average of prose, code, math, JSON) | **45 tok/s** |
| The same without speculative decoding | 18.6 tok/s |
| 32 parallel requests, total | **191 tok/s** |
| Context per request | 1,048,576 tokens |
| KV cache | 1.57M tokens |
| Free memory per Spark, lowest point | ~15 GiB |
| 999K-token prompt | read in 12.3 min, then 32 tok/s; 3 of 3 hidden facts found |
| Startup | ~4 minutes, ~8 the first time |

**Parallel requests** (4 draft tokens, ~510-token prompts, 256 tokens of output, all started together):

| Users | Per user | Total | First token |
|---:|---:|---:|---:|
| 1 | 24.0 tok/s | **22.9 tok/s** | 0.6 s |
| 2 | 22.2 tok/s | **41.9 tok/s** | 0.5 s |
| 4 | 17.4 tok/s | **58.1 tok/s** | 1.7 s |
| 8 | 14.2 tok/s | **88.7 tok/s** | 2.9 s |
| 16 | 11.4 tok/s | **128.6 tok/s** | 5.3 s |
| 32 | 8.4 tok/s | **191.3 tok/s** | 7.6 s |

**Draft-token sweep** (tok/s; one user is the mean of two runs, the totals are single runs):

| Draft tokens | One user | 8 users, total | 32 users, total |
|---:|---:|---:|---:|
| off | 18.6 | 93 | 220 |
| 3 | 40.6 | 102 | 192 |
| **4 (default)** | 45.1 | 89 | 191 |
| 5 | 45.3 | 74 | 159 |
| 7 | 45.1 | 82 | 175 |

The totals for "off" and 5 were taken soon after a start, so they may be a little low.

GSM8K and MMLU subsets score the same as RadixArk's build with BF16 Engram tables, within one to three questions (numbers in the recipe's header).

**Setup:**

1. **Network:** a direct 200G cable, addressed, with passwordless SSH ([`env/pair-200g.env.example`](env/pair-200g.env.example)).
2. **Model:** put it in the Hugging Face cache **on both nodes**: `hf download DevQuasar/tencent.Hy4.1-flash-NVFP4` once, then copy
   `~/.cache/huggingface/hub/models--DevQuasar--tencent.Hy4.1-flash-NVFP4` to the other.
3. **Launch** from the first node, with nothing else using much memory. The recipe pulls the official `vllm/vllm-openai:hy41-flash` image:
   ```bash
   cd spark-vllm-docker
   cp -r /path/to/spark-vllm-recipes/mods/hy41-engram4 mods/
   mkdir -p recipes/2x-spark-pair
   cp /path/to/spark-vllm-recipes/recipes/2x-spark-pair/hy4.1-flash-nvfp4-tp2.yaml recipes/2x-spark-pair/
   ./run-recipe.sh recipes/2x-spark-pair/hy4.1-flash-nvfp4-tp2.yaml \
       --config .env.pair --no-ray -d --name hy41
   ```

The API comes up at `http://<head-ip>:8000/v1`, model name `hy4.1-flash`. Thinking is on by default; turn it off per request with
`"chat_template_kwargs": {"reasoning_effort": "no_think"}`.

[`mods/hy41-engram4`](mods/hy41-engram4) is required: it teaches vLLM to read the 4-bit Engram tables. The experts in the checkpoint are
from [RadixArk/Hy4.1-flash-NVFP4](https://huggingface.co/RadixArk/Hy4.1-flash-NVFP4).

## Ling-3.3-flash NVFP4 on 4x DGX Spark over a switchless 200G ring

The 342 GB [NVFP4 checkpoint](https://huggingface.co/DevQuasar/inclusionAI.Ling-3.3-flash-NVFP4) of Ling-3.3-flash (560B, 25B active, text and
images) with 262K context and DSpark speculative decoding.

> [!WARNING]
> The model leaves little memory free, and on a Spark the CPU and GPU share it: a model that takes too much freezes the whole machine. Stop every
> other model first, start [`tools/memguard.sh`](tools/memguard.sh) on all four Sparks as shown below, and don't raise `gpu_memory_utilization` or
> turn on video.

**Measured (December 2026):**

| | |
|---|---:|
| Generation, one user (average of six kinds of text) | **44 tok/s** |
| 16 parallel requests, total | **107 tok/s** |
| Prompt processing | 1,530 tok/s (1K prompt), 1,878 (26K), 1,834 (197K) |
| Context per request | 262,144 tokens |
| KV cache | ~0.5M tokens |
| Weights and drafter per Spark | ~85 GiB |
| Free memory per Spark, lowest point | ~14 GiB |
| Startup | ~7.5 minutes |

**One user, by type of text** (5 draft tokens): story 30, explanation 38, facts 39, new code 42, code edit 52, copying text 62 tok/s.

**Parallel requests** (all started together):

| Users | Per user | Total | First token |
|---:|---:|---:|---:|
| 1 | 35.7 tok/s | **35.9 tok/s** | 0.5 s |
| 2 | 25.9 tok/s | **49.0 tok/s** | 0.8 s |
| 4 | 17.5 tok/s | **67.2 tok/s** | 1.6 s |
| 8 | 12.5 tok/s | **93.4 tok/s** | 2.1 s |
| 16 | 11.3 tok/s | **107.1 tok/s** | 4.3 s |

Per user is the mean generation speed after the first token. Total is all output tokens over the whole run, including the time spent reading prompts.

With 3 draft tokens and `max_num_batched_tokens` 8192, 4 users get 89 tok/s in total instead of 67, but one user's code is slower (36 instead of 42).
To try it, set `num_speculative_tokens` in the recipe and `block_size` in `mods/ling33-b12x/dspark-config.json` to the same number.

Checked with short chat, tool-call and image prompts, and with 5 facts hidden in prompts of 26K, 98K and 197K tokens (all found). No standard quality
benchmark has been run.

**Setup:**

1. **Network:** cable and address the ring as in steps 1–3 of the DeepSeek ring section above.
2. **Models:** put both in the Hugging Face cache **on every node** (~355 GB): download them once, then copy the two `models--...` folders in
   `~/.cache/huggingface/hub/` to the others.
   ```bash
   hf download DevQuasar/inclusionAI.Ling-3.3-flash-NVFP4
   hf download inclusionAI/Ling-3.3-flash-dspark
   ```
3. **Memory guard:** on **every** Spark, before each launch:
   ```bash
   nohup ./memguard.sh ling33 8 > /dev/null 2>&1 &
   ```
   It kills the container when less than 8 GiB is available, and ends by itself when the container is gone or doesn't come up within 5 minutes.
4. **Launch** from the first node. The recipe pulls an official vLLM nightly image (28 GB):
   ```bash
   cd spark-vllm-docker
   cp -r /path/to/spark-vllm-recipes/mods/ling33-b12x mods/
   mkdir -p recipes/4x-spark-cluster
   cp /path/to/spark-vllm-recipes/recipes/4x-spark-cluster/ling-3.3-flash-nvfp4-tp4-ring.yaml recipes/4x-spark-cluster/
   ./run-recipe.sh recipes/4x-spark-cluster/ling-3.3-flash-nvfp4-tp4-ring.yaml \
       --config .env.ring --no-ray -d --name ling33
   ```

The API comes up at `http://<head-ip>:8000/v1`, model name `ling-3.3-flash`. Thinking is on by default; turn it off per request with
`"chat_template_kwargs": {"enable_thinking": false}`.

[`mods/ling33-b12x`](mods/ling33-b12x) is required: it lets vLLM use its fast expert kernel for all of Ling's layers and prepares the drafter.
The drafter config is adapted from [Xylolabs/Ling-3.3-flash-NVFP4](https://huggingface.co/Xylolabs/Ling-3.3-flash-NVFP4) (MIT).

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
