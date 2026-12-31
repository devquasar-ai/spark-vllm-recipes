# ling33-b12x

Two things for Ling-3.3-flash NVFP4 on the official vLLM nightly image, done when the container starts:

1. **Fast expert kernel for all layers.** Layers 64-71 of Ling clamp the expert activation at 10. vLLM's `b12x` kernel can do that, but vLLM
   does not list it as supported. The mod adds it. `b12x` clamps the gate before the SiLU, Ling after it: at most 0.005% apart.
   `run.sh` stops if the vLLM source looks different from what it expects.
2. **The drafter.** Puts `dspark-config.json` next to the weights of
   [inclusionAI/Ling-3.3-flash-dspark](https://huggingface.co/inclusionAI/Ling-3.3-flash-dspark), as `/opt/ling33-dspark`, so that vLLM can load them.
   The weights must be in the Hugging Face cache of every node.

`dspark-config.json` is the adapted config from [Xylolabs/Ling-3.3-flash-NVFP4](https://huggingface.co/Xylolabs/Ling-3.3-flash-NVFP4)
(Copyright (c) 2026 Jiyong Youn, Xylolabs Inc., MIT), based on inclusionAI's (MIT); see `LICENSE-MIT-dspark-config`.
Its `block_size` must equal the recipe's `num_speculative_tokens`.
