# glm54-sm12x

Lets vLLM PR [#77220](https://github.com/vllm-project/vllm/pull/77220) (GLM-5.4, `glm_loop`) serve on
SM12x GPUs: DGX Spark / GB10 (12.1) and RTX Blackwell (12.0). Written against PR head `f7cfc345`.
The mod checks every edit before writing and changes nothing if the installed vLLM differs.

| Problem in the PR | What the mod does |
|---|---|
| Loop attention accepts only FlashMLA / FlashInfer sparse kernels, which are SM90/SM100 only | Registers `FLASHMLA_SPARSE` on 12.x and routes it to Triton kernels that also return the log-sum-exp needed to merge KV banks and nodes (`fp8_ds_mla` and 4-bit `nvfp4_ds_mla` KV, with or without `--decode-context-parallel-size`) |
| Builds for 12.x alone have no FlashMLA extension, so `get_mla_metadata()` raises | Returns an empty schedule on 12.x; the Triton kernel does not use one |
| `quantized_layers` / `ignore` stay keyed by checkpoint layer while modules are keyed by loop slot, so checkpoint layers 54-77 are built as bf16 and run out of memory | Remaps both to every slot, and drops exclusions for layers without a slot (MTP layer 78, whose number is also a quantized slot) |
| `weight_scale` tensors may be stored as U8 or F8_E4M3, depending on the tool that wrote the checkpoint | Reads both as FP8 |
| Experts whose gate and up projections have different global scales get the gate's scale for both | Moves the up/gate ratio into the down projection's global scale, which is mathematically equivalent |
| The MTP layer (78) is built with the target model's per-layer recipes, which have no layer 78, so a quantized MTP layer fails to load with a `KeyError` on its scales | Builds the draft from its own config's recipes, and declares its fused projections |
| The sparse indexer reserves a work buffer for 16 to 40 full-length requests (0.8 GiB at 393K context) | Reserves one full-length request on 12.x |
| Some CuTe DSL / top-k kernels are chosen by "capability >= 9.0 / 10.0" | Falls back to the generic kernels on 12.x |

## Credits

- `sm12x_sparse_mla.py` and `sm12x_nvfp4_mla.py` are copied unmodified from
  [tonyd2wild/glm-5.4-int4-int8mix-4x-dgx-spark](https://github.com/tonyd2wild/glm-5.4-int4-int8mix-4x-dgx-spark)
  (Apache-2.0, see `LICENSE-Apache-2.0`); the FlashMLA routing edits and SM12x guards are adapted from the same repo.
- The first version of this mod used the kernel from
  [TheNetEagle/glm54-gb10](https://github.com/TheNetEagle/glm54-gb10) (Apache-2.0).
- The layer remap is the fix proposed in [JaredforReal/vllm#44](https://github.com/JaredforReal/vllm/pull/44).
