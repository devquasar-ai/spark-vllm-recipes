#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Make vLLM PR #77220 (GLM-5.4, glm_loop) serve on SM12x GPUs.

Exact-string edits of the installed vLLM package. All anchors are checked before
anything is written, so a different vLLM build fails cleanly. Safe to run twice.

Edits marked (Tech2wild) are adapted from
https://github.com/tonyd2wild/glm-5.4-int4-int8mix-4x-dgx-spark (Apache-2.0).
"""
import importlib.util
import pathlib
import shutil
import sys

PREFIX = "[glm54-sm12x]"
MARK = "# glm54-sm12x mod"
SM12X = "current_platform.is_device_capability_family(120)"

if len(sys.argv) > 1:
    root = pathlib.Path(sys.argv[1])
else:
    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        sys.exit(f"{PREFIX} vllm is not installed")
    root = pathlib.Path(list(spec.submodule_search_locations)[0])

FLASHMLA = "v1/attention/backends/mla/flashmla_sparse.py"
EDITS = {
    # (Tech2wild) Route the backend's quantized KV paths to the SM12x kernels, for
    # fp8_ds_mla and nvfp4_ds_mla KV, with or without decode context parallelism.
    FLASHMLA: [
        # FlashMLA's extension is only compiled for SM90/SM100, so a build for 12.x
        # alone has no get_mla_metadata. The SM12x kernels do not use the schedule.
        (
            "logger = init_logger(__name__)\n",
            "logger = init_logger(__name__)\n\n\n"
            "def _is_sm12x() -> bool:\n"
            f"    return current_platform.is_cuda() and {SM12X}\n\n\n"
            "if _is_sm12x():\n\n"
            "    def get_mla_metadata(*_args, **_kwargs):  # type: ignore[no-redef]\n"
            "        return None, None\n",
        ),
        (
            "    padded_heads = FlashMLASparseImpl._compute_fp8_decode_padded_heads(num_heads)\n",
            "    padded_heads = FlashMLASparseImpl._compute_fp8_decode_padded_heads(num_heads)\n"
            "    if _is_sm12x():\n"
            "        padded_heads = max(padded_heads, 64)\n",
        ),
        # Never switch to the bf16 prefill kernel, nor reserve its large workspace
        (
            "        num_heads < MIN_HEADS_FOR_BF16_PREFILL\n        and not use_hisparse\n",
            "        (num_heads < MIN_HEADS_FOR_BF16_PREFILL or _is_sm12x())\n"
            "        and not use_hisparse\n",
        ),
        (
            "        return capability.major in [9, 10]\n",
            "        return capability.major in [9, 10, 12]\n",
        ),
        (
            '        if kv_cache_dtype == "nvfp4_ds_mla" and device_capability.major != 10:\n',
            "        if device_capability.major == 12 and kv_cache_dtype not in (\n"
            '            "fp8_ds_mla",\n            "fp8",\n            "nvfp4_ds_mla",\n        ):\n'
            "            return (\n"
            '                "FLASHMLA_SPARSE on SM12x supports fp8_ds_mla or nvfp4_ds_mla "\n'
            '                f"KV, got {kv_cache_dtype}"\n'
            "            )\n"
            '        if kv_cache_dtype == "nvfp4_ds_mla" and device_capability.major not in (\n'
            "            10,\n            12,\n        ):\n",
        ),
        (
            "        return 64 if num_heads <= 64 else 128\n",
            "        if _is_sm12x():\n            return num_heads\n"
            "        return 64 if num_heads <= 64 else 128\n",
        ),
        (
            "        self.fp8_supports_topk_length = current_platform.is_device_capability_family(\n"
            "            100\n        )\n",
            "        self.fp8_supports_topk_length = (\n"
            "            current_platform.is_device_capability_family(100) or _is_sm12x()\n"
            "        )\n",
        ),
        (
            "        num_splits = 1 + max(1, num_compute_units() // chunk)\n",
            "        num_splits = 1 + max(1, num_compute_units() // chunk)\n"
            "        if _is_sm12x():\n            num_splits = 0  # accumulates in registers\n",
        ),
        (
            "                and topk_indices.shape[0] >= MIN_TOKENS_FOR_DCP_TOPK_LENGTH\n",
            "                and (\n                    _is_sm12x()\n"
            "                    or topk_indices.shape[0] >= MIN_TOKENS_FOR_DCP_TOPK_LENGTH\n"
            "                )\n",
        ),
        (
            "                topk_length = valid_counts.max().to(torch.int32).view(1)\n",
            "                topk_length = (\n"
            "                    valid_counts.to(torch.int32).contiguous()  # one per row\n"
            "                    if _is_sm12x()\n"
            "                    else valid_counts.max().to(torch.int32).view(1)\n"
            "                )\n",
        ),
        # The kernels return (0, -inf) for empty rows themselves
        (
            "        neutralize_dcp_empty_rows_(out, lse, topk_indices)\n",
            "        if not _is_sm12x():\n"
            "            neutralize_dcp_empty_rows_(out, lse, topk_indices)\n",
        ),
        (
            "    def _fp8_flash_mla_kernel(\n        self,\n",
            "    def do_kv_cache_update(\n"
            "        self,\n        kv_c_normed,\n        k_pe,\n        kv_cache,\n"
            "        slot_mapping,\n        kv_cache_dtype,\n        *args,\n        **kwargs,\n"
            "    ) -> None:\n"
            '        if not (kv_cache_dtype == "nvfp4_ds_mla" and _is_sm12x()):\n'
            "            super().do_kv_cache_update(\n"
            "                kv_c_normed,\n                k_pe,\n                kv_cache,\n"
            "                slot_mapping,\n                kv_cache_dtype,\n                *args,\n"
            "                **kwargs,\n            )\n"
            "        elif kv_cache.numel():\n"
            "            from vllm.v1.attention.ops.sm12x_nvfp4_mla import (\n"
            "                triton_store_nvfp4_ds_mla,\n            )\n\n"
            "            triton_store_nvfp4_ds_mla(\n"
            "                kv_c_normed,\n"
            "                k_pe.squeeze(1) if k_pe.dim() == 3 else k_pe,\n"
            "                kv_cache,\n                slot_mapping.flatten(),\n            )\n\n"
            "    def _fp8_flash_mla_kernel(\n        self,\n",
        ),
        (
            "        # q shape: (batch, seq_len, num_heads, head_dim)\n"
            "        actual_num_heads = q.size(2)\n",
            "        # q shape: (batch, seq_len, num_heads, head_dim)\n"
            "        actual_num_heads = q.size(2)\n"
            "        if _is_sm12x():\n"
            "            from vllm.v1.attention.ops.sm12x_sparse_mla import (\n"
            "                flash_mla_with_kvcache_sm12x,\n            )\n\n"
            "            if topk_length is not None and topk_length.numel() not in (\n"
            "                1,\n                q.shape[0] * q.shape[1],\n            ):\n"
            '                raise NotImplementedError("max_num_batched_tokens > 8192 with DCP")\n'
            "            return flash_mla_with_kvcache_sm12x(\n"
            "                q=q,\n"
            "                k_cache=kv_c_and_k_pe_cache.view(torch.uint8).unsqueeze(-2),\n"
            "                indices=topk_indices,\n"
            "                softmax_scale=self.softmax_scale,\n"
            "                topk_length=topk_length,\n            )\n",
        ),
        (
            "        num_tokens = q.shape[0]\n        if kv_c_and_k_pe_cache.dim() == 3:\n",
            "        if _is_sm12x():\n"
            '            raise NotImplementedError("no bf16 KV kernel on SM12x; use fp8_ds_mla")\n'
            "        num_tokens = q.shape[0]\n        if kv_c_and_k_pe_cache.dim() == 3:\n",
        ),
    ],
    # The indexer's K workspace is reserved for 8 * factor full-length requests
    # (0.8 GiB at 393K). On a Spark that memory comes out of the KV cache, and the
    # chunker runs requests that do not fit together one after another anyway.
    "v1/attention/backends/mla/indexer.py": [
        (
            "    return max_model_len * (576 * 2 // 132) * factor\n",
            "    if current_platform.is_cuda() and "
            f"{SM12X}:\n"
            "        return max_model_len\n"
            "    return max_model_len * (576 * 2 // 132) * factor\n",
        ),
    ],
    # Per-layer recipes are keyed by checkpoint layer, modules by loop slot. Without the
    # remap the 24 coda layers are built as bf16 experts and run out of memory. Same fix
    # as JaredforReal/vllm#44, plus: exclusions of layers without a slot (MTP, 78) are
    # dropped, because slot 78 is a different, quantized layer.
    "models/glm_loop/common/layout.py": [
        (
            "        quant_config[key] = list(dict.fromkeys(expanded))\n"
            "    config.quantization_config = quant_config\n",
            "        quant_config[key] = list(dict.fromkeys(expanded))\n"
            '    any_layer_re = re.compile(r"^(|.*\\.)layers\\.(\\d+)(\\..*)?$")\n\n'
            "    def slot_names(name):\n"
            '        """Names in slot space, or None if `name` has no layer index."""\n'
            "        match = any_layer_re.match(name)\n"
            "        if match is None:\n"
            "            return None\n"
            "        prefix, physical, suffix = match.groups()\n"
            "        return [\n"
            "            f\"{prefix}layers.{slot}{suffix or ''}\"\n"
            "            for slot, source in enumerate(layout.effective_to_physical)\n"
            "            if source == int(physical)\n"
            "        ]\n\n"
            '    recipes = quant_config.get("quantized_layers")\n'
            "    if isinstance(recipes, dict):\n"
            "        remapped = {}\n"
            "        for name, recipe in recipes.items():\n"
            "            names = slot_names(name)\n"
            "            for slot_name in [name] if names is None else names:\n"
            "                remapped[slot_name] = recipe\n"
            '        quant_config["quantized_layers"] = remapped\n'
            '    for key in ("ignore", "exclude_modules"):\n'
            "        if isinstance(quant_config.get(key), list):\n"
            "            kept = []\n"
            "            for name in quant_config[key]:\n"
            "                names = slot_names(name)\n"
            "                kept.extend([name] if names is None else names)\n"
            "            quant_config[key] = list(dict.fromkeys(kept))\n"
            "    config.quantization_config = quant_config\n",
        ),
    ],
    # Some NVFP4 checkpoints label the FP8 bytes of `weight_scale` as U8. Copying U8 into
    # an FP8 parameter converts the byte values as numbers (120 -> 120.0): relabel them.
    "models/glm_loop/nvidia/model.py": [
        (
            "        layout = model.loop_layout\n"
            "        # Remap first: the DSA loader",
            "        layout = model.loop_layout\n"
            "        weights = (\n"
            "            (\n"
            "                name,\n"
            "                tensor.view(torch.float8_e4m3fn)\n"
            "                if name.endswith(\".weight_scale\")\n"
            "                and tensor.dtype == torch.uint8\n"
            "                else tensor,\n"
            "            )\n"
            "            for name, tensor in weights\n"
            "        )\n"
            "        # Remap first: the DSA loader",
        ),
    ],
    # The MoE kernel applies the gate's global scale to `up` too. The expert is
    # down(silu(gate) * up), so scaling down's global scale by up/gate is exact.
    "model_executor/layers/quantization/modelopt.py": [
        (
            "        w13_weight_scale_2 = layer.w13_weight_scale_2[:, 0].contiguous()\n",
            "        w13_weight_scale_2 = layer.w13_weight_scale_2[:, 0].contiguous()\n"
            "        w2_weight_scale_2 = layer.w2_weight_scale_2\n"
            "        if self.moe.is_act_and_mul:\n"
            "            w2_weight_scale_2 = w2_weight_scale_2 * (\n"
            "                layer.w13_weight_scale_2[:, 1] / w13_weight_scale_2\n"
            "            )\n",
        ),
        (
            "            w2_scale_2=layer.w2_weight_scale_2,\n"
            "            a2_scale=layer.w2_input_scale,\n",
            "            w2_scale_2=w2_weight_scale_2,\n"
            "            a2_scale=layer.w2_input_scale,\n",
        ),
    ],
    # (Tech2wild) CuTe DSL kernels written for SM90/SM100, chosen by ">= 9.0" / ">= 10.0"
    "models/glm_loop/nvidia/attention.py": [
        (
            "        and current_platform.has_device_capability(90)\n"
            "        and not envs.VLLM_BATCH_INVARIANT\n"
            "    ):\n"
            "        from vllm.model_executor.kernels.linear.cute_dsl.ll_bf16 import",
            "        and current_platform.has_device_capability(90)\n"
            f"        and not {SM12X}\n"
            "        and not envs.VLLM_BATCH_INVARIANT\n"
            "    ):\n"
            "        from vllm.model_executor.kernels.linear.cute_dsl.ll_bf16 import",
        ),
    ],
    # (Tech2wild) The loader copies this into the draft's own quant config. Without it
    # the MTP layer's fused projections are built unquantized.
    "models/glm_loop/nvidia/mtp.py": [
        (
            "    model_cls = GlmLoopMultiTokenPredictor\n",
            "    model_cls = GlmLoopMultiTokenPredictor\n"
            "    packed_modules_mapping = {\n"
            '        "gate_up_proj": ["gate_proj", "up_proj"],\n'
            '        "fused_qkv_a_proj": ["q_a_proj", "kv_a_proj_with_mqa"],\n'
            "    }\n",
        ),
        # The draft is otherwise built with the target's per-layer recipes, which have
        # no layer 78: use the recipes in the draft's own config.
        (
            "        use_mxfp8_weights(vllm_config.quant_config)\n",
            "        if isinstance(\n"
            '            getattr(vllm_config.quant_config, "quantized_layers", None), dict\n'
            "        ):\n"
            "            vllm_config = replace(\n"
            "                vllm_config,\n"
            "                quant_config=type(vllm_config)._get_quantization_config(\n"
            "                    draft_model_config, vllm_config.load_config\n"
            "                ),\n"
            "            )\n"
            "            vllm_config.quant_config.packed_modules_mapping = (\n"
            "                self.packed_modules_mapping\n"
            "            )\n"
            "        use_mxfp8_weights(vllm_config.quant_config)\n",
        ),
    ],
    "models/deepseek_v32/nvidia/ops/fused_q_cutedsl.py": [
        (
            "        current_platform.has_device_capability(100)\n"
            "        and q_pe.dtype == torch.bfloat16\n",
            "        current_platform.has_device_capability(100)\n"
            f"        and not {SM12X}\n"
            "        and q_pe.dtype == torch.bfloat16\n",
        ),
    ],
    # (Tech2wild) persistent_topk needs more thread blocks / shared memory than GB10 has
    "model_executor/layers/indexer_topk.py": [
        (
            "        if self._is_cuda and topk_tokens in (512, 1024, 2048):\n"
            '            return "persistent"\n',
            "        if (\n"
            "            self._is_cuda\n"
            f"            and not {SM12X}\n"
            "            and topk_tokens in (512, 1024, 2048)\n"
            "        ):\n"
            '            return "persistent"\n',
        ),
    ],
}

pending = {}
for rel, edits in EDITS.items():
    path = root / rel
    if not path.is_file():
        sys.exit(f"{PREFIX} {path} not found: this vLLM has no GLM-5.4 support (PR #77220)")
    text = path.read_text()
    if MARK in text:
        print(f"{PREFIX} already patched: {rel}")
        continue
    for old, new in edits:
        if (n := text.count(old)) != 1:
            sys.exit(f"{PREFIX} {rel}: anchor found {n} times, expected 1; nothing changed\n{old}")
        text = text.replace(old, new)
    pending[path] = text.rstrip("\n") + f"\n{MARK}\n"

for kernel in ("sm12x_sparse_mla.py", "sm12x_nvfp4_mla.py"):
    shutil.copy(pathlib.Path(__file__).resolve().parent / kernel, root / "v1/attention/ops" / kernel)
for path, text in pending.items():
    compile(text, str(path), "exec")
    path.write_text(text)
    print(f"{PREFIX} patched {path.relative_to(root)}")
