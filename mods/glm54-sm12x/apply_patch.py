#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Make vLLM PR #77220 (GLM-5.4, glm_loop) serve on SM12x GPUs.

Exact-string edits of the installed vLLM package. All anchors are checked before
anything is written, so a different vLLM build fails cleanly. Safe to run twice.

Edits marked (NetEagle) are adapted from https://github.com/TheNetEagle/glm54-gb10,
and the guards marked (Tech2wild) from
https://github.com/tonyd2wild/glm-5.4-int4-int8mix-4x-dgx-spark (both Apache-2.0).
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
    FLASHMLA: [
        # (NetEagle) register the backend on compute capability 12.x
        (
            "        return capability.major in [9, 10]\n",
            "        return capability.major in [9, 10, 12]\n",
        ),
        # FlashMLA's extension is only compiled for SM90/SM100, so a build for 12.x
        # alone has no get_mla_metadata. The Triton kernel does not use the schedule.
        (
            "logger = init_logger(__name__)\n",
            "logger = init_logger(__name__)\n\n"
            f"if current_platform.is_cuda() and {SM12X}:\n\n"
            "    def get_mla_metadata(*_args, **_kwargs):  # type: ignore[no-redef]\n"
            "        return None, None\n",
        ),
        # (NetEagle) bf16 KV
        (
            "        num_tokens = q.shape[0]\n"
            "        if kv_c_and_k_pe_cache.dim() == 3:\n",
            "        num_tokens = q.shape[0]\n"
            f"        if {SM12X}:\n"
            "            from vllm.v1.attention.ops.sm12x_sparse_mla import (\n"
            "                sparse_mla_fwd_sm12x,\n"
            "            )\n\n"
            "            if kv_c_and_k_pe_cache.dim() == 3:\n"
            "                kv_c_and_k_pe_cache, _ = flat_kv_row_view(\n"
            "                    kv_c_and_k_pe_cache, kv_c_and_k_pe_cache.shape[1]\n"
            "                )\n"
            "            kv2 = kv_c_and_k_pe_cache.reshape(\n"
            "                -1, kv_c_and_k_pe_cache.shape[-1]\n"
            "            )\n"
            "            if actual_num_heads is None:\n"
            "                actual_num_heads = q.shape[1]\n"
            "            o_act = None if out is None else out[:, :actual_num_heads]\n"
            "            if o_act is not None and o_act.stride(-1) != 1:\n"
            "                o_act = None\n"
            "            o, lse = sparse_mla_fwd_sm12x(\n"
            "                q[:, :actual_num_heads],\n"
            "                kv2,\n"
            "                topk_indices.reshape(num_tokens, -1),\n"
            "                self.softmax_scale,\n"
            "                d_v=self.kv_lora_rank,\n"
            "                topk_length=topk_length,\n"
            "                out=o_act,\n"
            "            )\n"
            "            if out is not None and o_act is None:\n"
            "                out[:, :actual_num_heads].copy_(o)\n"
            "                o = out[:, :actual_num_heads]\n"
            "            return o, lse\n"
            "        if kv_c_and_k_pe_cache.dim() == 3:\n",
        ),
        # (NetEagle) fp8_ds_mla KV
        (
            "        # q shape: (batch, seq_len, num_heads, head_dim)\n",
            f"        if {SM12X}:\n"
            "            from vllm.v1.attention.ops.sm12x_sparse_mla import (\n"
            "                sparse_mla_fwd_sm12x_fp8,\n"
            "            )\n\n"
            "            # Decodes arrive as (B, S, H, D), banks as (1, T, H, D).\n"
            "            b, t, h, d = q.shape\n"
            "            out, lse = sparse_mla_fwd_sm12x_fp8(\n"
            "                q.reshape(b * t, h, d),\n"
            "                kv_c_and_k_pe_cache,\n"
            "                topk_indices.reshape(b * t, -1),\n"
            "                self.softmax_scale,\n"
            "                topk_length=topk_length,\n"
            "            )\n"
            "            return (\n"
            "                out.view(b, t, h, -1),\n"
            "                lse.view(b, t, h).transpose(1, 2),\n"
            "            )\n"
            "        # q shape: (batch, seq_len, num_heads, head_dim)\n",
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

kernel = pathlib.Path(__file__).resolve().parent / "sm12x_sparse_mla.py"
shutil.copy(kernel, root / "v1/attention/ops/sm12x_sparse_mla.py")
for path, text in pending.items():
    compile(text, str(path), "exec")
    path.write_text(text)
    print(f"{PREFIX} patched {path.relative_to(root)}")
