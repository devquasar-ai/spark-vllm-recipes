#!/bin/bash
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
# Lets vLLM's fast MoE kernel for Blackwell (b12x) also run Ling 3.3's layers 64-71, which clamp the expert activation at 10.
# vLLM passes the clamp value to b12x already, but does not list this activation as supported, so those layers would use a slower kernel.
# b12x computes silu(min(gate, 10)) * clamp(up, -10, 10), Ling min(silu(gate), 10) * clamp(up, -10, 10): at most 0.005 % apart, below BF16 precision.
cd /
python3 - <<'P'
import importlib.util as u
p = u.find_spec("vllm").submodule_search_locations[0] + "/model_executor/layers/fused_moe/b12x.py"
s = open(p).read()
if "MoEActivation.SWIGLUSTEP" in s: raise SystemExit("b12x already handles the clamped activation")
for a, b in (("    if activation == MoEActivation.SILU:\n        return \"silu\"\n",
              "    if activation in (MoEActivation.SILU, MoEActivation.SWIGLUSTEP):  # the clamp goes in as swiglu_limit\n        return \"silu\"\n"),
             ("            MoEActivation.SILU,\n            MoEActivation.SITU,\n            MoEActivation.SWIGLUOAI_UNINTERLEAVE,\n",
              "            MoEActivation.SILU,\n            MoEActivation.SWIGLUSTEP,\n            MoEActivation.SITU,\n            MoEActivation.SWIGLUOAI_UNINTERLEAVE,\n")):
    assert s.count(a) == 1, "vLLM differs: " + a
    s = s.replace(a, b)
compile(s, p, "exec"); open(p, "w").write(s); print("b12x now takes Ling 3.3's clamped layers:", p)
P

# The drafter: inclusionAI's DSpark weights from the Hugging Face cache, with a config.json that vLLM reads. The recipe loads this folder.
D=/opt/ling33-dspark
W=$(ls /root/.cache/huggingface/hub/models--inclusionAI--Ling-3.3-flash-dspark/snapshots/*/draft_model.safetensors 2>/dev/null | head -1 || true)
[ -n "$W" ] || { echo "drafter not found: run 'hf download inclusionAI/Ling-3.3-flash-dspark' and copy it to every node" >&2; exit 1; }
mkdir -p $D; ln -sf "$W" $D/draft_model.safetensors
cp "$HERE/dspark-config.json" $D/config.json
echo "drafter ready in $D"
