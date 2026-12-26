#!/bin/bash
set -euo pipefail
# INTELLECT-4 chat format, reasoning and tool parsers (vLLM PR #73587, Apache-2.0) for the vLLM f7cfc345 build. Stops if vLLM differs.
cd "$(dirname "${BASH_SOURCE[0]}")"
V=$(cd / && python3 -c 'import importlib.util as u;print(u.find_spec("vllm").submodule_search_locations[0])')
[ -e "$V/parser/intellect4.py" ] && { echo "intellect4 is already there"; exit 0; }
(cd "$V" && sha256sum -c --quiet -) < original.sha256
cp -r files/vllm/. "$V/"; echo "intellect4 added to $V"
# vLLM's 128 MiB decode scratch is too small for many requests at 1M context: 32 heads x 130 splits x 1028 B = 4.3 MB per token at TP=2.
python3 - "$V/models/deepseek_v4/nvidia/flashinfer_sparse.py" <<'P'
import sys
p = sys.argv[1]; s = open(p).read(); a = "_FLASHINFER_DSV4_WORKSPACE_BUFFER_SIZE = 128 * 1024 * 1024\n"
assert s.count(a) == 1, "vLLM differs: workspace size not found"
open(p, "w").write(s.replace(a, '_FLASHINFER_DSV4_WORKSPACE_BUFFER_SIZE = int(__import__("os").environ.get("VLLM_DSV4_ATTN_WORKSPACE_MB", "128")) * 1024 * 1024\n'))
print("DSV4 attention workspace size now read from VLLM_DSV4_ATTN_WORKSPACE_MB")
P
