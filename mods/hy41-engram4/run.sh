#!/bin/bash
set -euo pipefail
# 4-bit Engram tables for Hy4.1-flash in the official vllm/vllm-openai:hy41-flash image. Stops if that vLLM is a different version.
cd "$(dirname "${BASH_SOURCE[0]}")"
V=$(cd / && python3 -c 'import importlib.util as u;print(u.find_spec("vllm").submodule_search_locations[0])')/models/hy_v4_flash
grep -q engram_fp4_embedding "$V/configs.py" && { echo "4-bit Engram support is already there"; exit 0; }
(cd "$V" && sha256sum -c --quiet -) < original.sha256
cp -r files/. "$V/"; echo "4-bit Engram support added to $V"
