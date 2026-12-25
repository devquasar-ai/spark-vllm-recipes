#!/bin/bash
set -euo pipefail
# GLM-5.4 (glm_loop) on SM12x: DGX Spark / GB10 (12.1) and RTX Blackwell (12.0). See README.md.
cd "$(dirname "${BASH_SOURCE[0]}")"
python3 apply_patch.py
