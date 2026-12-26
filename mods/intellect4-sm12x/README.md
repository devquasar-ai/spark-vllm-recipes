# intellect4-sm12x

Adds [INTELLECT-4](https://huggingface.co/PrimeIntellect/INTELLECT-4) support to the vLLM build in
`devquasarai/vllm-glm54-dgx-spark:pr77220-f7cfc345-sm121`. Used by both INTELLECT-4 recipes.

- **Chat format, reasoning parser and tool-call parser** from vLLM
  [PR #73587](https://github.com/vllm-project/vllm/pull/73587), adapted to vLLM commit `f7cfc345`. The files in `files/vllm`
  are added to the installed vLLM or replace the file of the same name.
- **`VLLM_DSV4_ATTN_WORKSPACE_MB`** sets the size of the attention scratch buffer (vLLM's default is 128 MiB). 1M context with
  32 parallel requests needs more; the recipes set it.

`run.sh` first checks the hashes of the files it replaces (`original.sha256`) and stops if the vLLM version is a different one.

License: Apache-2.0, like vLLM (`LICENSE-Apache-2.0`).
