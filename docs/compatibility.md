# Compatibility baseline

The exact machine-readable baseline is in [`compatibility.toml`](../compatibility.toml).

| Component | Pin |
|---|---|
| spyre-inference reference | `4a7d21df4627eca90b7e4e57a596d3ea82d61119` (main, 2026-11-16, #1594; the Spyre pods' checkout) |
| torch-spyre | `cab4721d4a3ff111338cc3edce0d495edb979012` |
| vLLM (spyre-inference's reference leg) | `0.33.0` (`4ba787ec9959e566d3b587a796dff07673324da5`) |
| PyTorch / torchvision | `2.14.1` (CPU build) / `0.29.1` |
| Transformers / tokenizers | `5.26.0` / `0.23.3` |
| SGLang | `1.0.1` (`48602b700b00aab999a28a1925c8012bec4c604a`), installed `--no-deps` |
| Spyre system RPMs | bundle `main_snap_2026_11_11_09`, [`spyre-rpms.lock`](../spyre-rpms.lock) |
| Python | 3.12 |

The HF adapters extra tracks `main`. The resolved commit is in `uv.lock`.
spyre-inference pins torch 2.14.1 and caps transformers below 5.17; SGLang 1.0.1
pins torch 2.15.0, torchvision 0.29.2, transformers 5.19.0 and mistral_common>=1.13.
This backend runs torch 2.14.1, torchvision 0.29.1, transformers 5.26.0 and HF
adapters' mistral-common 1.11.7 through the `[tool.uv] override-dependencies` in
`pyproject.toml`, and SGLang is installed with `--no-deps` because its CUDA-side
pins conflict with the CPU torch build. The backend was ported from SGLang 0.5.23
(`297e54f`) and no longer runs on it.
`spyre-rpms.lock` is spyre-inference's generated lock for the same bundle, copied
from the reference revision.

The new-RPM pods (Dec-3 image, bundle `main_snap_2026_12_03_01`) run the same Python stack with torch-spyre
`57f6bd95` (0.6.0.dev765). The attention implementation follows the installed torch-spyre
(`sglang_spyre_backend/attn_select.py`, `SPYRE_ATTN_IMPL=auto|port|legacy`): from dev765 on, the spyre-inference
3e880fc paged-attention port; on older builds such as `cab4721d`, the previous 0ccdbf6 port kept under
`sglang_spyre_backend/_attn_legacy/` (its tests are in `tests/legacy_attn/`, run in their own pytest process).

Latest spyre-inference upstream is `dd9d5d1` (2026-12-12). Since `9c00d2b`
(2026-12-03) it needs the RPM bundle `main_snap_2026_12_0x`; the pods' image
(2026-11-23, 2.0.0_rc RPMs) does not have it, so the reference stays at `4a7d21d`
until the RPMs are updated.
