# Compatibility baseline

The exact machine-readable baseline is in [`compatibility.toml`](../compatibility.toml).

| Component | Pin |
|---|---|
| spyre-inference reference | `4a7d21df4627eca90b7e4e57a596d3ea82d61119` (main, 2026-11-16, #1594; the Spyre pods' checkout) |
| torch-spyre | `cab4721d4a3ff111338cc3edce0d495edb979012` |
| vLLM (spyre-inference's reference leg) | `0.33.0` (`4ba787ec9959e566d3b587a796dff07673324da5`) |
| PyTorch / torchvision | `2.14.1` (CPU build) / `0.29.1` |
| Transformers / tokenizers | `5.23.0` / `0.23.2` |
| SGLang | `0.5.23` (`297e54fd105e974cdf401e5b4d20253a22c16f90`), installed `--no-deps` |
| Spyre system RPMs | bundle `main_snap_2026_11_11_09`, [`spyre-rpms.lock`](../spyre-rpms.lock) |
| Python | 3.12 |

These are the versions the Spyre dev pods run (read from the venv's pip metadata).
spyre-inference pins torch 2.14.1 and caps transformers below 5.17; SGLang 0.5.23
pins transformers 5.19.0. This backend runs transformers 5.23.0 through the
`[tool.uv] override-dependencies` in `pyproject.toml`, and SGLang is installed with
`--no-deps` because its CUDA-side torch pins conflict with the CPU torch build.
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
