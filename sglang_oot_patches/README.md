# SGLang 1.0.0 compatibility patch

SGLang 1.0.0 supports out-of-tree devices, but compatibility gaps remain for a
text-only Spyre environment:

- Image-processor registration requires `torchvision`.
- Transformers construction assumes every backbone uses HF's custom-attention
  dispatch interface. The Spyre integration explicitly binds the adapter's
  attention calls to a backend, so models such as GPT-Neo do not need that HF
  interface. Generation uses SGLang-Spyre's existing paged-attention backend.

Two more patches are gone in 1.0.0: `support_triton()` now follows the
platform's `supports_triton` capability (off on Spyre), and Gemma-4 accepts the
out-of-tree platform's default attention backend (`spyre_paged`).

Run this once in the environment where the pinned SGLang is installed:

```bash
python -m sglang_oot_patches.apply
```

The patch is idempotent. It:

- makes the unused image-processor registration optional;
- extracts an overridable Transformers construction method, preserving upstream
  behavior by default. The HF-adapters wrapper delegates to upstream for
  compatible backbones. Only stock backbones lacking HF custom-attention support
  (currently GPT-Neo and MPNet) use eager HF attention for construction before
  the adapter binds its own execution driver.

It fails loudly if the pinned SGLang source has drifted, instead of silently
producing a partially patched environment.

A few further SGLang gaps are handled by the backend at runtime instead of by
source patches, because each is a single setting:

- final-logit soft-capping takes SGLang's host path, not its Triton kernel;
- the overlap scheduler and the separate SWA KV pool are disabled on the Spyre
  platform.
