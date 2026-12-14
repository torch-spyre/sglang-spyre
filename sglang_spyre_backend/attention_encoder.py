# SPDX-License-Identifier: Apache-2.0
"""SGLang lifecycle for the Spyre encoder (``encoder.py``): no KV cache, no decode.

Encoder attention runs inside the encoder's block graphs (spyre-inference traces
the rectangle into the block graph). This backend only satisfies SGLang's
attention-backend lifecycle and runs the compiled pooling warmup, one dummy per
declared rectangle, before the server takes requests. Follows Ariel Gera's
``SpyreEmbeddingAttentionBackend`` (``feat/hf-adapters-transformers``).
"""

from sglang.srt.layers.attention.base_attn_backend import AttentionBackend


class SpyreEncoderAttentionBackend(AttentionBackend):
    needs_cpu_seq_lens = True

    def __init__(self, model_runner):
        super().__init__()
        encoder = getattr(model_runner.model, "_spyre_encoder", None)
        if encoder is None:
            raise ValueError("spyre_encoder requires a BERT-family pooling model (encoder.py)")
        encoder.warmup()

    def init_forward_metadata(self, forward_batch):
        if forward_batch.forward_mode.is_decode():
            raise ValueError("spyre_encoder does not support decoding")

    def forward_extend(self, *args, **kwargs):
        raise RuntimeError("Encoder attention runs inside the Spyre encoder block graphs")

    def forward_decode(self, *args, **kwargs):
        raise RuntimeError("Encoder attention does not use a KV cache")

    def init_cuda_graph_state(self, *args, **kwargs):
        raise NotImplementedError("spyre_encoder does not use CUDA graphs")

    def get_cuda_graph_seq_len_fill_value(self):
        return 1
