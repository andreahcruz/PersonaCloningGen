"""Verified native backend selection for future isolated model execution.

Use only after resource gates pass. Scope preserves all tensors/masks/causality.
No automatic fallback: an unsupported cuDNN call raises instead of using math.
"""
from contextlib import contextmanager

@contextmanager
def native_cudnn_attention():
    from torch.nn.attention import sdpa_kernel, SDPBackend
    with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
        yield
