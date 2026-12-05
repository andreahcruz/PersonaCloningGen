"""EDITORS content subspace and activation deflation.

The projection is applied to the full module input. It is not a penalty on the LoRA weights.
"""
from __future__ import annotations

import torch


def content_input_basis(lora_a: torch.Tensor, lora_b: torch.Tensor, k: int, relative_tolerance: float = 1e-5):
    """Return the top-k input basis of ΔW = B A.

    lora_a is (r, din) and lora_b is (dout, r), matching PEFT and Appendix D.
    """
    if lora_a.ndim != 2 or lora_b.ndim != 2:
        raise ValueError("LoRA factors must be matrices")
    if lora_a.shape[0] != lora_b.shape[1]:
        raise ValueError("LoRA rank dimensions do not match")
    if k < 1:
        raise ValueError("k must be positive")
    b_transpose = lora_b.transpose(0, 1).float()
    left, values, _ = torch.linalg.svd(b_transpose, full_matrices=False)
    threshold = relative_tolerance * values[0].clamp_min(1e-12)
    rank = int((values > threshold).sum())
    if rank == 0:
        raise ValueError("content LoRA B factor has no surviving direction")
    q_b = left[:, :rank]
    a_effective = q_b.transpose(0, 1) @ lora_a.float()
    input_vectors, input_values, _ = torch.linalg.svd(a_effective.transpose(0, 1), full_matrices=False)
    used = min(k, int(input_vectors.shape[1]))
    basis = input_vectors[:, :used]
    return basis, input_values[:used]


def projection_matrix(basis: torch.Tensor) -> torch.Tensor:
    return basis @ basis.transpose(0, 1)


def deflate(activation: torch.Tensor, basis: torch.Tensor, strength: float = 1.0) -> torch.Tensor:
    """Remove the component in the column space of basis. strength 0 leaves the input unchanged."""
    if strength == 0:
        return activation
    basis = basis.to(dtype=activation.dtype, device=activation.device)
    coefficient = activation @ basis
    return activation - strength * (coefficient @ basis.transpose(0, 1))


class InputDeflation:
    """Forward pre-hook. The wrapped module, including a LoRA branch, receives the deflated input."""

    def __init__(self, basis: torch.Tensor, strength: float = 1.0):
        self.basis = basis
        self.strength = strength
        self.handle = None

    def __call__(self, module, args):
        activation = args[0]
        projected = deflate(activation, self.basis, self.strength)
        return (projected, *args[1:])

    def install(self, module):
        self.handle = module.register_forward_pre_hook(self)
        return self.handle

    def remove(self):
        if self.handle is not None:
            self.handle.remove()
            self.handle = None
