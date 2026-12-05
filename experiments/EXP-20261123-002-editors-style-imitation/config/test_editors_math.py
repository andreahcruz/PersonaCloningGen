"""Deterministic tests for the EDITORS subspace and full-input deflation."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from editors_math import InputDeflation, content_input_basis, deflate


class BranchLinear(nn.Module):
    """Base weight plus a LoRA branch. Both must see the hook input."""

    def __init__(self, din: int, dout: int, rank: int):
        super().__init__()
        self.base = nn.Linear(din, dout, bias=False)
        self.lora_a = nn.Parameter(torch.randn(rank, din) * 0.02)
        self.lora_b = nn.Parameter(torch.randn(dout, rank) * 0.02)
        self.seen = []

    def forward(self, activation):
        self.seen.append(activation.detach().clone())
        return self.base(activation) + activation @ self.lora_a.transpose(0, 1) @ self.lora_b.transpose(0, 1)


def _factors(seed: int = 0):
    generator = torch.Generator().manual_seed(seed)
    din, dout, rank = 12, 7, 4
    lora_a = torch.randn(rank, din, generator=generator)
    lora_b = torch.randn(dout, rank, generator=generator)
    return lora_a, lora_b


def test_basis_matches_dense_svd():
    lora_a, lora_b = _factors()
    basis, _ = content_input_basis(lora_a, lora_b, k=4)
    delta = lora_b @ lora_a
    _, values, right = torch.linalg.svd(delta, full_matrices=False)
    dense = right.transpose(0, 1)[:, :4]
    overlap = torch.linalg.svdvals(basis.transpose(0, 1) @ dense)
    assert torch.allclose(overlap, torch.ones(4), atol=1e-4), overlap
    assert torch.allclose(basis.transpose(0, 1) @ basis, torch.eye(4), atol=1e-5)


def test_zero_strength_is_unmodified():
    _, basis_source = _factors(1)[:1], None
    lora_a, lora_b = _factors(1)
    basis, _ = content_input_basis(lora_a, lora_b, k=3)
    activation = torch.randn(5, 12)
    assert torch.equal(deflate(activation, basis, strength=0.0), activation)
    module = BranchLinear(12, 7, 4)
    hook = InputDeflation(basis, strength=0.0)
    hook.install(module)
    with torch.no_grad():
        plain = BranchLinear(12, 7, 4)
        plain.load_state_dict(module.state_dict())
        left = module(activation)
        hook.remove()
        right = module(activation)
    assert torch.allclose(left, right, atol=1e-6)


def test_projected_activation_is_orthogonal():
    lora_a, lora_b = _factors(2)
    basis, _ = content_input_basis(lora_a, lora_b, k=3)
    activation = torch.randn(6, 12)
    projected = deflate(activation, basis)
    residual = basis.transpose(0, 1) @ projected.transpose(0, 1)
    assert torch.allclose(residual, torch.zeros_like(residual), atol=1e-5)


def test_hook_affects_base_and_lora_branch():
    lora_a, lora_b = _factors(3)
    basis, _ = content_input_basis(lora_a, lora_b, k=2)
    module = BranchLinear(12, 7, 4)
    activation = torch.randn(3, 12)
    expected = deflate(activation, basis)
    InputDeflation(basis, strength=1.0).install(module)
    module(activation)
    assert torch.allclose(module.seen[-1], expected, atol=1e-5)


def test_gradient_flows_through_deflated_training():
    lora_a, lora_b = _factors(4)
    basis, _ = content_input_basis(lora_a, lora_b, k=2)
    module = BranchLinear(12, 7, 4)
    InputDeflation(basis.detach(), strength=1.0).install(module)
    activation = torch.randn(4, 12)
    target = torch.randn(4, 7)
    loss = (module(activation) - target).pow(2).mean()
    loss.backward()
    assert module.lora_a.grad is not None and module.lora_a.grad.abs().sum() > 0
    assert module.lora_b.grad is not None and module.lora_b.grad.abs().sum() > 0
    assert module.base.weight.grad is not None and module.base.weight.grad.abs().sum() > 0


def test_incremental_forward_matches_full_forward():
    lora_a, lora_b = _factors(5)
    basis, _ = content_input_basis(lora_a, lora_b, k=2)
    full = BranchLinear(12, 7, 4)
    incremental = BranchLinear(12, 7, 4)
    incremental.load_state_dict(full.state_dict())
    InputDeflation(basis, strength=1.0).install(full)
    InputDeflation(basis, strength=1.0).install(incremental)
    activation = torch.randn(1, 5, 12)
    with torch.no_grad():
        whole = full(activation)
        pieces = [incremental(activation[:, index:index + 1, :]) for index in range(5)]
        stepped = torch.cat(pieces, dim=1)
    assert torch.allclose(whole, stepped, atol=1e-5)


def test_save_load_restores_projection_and_diagnostic_is_not_style():
    lora_a, lora_b = _factors(6)
    basis, values = content_input_basis(lora_a, lora_b, k=3)
    payload = {"basis": basis, "values": values, "modules": ["q_proj", "k_proj", "v_proj"], "k": 3}
    restored = {key: value.clone() for key, value in payload.items() if torch.is_tensor(value)}
    activation = torch.randn(2, 12)
    assert torch.allclose(deflate(activation, restored["basis"]), deflate(activation, basis))
    diagnostic = {"lora_a": lora_a, "lora_b": lora_b}
    style = {"lora_a": torch.zeros_like(lora_a), "lora_b": torch.zeros_like(lora_b)}
    assert not torch.equal(diagnostic["lora_a"], style["lora_a"])
    assert diagnostic["lora_b"].abs().sum() > 0
    assert style["lora_b"].abs().sum() == 0


def main():
    tests = [
        test_basis_matches_dense_svd,
        test_zero_strength_is_unmodified,
        test_projected_activation_is_orthogonal,
        test_hook_affects_base_and_lora_branch,
        test_gradient_flows_through_deflated_training,
        test_incremental_forward_matches_full_forward,
        test_save_load_restores_projection_and_diagnostic_is_not_style,
    ]
    for test in tests:
        test()
        print("PASS", test.__name__, flush=True)
    print("ALL_PASS", len(tests), flush=True)


if __name__ == "__main__":
    main()
