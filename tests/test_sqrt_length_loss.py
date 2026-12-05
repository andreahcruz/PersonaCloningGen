"""CPU contract for square-root window loss. No model weights and no GPU."""

import json
from pathlib import Path

import torch

from host_finetune.sqrt_length_loss import (
    ALPHA,
    accumulation_divisor_applied,
    loss_shares,
    microbatch_loss,
    reference_loss,
    shifted_supervised_count,
    window_denominator,
)

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config/proposed_exposure_plan.jsonl"
PLAN_SHA = "0d15f7ff20d5adb1f41fe51a731e12100d0d9d13091da42856a90dab475f2d17"


def _plan_rows():
    rows = []
    with PLAN.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _sums(weight, values):
    return [weight * sum(example) for example in values]


def test_alpha_half_matches_the_written_objective():
    counts = [4, 1, 9]
    values = [[1.0, 3.0, 5.0, 7.0], [2.0], [1.0, 1.0, 1.0, 4.0, 4.0, 4.0, 8.0, 8.0, 2.0]]
    weight = torch.tensor(1.5, requires_grad=True)
    sums = _sums(weight, values)
    got = reference_loss(sums, counts, ALPHA)
    means = [sum(example) / len(example) for example in values]
    numerator = sum((count ** 0.5) * mean for count, mean in zip(counts, means))
    denominator = sum(count ** 0.5 for count in counts)
    assert torch.allclose(got, weight * numerator / denominator)


def test_endpoints_recover_token_mean_and_equal_examples():
    counts = [1, 4]
    values = [[1.0], [4.0, 4.0, 4.0, 4.0]]
    weight = torch.tensor(2.0)
    sums = _sums(weight, values)
    token_mean = weight * (1.0 + 16.0) / 5
    example_mean = weight * (1.0 + 4.0) / 2
    assert torch.allclose(reference_loss(sums, counts, 1.0), token_mean)
    assert torch.allclose(reference_loss(sums, counts, 0.0), example_mean)
    sqrt_loss = reference_loss(sums, counts, 0.5)
    assert not torch.allclose(sqrt_loss, token_mean)
    assert not torch.allclose(sqrt_loss, example_mean)


def _fresh(values):
    weight = torch.tensor(0.75, requires_grad=True)
    return weight, _sums(weight, values)


def test_accumulated_microbatch_gradients_match_the_reference():
    counts = [2, 8, 3, 5, 1, 13, 4, 6, 2, 9, 7, 1, 4, 11, 3, 8]
    values = [[float((index + 1) * (token + 1)) for token in range(count)] for index, count in enumerate(counts)]
    denominator = window_denominator(counts, ALPHA)
    weight, sums = _fresh(values)
    for token_sum, count in zip(sums, counts):
        microbatch_loss(token_sum, count, denominator, ALPHA).backward()
    accumulated = weight.grad.detach().clone()
    weight, sums = _fresh(values)
    reference_loss(sums, counts, ALPHA).backward()
    assert torch.allclose(accumulated, weight.grad)


def test_rejected_reductions_do_not_match_sqrt_gradients():
    counts = [1, 100, 4]
    values = [[2.0], [1.0] * 100, [3.0, 5.0, 7.0, 9.0]]
    denominator = window_denominator(counts, ALPHA)

    def gradient_of(build):
        weight, sums = _fresh(values)
        terms = build(weight, sums)
        total = terms[0]
        for term in terms[1:]:
            total = total + term
        total.backward()
        return weight.grad.detach().clone()

    correct = gradient_of(
        lambda weight, sums: [microbatch_loss(token_sum, count, denominator, ALPHA) for token_sum, count in zip(sums, counts)]
    )
    unnormalized = gradient_of(
        lambda weight, sums: [(count ** 0.5) * (token_sum / count) for token_sum, count in zip(sums, counts)]
    )
    divided_by_steps = gradient_of(
        lambda weight, sums: [microbatch_loss(token_sum, count, denominator, ALPHA) / 16 for token_sum, count in zip(sums, counts)]
    )
    token_mean = gradient_of(
        lambda weight, sums: [token_sum / sum(counts) for token_sum in sums]
    )
    assert not torch.allclose(correct, unnormalized)
    assert not torch.allclose(correct, divided_by_steps)
    assert not torch.allclose(correct, token_mean)
    assert torch.allclose(unnormalized, correct * denominator)


def test_one_shared_divisor_cannot_serve_unequal_lengths():
    counts = [4, 16]
    sums = [torch.tensor(8.0), torch.tensor(32.0)]
    denominator = window_denominator(counts, ALPHA)
    first = microbatch_loss(sums[0], counts[0], denominator, ALPHA)
    # The shared-divisor implementation would reuse the first example's divisor.
    shared = (counts[0] ** 0.5) * denominator
    second_if_shared = sums[1] / shared
    second = microbatch_loss(sums[1], counts[1], denominator, ALPHA)
    assert not torch.allclose(second_if_shared, second)
    assert torch.allclose(first + second, reference_loss(sums, counts, ALPHA))


def test_trainer_does_not_divide_when_the_segment006_flags_hold():
    assert accumulation_divisor_applied(
        num_items_in_batch_supplied=True,
        model_accepts_loss_kwargs=True,
    ) is False
    assert accumulation_divisor_applied(
        num_items_in_batch_supplied=False,
        model_accepts_loss_kwargs=True,
    ) is True
    assert accumulation_divisor_applied(
        num_items_in_batch_supplied=True,
        model_accepts_loss_kwargs=False,
    ) is True


def test_shifted_count_matches_installed_causal_lm_loss():
    from transformers.loss.loss_utils import ForCausalLMLoss

    labels = torch.tensor([[-100, -100, 1, 2, 3]])
    assert shifted_supervised_count(labels) == 3
    logits = torch.zeros(1, 5, 6)
    logits[0, :, 1] = 2.0
    token_sum = torch.nn.functional.cross_entropy(
        logits[:, :-1].reshape(-1, 6),
        labels[:, 1:].reshape(-1),
        ignore_index=-100,
        reduction="sum",
    )
    counts = [3, 5]
    denominator = window_denominator(counts, ALPHA)
    divisor = (3 ** 0.5) * denominator
    installed = ForCausalLMLoss(logits, labels, 6, torch.tensor(divisor))
    expected = microbatch_loss(token_sum, 3, denominator, ALPHA)
    assert torch.allclose(installed, expected)
    window_items = torch.tensor(float(sum(counts)))
    token_mean = ForCausalLMLoss(logits, labels, 6, window_items)
    assert not torch.allclose(token_mean, expected)


def test_plan_shares_and_full_targets_stay_put():
    import hashlib

    digest = hashlib.sha256(PLAN.read_bytes()).hexdigest()
    assert digest == PLAN_SHA
    rows = _plan_rows()
    before = [(row["row_id"], row["supervised_tokens"]) for row in rows]
    shares = loss_shares(rows, ALPHA)
    assert before == [(row["row_id"], row["supervised_tokens"]) for row in rows]
    assert len(rows) == 4000
    assert abs(sum(shares.values()) - 1) < 1e-12
    assert abs(shares["complete_article"] - 0.5772841534313976) < 1e-12
    assert abs(shares["continuation"] - 0.1838132877018014) < 1e-12
    assert abs(shares["opening"] - 0.14322729453534377) < 1e-12
    assert abs(shares["x"] - 0.047905887909692954) < 1e-12
    assert abs(shares["linkedin"] - 0.04776937642176417) < 1e-12
    token_shares = loss_shares(rows, 1.0)
    assert abs(token_shares["complete_article"] - 0.685657) < 1e-4
    assert shares["complete_article"] > shares["continuation"] > shares["opening"]
