"""Lightweight unit tests for the core library (CPU only, no datasets or model downloads).

    python -m pytest tests -q        # or simply: python tests/test_core.py
"""
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from ra_data import find_span                                    # noqa: E402
from ra_eval import pair_rank_acc, paired_bootstrap              # noqa: E402
from ra_model import relative_losses, pointwise_loss             # noqa: E402

NAN = float("nan")


def _targets(values, col=0):
    """B x 3 target matrix with `values` in column `col` and NaN elsewhere."""
    t = torch.full((len(values), 3), NAN)
    t[:, col] = torch.tensor(values, dtype=torch.float)
    return t


def test_ordered_pairs_with_enough_margin_give_zero_loss():
    t = _targets([1.0, 3.0, 5.0])
    r = torch.tensor([[0.0], [2.0], [4.0]])            # same order, gaps of 2 > margin 1
    src = torch.zeros(3, dtype=torch.long)
    order, _ = relative_losses(r, t, src, attrs=[0])
    assert float(order) == 0.0


def test_reversed_order_is_penalised():
    t = _targets([1.0, 3.0, 5.0])
    r = torch.tensor([[4.0], [2.0], [0.0]])            # exactly the wrong order
    src = torch.zeros(3, dtype=torch.long)
    order, _ = relative_losses(r, t, src, attrs=[0])
    assert float(order) > 1.0


def test_pairs_across_datasets_are_ignored():
    # the two items come from different sources, so no pair may be formed between them
    t = _targets([1.0, 9.0])
    r = torch.tensor([[5.0], [0.0]])
    src = torch.tensor([0, 1])
    order, sim = relative_losses(r, t, src, attrs=[0])
    assert float(order) == 0.0 and float(sim) == 0.0


def test_similar_pairs_use_squared_difference():
    t = _targets([5.0, 5.1])                           # gold gap 0.1 <= 0.25 -> similar pair
    r = torch.tensor([[1.0], [0.0]])
    src = torch.zeros(2, dtype=torch.long)
    order, sim = relative_losses(r, t, src, attrs=[0])
    assert float(order) == 0.0 and math.isclose(float(sim), 1.0)


def test_pointwise_loss_is_zero_for_exact_standardised_targets():
    t = _targets([2.0, 4.0])
    stats = {(0, 0): (3.0, 1.0)}
    r = torch.tensor([[-1.0], [1.0]])                  # (t - mean) / sd
    assert float(pointwise_loss(r, t, torch.zeros(2, dtype=torch.long), [0], stats)) == 0.0


def test_pair_rank_acc():
    gold = [1, 2, 3, 9]
    acc, n = pair_rank_acc([0.1, 0.2, 0.3, 0.9], gold)
    assert acc == 1.0 and n == 6
    acc, _ = pair_rank_acc([0.9, 0.3, 0.2, 0.1], gold)
    assert acc == 0.0
    acc, n = pair_rank_acc([0.1, 0.2, 0.3, 0.9], gold, groups=["a", "a", "b", "b"])
    assert n == 2 and acc == 1.0                       # only pairs inside the same group


def test_paired_bootstrap_detects_a_better_model():
    rng = np.random.default_rng(0)
    gold = rng.uniform(1, 9, 200)
    good = gold + rng.normal(0, 0.5, 200)
    bad = gold + rng.normal(0, 3.0, 200)
    diff, lo, hi, _ = paired_bootstrap("rank_acc", good, bad, gold, B=200)
    assert diff > 0 and lo > 0


def test_find_span():
    assert find_span("The Battery life is great", "battery life") == (4, 16)
    assert find_span("no match here", "screen") == (-1, -1)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok ", t.__name__)
    print(f"{len(tests)} tests passed")
