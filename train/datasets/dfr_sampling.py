"""AIR/Div sampling with Div reusing the nearest-interval weights."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ResidualSpec:
    low_iso: int
    high_iso: int
    high_weight: float
    low_pair: tuple
    high_pair: tuple
    div_requested: bool
    div_used: bool


def ordered_pair(rng, count=20):
    first = int(rng.randint(count))
    second = int(rng.randint(count - 1))
    if second >= first:
        second += 1
    return first, second


def sample_residual(isos, target, rng, div_probability=.5, count=20):
    isos = np.asarray(isos, dtype=np.int32)
    if len(isos) < 2 or np.any(np.diff(isos) <= 0):
        raise ValueError('At least two sorted unique ISO anchors are required')
    if not isos[0] <= target <= isos[-1]:
        raise ValueError('Target ISO outside the dark-frame range')
    high = int(np.searchsorted(isos, target))
    if high < len(isos) and target == isos[high]:
        pair = ordered_pair(rng, count)
        return ResidualSpec(int(isos[high]), int(isos[high]), 0., pair, pair, False, False)
    low = high - 1
    # Compute once from the nearest neighbors, before choosing the wide bracket.
    weight = float((target - isos[low]) / (isos[high] - isos[low]))
    requested = bool(rng.rand() < div_probability)
    used = requested and low > 0 and high < len(isos) - 1
    if used:
        low = int(rng.randint(low))
        high = int(rng.randint(high + 1, len(isos)))
        pair_low = pair_high = ordered_pair(rng, count)
    else:
        pair_low, pair_high = ordered_pair(rng, count), ordered_pair(rng, count)
    return ResidualSpec(int(isos[low]), int(isos[high]), weight,
                        pair_low, pair_high, requested, bool(used))


def interval_table(isos, epoch, per_interval=8, seed=2026):
    rng = np.random.RandomState((seed + epoch * 100003) % 2 ** 32)
    return np.asarray([np.exp(rng.uniform(np.log(low), np.log(high)))
                       for low, high in zip(isos[:-1], isos[1:])
                       for _ in range(per_interval)], dtype=np.float32)
