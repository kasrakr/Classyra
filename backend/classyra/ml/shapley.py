"""SHAP values: the Shapley value of each input of one prediction.

The "players" are the original inputs (table columns, or words of a text), so the numbers can be read
against what was typed in. The value of a coalition is the model's score when those inputs keep their
values and the others are taken from background rows (interventional SHAP). Any model can be explained.
With few inputs the values are exact; with more they are estimated by sampling random orders
(Štrumbelj and Kononenko, 2014). Either way they add up to `score - base`.
"""

from collections.abc import Callable
from math import factorial

import numpy as np

EXACT_UP_TO = 11


def values(score: Callable[[np.ndarray], np.ndarray], inputs: int, budget: int, seed: int = 0):
    """(contributions, base, score of the full input, exact, orders sampled).

    `score` takes a boolean array (coalitions, inputs), True where the input is kept, and returns one number per
    coalition. `budget` is about how many coalitions to try when sampling.
    """
    if inputs <= EXACT_UP_TO:
        codes = np.arange(2**inputs)
        masks = (codes[:, None] >> np.arange(inputs)) & 1 == 1
        found = np.asarray(score(masks), dtype=float)
        sizes = masks.sum(axis=1)
        weight = np.array([factorial(s) * factorial(inputs - s - 1) / factorial(inputs) for s in range(inputs)])
        result = np.zeros(inputs)
        for i in range(inputs):
            without = codes[~masks[:, i]]
            result[i] = np.sum(weight[sizes[without]] * (found[without | (1 << i)] - found[without]))
        return result, float(found[0]), float(found[-1]), True, 0

    pairs = max(2, budget // (2 * (inputs - 1)))
    rng = np.random.default_rng(seed)
    orders = []
    for _ in range(pairs):
        order = rng.permutation(inputs)
        orders += [order, order[::-1]]  # an order and its reverse lower the variance
    masks = [np.zeros(inputs, dtype=bool), np.ones(inputs, dtype=bool)]
    for order in orders:
        kept = np.zeros(inputs, dtype=bool)
        for i in order[:-1]:
            kept[i] = True
            masks.append(kept.copy())
    found = np.asarray(score(np.array(masks)), dtype=float)
    empty, full, steps = found[0], found[1], found[2:].reshape(len(orders), inputs - 1)
    result = np.zeros(inputs)
    for order, row in zip(orders, steps):
        result[order] += np.diff(np.concatenate([[empty], row, [full]]))
    return result / len(orders), float(empty), float(full), False, len(orders)
