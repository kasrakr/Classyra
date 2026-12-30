"""Assign samples to parts or folds. A group (for example a source image) is never divided."""

import numpy as np


def assign(
    groups: np.ndarray, labels: list[list[int]] | None, ratios: list[float], seed: int
) -> np.ndarray:
    """Returns a part number (index into `ratios`) per sample.

    `groups` holds one value per sample; equal values travel together. With `labels` (class indices per
    sample, one or many) the split is stratified: the rarest classes are placed first, each into the part
    that is furthest below its share of that class.
    """
    n = len(groups)
    _, unit_of = np.unique(groups, return_inverse=True)
    members: list[list[int]] = [[] for _ in range(unit_of.max() + 1)] if n else []
    for sample, unit in enumerate(unit_of):
        members[unit].append(sample)
    share = np.asarray(ratios, dtype=float)
    share = share / share.sum()
    need = share * n
    order = np.random.default_rng(seed).permutation(len(members))
    open_parts = share > 0

    # Only outsized groups (over 1% of the data) go first, so that the others can even out the sizes. The
    # rest keep their random order: placing every group by size would fill the largest part with the big
    # groups and leave the other parts only small ones.
    def outsized(unit):
        return len(members[unit]) if len(members[unit]) > max(1, n // 100) else 0

    if labels is None:
        order = sorted(order, key=lambda u: -outsized(u))
    else:
        classes = 1 + max((c for row in labels for c in row), default=0)
        totals = np.zeros(classes)
        for row in labels:
            for c in row:
                totals[c] += 1
        class_need = np.outer(share, totals)

        def rarity(unit):
            return min((totals[c] for i in members[unit] for c in labels[i]), default=np.inf)

        order = sorted(order, key=lambda u: (rarity(u), -outsized(u)))

    part_of = np.zeros(n, dtype=int)
    for unit in order:
        rows = members[unit]
        deficit = np.where(open_parts, need, -np.inf)
        if labels is None:
            part = int(np.argmax(deficit))
        else:
            present = [c for i in rows for c in labels[i]]
            if present:
                rare = min(present, key=lambda c: (totals[c], c))
                wanted = np.where(open_parts, class_need[:, rare], -np.inf)
                # Largest shortfall of the rare class; ties go to the part short of samples.
                part = max(range(len(share)), key=lambda p: (wanted[p], deficit[p]))
            else:
                part = int(np.argmax(deficit))
            for i in rows:
                for c in labels[i]:
                    class_need[part, c] -= 1
        need[part] -= len(rows)
        part_of[rows] = part
    return part_of
