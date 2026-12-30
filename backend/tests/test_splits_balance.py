import numpy as np

from classyra.prep.splits import assign


def test_group_sizes_and_classes_are_alike_in_every_part():
    """Images hold several items; no part may collect mostly the small or the large images."""
    rng = np.random.default_rng(0)
    frequency = 1 / np.arange(1, 13)
    frequency /= frequency.sum()
    groups, labels = [], []
    for image in range(3000):
        classes = list(rng.choice(12, size=rng.integers(1, 6), replace=False, p=frequency))
        if 0 in classes:
            classes.append(0)
        groups += [image] * len(classes)
        labels += [[int(c)] for c in classes]
    groups, y = np.array(groups), np.array([row[0] for row in labels])
    sizes = np.bincount(groups)
    for given in (labels, None):
        parts = assign(groups, given, [0.7, 0.15, 0.15], 42)
        for part, ratio in enumerate([0.7, 0.15, 0.15]):
            inside = parts == part
            assert abs(inside.mean() - ratio) < 0.01
            assert abs(sizes[np.unique(groups[inside])].mean() - sizes.mean()) < 0.25
            if given:
                assert abs((y[inside] == 0).mean() - (y == 0).mean()) < 0.02
