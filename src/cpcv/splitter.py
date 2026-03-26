"""Combinatorial Purged Cross-Validation splitter."""
from __future__ import annotations

from collections.abc import Iterator
from itertools import combinations
from math import comb

import numpy as np
from sklearn.model_selection import BaseCrossValidator


class CPCVSplitter(BaseCrossValidator):
    """Combinatorial Purged Cross-Validation with embargo.

    Generates C(n_splits, n_test_splits) train/test splits.
    Purging removes train samples whose labels overlap the test window.
    Embargo removes train samples within embargo_pct * total_obs of test start.

    Parameters
    ----------
    n_splits : int
        Total number of groups to split data into.
    n_test_splits : int
        Number of groups used as test set per combination.
    embargo_pct : float
        Fraction of total observations to use as embargo buffer.
    """

    def __init__(self, n_splits: int = 6, n_test_splits: int = 2, embargo_pct: float = 0.01) -> None:
        self.n_splits = n_splits
        self.n_test_splits = n_test_splits
        self.embargo_pct = embargo_pct

    def get_n_splits(self, X=None, y=None, groups=None) -> int:  # noqa: N803
        """Return number of splits (C(n_splits, n_test_splits))."""
        return comb(self.n_splits, self.n_test_splits)

    def split(self, X, y=None, groups=None) -> Iterator[tuple[np.ndarray, np.ndarray]]:  # noqa: N803
        """Generate train/test indices for each combination.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : ignored
        groups : ignored

        Yields
        ------
        train_idx, test_idx : np.ndarray
        """
        n_samples = len(X)
        indices = np.arange(n_samples)

        # Split indices into n_splits groups
        group_bounds = np.array_split(indices, self.n_splits)
        embargo_size = int(self.embargo_pct * n_samples)

        for test_groups in combinations(range(self.n_splits), self.n_test_splits):
            test_groups_set = set(test_groups)

            # Collect test indices
            test_idx = np.concatenate([group_bounds[g] for g in test_groups])
            test_start = test_idx.min()
            test_end = test_idx.max()

            # Collect candidate train indices (not in test groups)
            train_candidates = np.concatenate(
                [group_bounds[g] for g in range(self.n_splits) if g not in test_groups_set]
            )

            # Purging: remove train samples whose index falls within test window
            purged_mask = (train_candidates >= test_start) & (train_candidates <= test_end)
            train_after_purge = train_candidates[~purged_mask]

            # Embargo: remove train samples within embargo_size steps before test_start
            embargo_start = max(0, test_start - embargo_size)
            embargo_mask = (train_after_purge >= embargo_start) & (train_after_purge < test_start)
            train_idx = train_after_purge[~embargo_mask]

            yield np.sort(train_idx), np.sort(test_idx)

    def _iter_test_indices(self, X=None, y=None, groups=None):  # noqa: N803
        """Required by BaseCrossValidator but split() overrides."""
        n_samples = len(X)
        indices = np.arange(n_samples)
        group_bounds = np.array_split(indices, self.n_splits)
        for test_groups in combinations(range(self.n_splits), self.n_test_splits):
            test_idx = np.concatenate([group_bounds[g] for g in test_groups])
            yield np.sort(test_idx)
