"""Hierarchical Risk Parity portfolio construction."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform


class HRPPortfolio:
    """Hierarchical Risk Parity (Lopez de Prado 2016).

    Steps:
    1. Compute correlation matrix from returns.
    2. Build distance matrix and hierarchical clustering dendrogram.
    3. Quasi-diagonalization: reorder assets by cluster leaves.
    4. Recursive bisection: allocate weights inversely proportional to cluster variance.
    """

    def __init__(self) -> None:
        self._weights: pd.Series | None = None
        self._returns: pd.DataFrame | None = None

    def fit(self, returns: pd.DataFrame) -> HRPPortfolio:
        """Fit HRP portfolio to historical returns.

        Parameters
        ----------
        returns : pd.DataFrame
            Columns are assets, rows are time periods.
        """
        self._returns = returns.copy()
        cov = returns.cov().values
        corr = returns.corr().values
        assets = returns.columns.tolist()

        # Step 1: distance matrix from correlation
        dist = np.sqrt((1 - corr) / 2.0)
        np.fill_diagonal(dist, 0.0)

        # Step 2: hierarchical clustering (Ward linkage on condensed distance)
        condensed = squareform(dist, checks=False)
        link = hierarchy.linkage(condensed, method="single")

        # Step 3: quasi-diagonalization
        sorted_idx = self._get_quasi_diag(link, len(assets))
        sorted_assets = [assets[i] for i in sorted_idx]
        sorted_cov = pd.DataFrame(cov, index=assets, columns=assets).loc[sorted_assets, sorted_assets].values

        # Step 4: recursive bisection
        weights_arr = self._recursive_bisection(sorted_cov, list(range(len(sorted_assets))))
        self._weights = pd.Series(weights_arr, index=sorted_assets).reindex(assets)
        return self

    def get_weights(self) -> pd.Series:
        """Return portfolio weights as a Series."""
        if self._weights is None:
            raise RuntimeError("Call fit() before get_weights().")
        return self._weights

    @staticmethod
    def _get_quasi_diag(link: np.ndarray, n: int) -> list[int]:
        """Return leaf order from linkage matrix (quasi-diagonalization)."""
        return list(hierarchy.leaves_list(link))

    @staticmethod
    def _cluster_var(cov: np.ndarray, idx: list[int]) -> float:
        """Compute variance of an equal-weighted cluster."""
        sub = cov[np.ix_(idx, idx)]
        w = np.ones(len(idx)) / len(idx)
        return float(w @ sub @ w)

    def _recursive_bisection(self, cov: np.ndarray, items: list[int]) -> np.ndarray:
        """Recursively bisect and allocate weights."""
        weights = np.ones(len(items))
        clusters = [items]

        while clusters:
            new_clusters = []
            for cluster in clusters:
                if len(cluster) < 2:
                    continue
                mid = len(cluster) // 2
                left = cluster[:mid]
                right = cluster[mid:]

                var_left = self._cluster_var(cov, left)
                var_right = self._cluster_var(cov, right)

                total_var = var_left + var_right
                if total_var > 0:
                    alpha = var_right / total_var
                else:
                    alpha = 0.5

                for i in left:
                    weights[i] *= alpha
                for i in right:
                    weights[i] *= 1 - alpha

                if len(left) > 1:
                    new_clusters.append(left)
                if len(right) > 1:
                    new_clusters.append(right)

            clusters = new_clusters

        weights /= weights.sum()
        return weights
