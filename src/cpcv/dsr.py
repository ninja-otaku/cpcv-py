"""Deflated Sharpe Ratio corrections (Bailey & Lopez de Prado 2014)."""
from __future__ import annotations

import numpy as np
from scipy import stats


class DSRCorrection:
    """Deflated Sharpe Ratio and related multiple-testing corrections.

    All methods are static/class methods; no instance state needed.
    """

    @staticmethod
    def compute_dsr(
        sharpe: float,
        n_trials: int,
        n_obs: int,  # noqa: N803 - T is standard notation but we rename for linting
        skewness: float = 0.0,
        kurtosis: float = 3.0,
    ) -> float:
        """Compute Deflated Sharpe Ratio (probability SR > benchmark).

        Uses the Probabilistic Sharpe Ratio framework. Deflates observed SR
        by the expected maximum SR from n_trials independent tests.

        Parameters
        ----------
        sharpe : float
            Observed (annualized) Sharpe ratio of the strategy.
        n_trials : int
            Number of strategies/trials tested.
        n_obs : int
            Number of observations (e.g., monthly returns).
        skewness : float
            Skewness of returns (default 0).
        kurtosis : float
            Excess kurtosis of returns (default 3, i.e., normal).
        """
        t_obs = n_obs
        if n_trials <= 1:
            sr_benchmark = 0.0
        else:
            euler_mascheroni = 0.5772156649
            expected_max = (
                (1 - euler_mascheroni) * stats.norm.ppf(1 - 1.0 / n_trials)
                + euler_mascheroni * stats.norm.ppf(1 - 1.0 / (n_trials * np.e))
            )
            sr_benchmark = expected_max / np.sqrt(t_obs)

        # PSR: probability that true SR > sr_benchmark
        sr_std = np.sqrt(
            (1 - skewness * sharpe + (kurtosis - 1) / 4.0 * sharpe**2) / (t_obs - 1)
        )
        if sr_std <= 0:
            return 0.0

        z = (sharpe - sr_benchmark) / sr_std
        return float(stats.norm.cdf(z))

    @staticmethod
    def fdr_bh(p_values: np.ndarray, alpha: float = 0.05) -> np.ndarray:
        """Benjamini-Hochberg False Discovery Rate correction.

        Parameters
        ----------
        p_values : np.ndarray, shape (n,)
        alpha : float
            FDR threshold (default 0.05).

        Returns
        -------
        np.ndarray of bool
            True where null hypothesis is rejected.
        """
        p = np.asarray(p_values, dtype=float)
        n = len(p)
        if n == 0:
            return np.array([], dtype=bool)

        order = np.argsort(p)
        ranks = np.arange(1, n + 1)
        thresholds = alpha * ranks / n

        sorted_p = p[order]
        # Find largest k such that p(k) <= alpha * k / n
        below = sorted_p <= thresholds
        if not below.any():
            reject_sorted = np.zeros(n, dtype=bool)
        else:
            k_max = int(np.max(np.where(below)[0]))
            reject_sorted = np.zeros(n, dtype=bool)
            reject_sorted[: k_max + 1] = True

        reject = np.empty(n, dtype=bool)
        reject[order] = reject_sorted
        return reject

    @staticmethod
    def min_track_record_length(
        target_sr: float,
        benchmark_sr: float,
        skew: float,
        kurt: float,
        alpha: float = 0.05,
    ) -> int:
        """Minimum Track Record Length to achieve PSR >= 1-alpha.

        Parameters
        ----------
        target_sr : float
            Annualized Sharpe ratio of the strategy under test.
        benchmark_sr : float
            Benchmark Sharpe ratio (e.g., 0 for a long-only strategy).
        skew : float
            Skewness of returns.
        kurt : float
            Excess kurtosis of returns.
        alpha : float
            Significance level (default 0.05).

        Returns
        -------
        int
            Minimum number of observations required.
        """
        z_alpha = stats.norm.ppf(1 - alpha)
        sr_diff = target_sr - benchmark_sr
        if sr_diff <= 0:
            raise ValueError("target_sr must be greater than benchmark_sr")

        numer = 1 - skew * target_sr + (kurt - 1) / 4.0 * target_sr**2
        t_min = int(np.ceil(1 + z_alpha**2 * numer / sr_diff**2))
        return max(t_min, 2)
