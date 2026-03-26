"""Phase 1 tests for cpcv package."""
from __future__ import annotations

from math import comb

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from cpcv import CPCVSplitter, DSRCorrection, HRPPortfolio

# ---------------------------------------------------------------------------
# CPCVSplitter tests
# ---------------------------------------------------------------------------

class TestCPCVSplitter:
    def test_get_n_splits(self):
        splitter = CPCVSplitter(n_splits=6, n_test_splits=2)
        assert splitter.get_n_splits() == 15  # C(6,2)

    def test_get_n_splits_c52(self):
        splitter = CPCVSplitter(n_splits=5, n_test_splits=2)
        assert splitter.get_n_splits() == 10

    def test_split_yields_correct_count(self):
        splitter = CPCVSplitter(n_splits=5, n_test_splits=2)
        x_data = np.arange(100).reshape(100, 1)
        splits = list(splitter.split(x_data))
        assert len(splits) == 10

    def test_split_no_overlap(self):
        splitter = CPCVSplitter(n_splits=5, n_test_splits=2, embargo_pct=0.0)
        x_data = np.arange(100).reshape(100, 1)
        for train, test in splitter.split(x_data):
            overlap = np.intersect1d(train, test)
            assert len(overlap) == 0, f"Train/test overlap: {overlap}"

    def test_split_indices_dtype(self):
        splitter = CPCVSplitter(n_splits=4, n_test_splits=1)
        x_data = np.random.randn(80, 3)
        for train, test in splitter.split(x_data):
            assert train.dtype == np.intp or np.issubdtype(train.dtype, np.integer)
            assert test.dtype == np.intp or np.issubdtype(test.dtype, np.integer)

    def test_embargo_reduces_train_size(self):
        splitter_no_embargo = CPCVSplitter(n_splits=5, n_test_splits=2, embargo_pct=0.0)
        splitter_embargo = CPCVSplitter(n_splits=5, n_test_splits=2, embargo_pct=0.05)
        x_data = np.arange(200).reshape(200, 1)
        for (tr_no, _), (tr_em, _) in zip(
            splitter_no_embargo.split(x_data), splitter_embargo.split(x_data)
        ):
            assert len(tr_em) <= len(tr_no)

    def test_split_all_indices_covered(self):
        """All indices should appear in at least one test set across all splits."""
        splitter = CPCVSplitter(n_splits=5, n_test_splits=2)
        x_data = np.arange(100).reshape(100, 1)
        all_test = np.concatenate([test for _, test in splitter.split(x_data)])
        assert len(np.unique(all_test)) == 100

    @given(st.integers(min_value=4, max_value=8), st.integers(min_value=1, max_value=3))
    @settings(max_examples=20)
    def test_split_hypothesis(self, n_splits, n_test_splits):
        if n_test_splits >= n_splits:
            return
        splitter = CPCVSplitter(n_splits=n_splits, n_test_splits=n_test_splits, embargo_pct=0.01)
        x_data = np.arange(n_splits * 20).reshape(-1, 1)
        splits = list(splitter.split(x_data))
        assert len(splits) == comb(n_splits, n_test_splits)
        for train, test in splits:
            assert len(np.intersect1d(train, test)) == 0


# ---------------------------------------------------------------------------
# DSRCorrection tests
# ---------------------------------------------------------------------------

class TestDSRCorrection:
    def test_compute_dsr_high_sharpe(self):
        # High Sharpe with few trials -> DSR close to 1
        dsr = DSRCorrection.compute_dsr(sharpe=3.0, n_trials=5, n_obs=252)
        assert 0.5 <= dsr <= 1.0

    def test_compute_dsr_low_sharpe_many_trials(self):
        # Low Sharpe with very many trials -> DSR below 0.5
        dsr = DSRCorrection.compute_dsr(sharpe=0.3, n_trials=5000, n_obs=60)
        assert 0.0 <= dsr <= 0.5

    def test_compute_dsr_range(self):
        dsr = DSRCorrection.compute_dsr(sharpe=1.5, n_trials=20, n_obs=120)
        assert 0.0 <= dsr <= 1.0

    def test_compute_dsr_single_trial(self):
        # With 1 trial, benchmark SR = 0
        dsr = DSRCorrection.compute_dsr(sharpe=1.0, n_trials=1, n_obs=100)
        assert dsr > 0.5  # Should be quite confident

    def test_fdr_bh_all_significant(self):
        p_values = np.array([0.001, 0.005, 0.003, 0.002])
        reject = DSRCorrection.fdr_bh(p_values, alpha=0.05)
        assert all(reject)

    def test_fdr_bh_none_significant(self):
        p_values = np.array([0.5, 0.6, 0.7, 0.8])
        reject = DSRCorrection.fdr_bh(p_values, alpha=0.05)
        assert not any(reject)

    def test_fdr_bh_mixed(self):
        p_values = np.array([0.001, 0.01, 0.4, 0.9])
        reject = DSRCorrection.fdr_bh(p_values, alpha=0.05)
        assert reject[0]
        assert reject[1]
        assert not reject[2]
        assert not reject[3]

    def test_fdr_bh_empty(self):
        reject = DSRCorrection.fdr_bh(np.array([]), alpha=0.05)
        assert len(reject) == 0

    def test_fdr_bh_preserves_order(self):
        """BH should handle unsorted p-values correctly."""
        p_values = np.array([0.9, 0.001, 0.5, 0.002])
        reject = DSRCorrection.fdr_bh(p_values, alpha=0.05)
        assert not reject[0]
        assert reject[1]
        assert not reject[2]
        assert reject[3]

    def test_min_track_record_length_basic(self):
        t_val = DSRCorrection.min_track_record_length(
            target_sr=1.0, benchmark_sr=0.0, skew=0.0, kurt=3.0, alpha=0.05
        )
        assert isinstance(t_val, int)
        assert t_val > 0

    def test_min_track_record_length_higher_sr_shorter(self):
        t1 = DSRCorrection.min_track_record_length(1.0, 0.0, 0.0, 3.0, 0.05)
        t2 = DSRCorrection.min_track_record_length(2.0, 0.0, 0.0, 3.0, 0.05)
        assert t2 < t1  # Higher SR needs fewer observations

    def test_min_track_record_length_raises_on_bad_sr(self):
        with pytest.raises(ValueError):
            DSRCorrection.min_track_record_length(0.5, 1.0, 0.0, 3.0, 0.05)

    @given(
        st.floats(min_value=0.5, max_value=5.0),
        st.floats(min_value=-2.0, max_value=0.0),
        st.floats(min_value=-1.0, max_value=1.0),
        st.floats(min_value=0.0, max_value=10.0),
    )
    @settings(max_examples=30)
    def test_min_track_record_length_hypothesis(self, target_sr, bench_sr, skew, kurt):
        if target_sr <= bench_sr:
            return
        t_val = DSRCorrection.min_track_record_length(target_sr, bench_sr, skew, kurt, 0.05)
        assert isinstance(t_val, int)
        assert t_val >= 2


# ---------------------------------------------------------------------------
# HRPPortfolio tests
# ---------------------------------------------------------------------------

class TestHRPPortfolio:
    @pytest.fixture
    def returns_df(self):
        np.random.seed(42)
        n = 252
        assets = ["AAPL", "MSFT", "GOOG", "AMZN", "META"]
        data = np.random.randn(n, len(assets)) * 0.01
        return pd.DataFrame(data, columns=assets)

    def test_fit_returns_self(self, returns_df):
        hrp = HRPPortfolio()
        result = hrp.fit(returns_df)
        assert result is hrp

    def test_weights_sum_to_one(self, returns_df):
        hrp = HRPPortfolio().fit(returns_df)
        weights = hrp.get_weights()
        assert abs(weights.sum() - 1.0) < 1e-10

    def test_weights_are_positive(self, returns_df):
        hrp = HRPPortfolio().fit(returns_df)
        weights = hrp.get_weights()
        assert (weights > 0).all()

    def test_weights_index_matches_columns(self, returns_df):
        hrp = HRPPortfolio().fit(returns_df)
        weights = hrp.get_weights()
        assert set(weights.index) == set(returns_df.columns)

    def test_get_weights_without_fit_raises(self):
        hrp = HRPPortfolio()
        with pytest.raises(RuntimeError):
            hrp.get_weights()

    def test_two_asset_portfolio(self):
        np.random.seed(0)
        returns = pd.DataFrame(np.random.randn(100, 2), columns=["A", "B"])
        hrp = HRPPortfolio().fit(returns)
        w = hrp.get_weights()
        assert abs(w.sum() - 1.0) < 1e-10
        assert len(w) == 2

    def test_highly_correlated_assets_lower_weight(self):
        """Correlated assets should collectively get less weight than diverse ones."""
        np.random.seed(42)
        n = 500
        common = np.random.randn(n) * 0.01
        a = common + np.random.randn(n) * 0.001
        b = common + np.random.randn(n) * 0.001
        c = np.random.randn(n) * 0.01
        returns = pd.DataFrame({"A": a, "B": b, "C": c})
        hrp = HRPPortfolio().fit(returns)
        w = hrp.get_weights()
        assert w["A"] + w["B"] < 0.85

    @given(st.integers(min_value=2, max_value=10))
    @settings(max_examples=15)
    def test_hrp_n_assets_hypothesis(self, n_assets):
        np.random.seed(n_assets)
        returns = pd.DataFrame(
            np.random.randn(200, n_assets) * 0.01,
            columns=[f"A{i}" for i in range(n_assets)]
        )
        hrp = HRPPortfolio().fit(returns)
        w = hrp.get_weights()
        assert abs(w.sum() - 1.0) < 1e-10
        assert (w > 0).all()
