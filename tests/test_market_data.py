from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
	sys.path.insert(0, str(SRC))

from distribution_learner.market_data import (  # noqa: E402
	analyze_return_series,
	compute_log_returns,
	extract_close_prices,
	probability_table,
	rolling_window_analysis,
)


class _DummyModel:
	def predict_proba(self, X):
		return np.array([[0.05, 0.1, 0.1, 0.05, 0.6, 0.1]])

	def predict(self, X):
		return np.array([5])


def test_extract_close_prices_handles_multiindex():
	columns = pd.MultiIndex.from_tuples(
		[("Open", "AAA"), ("Close", "AAA"), ("Volume", "AAA")]
	)
	market_data = pd.DataFrame(
		[[1.0, 2.0, 10], [1.5, 2.5, 12]],
		columns=columns,
	)
	close_prices = extract_close_prices(market_data)
	assert close_prices.tolist() == [2.0, 2.5]


def test_compute_log_returns_drops_first_value():
	close_prices = pd.Series([100.0, 110.0, 121.0])
	log_returns = compute_log_returns(close_prices)
	assert len(log_returns) == 2
	assert np.allclose(log_returns.values, [np.log(1.1), np.log(1.1)])


def test_probability_table_sorted_descending():
	table = probability_table({"A": 0.1, "B": 0.7, "C": 0.2})
	assert table.iloc[0]["law"] == "B"


def test_analyze_return_series_returns_summary_dict():
	series = pd.Series(np.random.normal(0.0, 1.0, size=100))
	analysis = analyze_return_series(series, _DummyModel())
	assert analysis["best_law"] == "Student"
	assert "probability_table" in analysis


def test_rolling_window_analysis_builds_dataframe():
	index = pd.date_range("2024-01-01", periods=8, freq="D")
	series = pd.Series(np.random.normal(0.0, 1.0, size=8), index=index)
	results = rolling_window_analysis(series, _DummyModel(), window_size=4, step_size=2)
	assert list(results.columns[:4]) == [
		"date",
		"predicted_law",
		"estimated_mean",
		"estimated_std",
	]
	assert len(results) == 3