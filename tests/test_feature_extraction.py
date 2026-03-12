from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
	sys.path.insert(0, str(SRC))

from distribution_learner.feature_extraction import (
	clean_with_median,
	compute_raw,
	extract_features_from_cloud,
	predict_distribution,
)


class _DummyModel:
	def predict_proba(self, X):
		return np.array([[0.1, 0.2, 0.3, 0.1, 0.2, 0.1]])

	def predict(self, X):
		return np.array([3])


def test_compute_raw_shape_and_finite():
	col = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
	feats = compute_raw(col)
	assert len(feats) == 6
	assert np.isfinite(feats.values).all()


def test_clean_with_median_removes_nan_inf():
	df = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [np.inf, 2.0, -np.inf]})
	cleaned = clean_with_median(df)
	assert not cleaned.isna().any().any()
	assert np.isfinite(cleaned.values).all()


def test_extract_features_from_cloud_length():
	x = np.random.normal(0.0, 1.0, size=100)
	feats = extract_features_from_cloud(x)
	assert len(feats) == 9


def test_predict_distribution_outputs():
	x = np.random.normal(0.0, 1.0, size=100)
	model = _DummyModel()
	probas, best_law, mean, std = predict_distribution(x, model)
	assert isinstance(probas, dict)
	assert best_law == "LogNormale"
	assert isinstance(mean, float)
	assert isinstance(std, float)
