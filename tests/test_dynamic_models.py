from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
	sys.path.insert(0, str(SRC))

from distribution_learner.dynamic_models import (  # noqa: E402
	classify_time_slices,
	simulate_brownian_paths,
	simulate_brownian_with_drift,
	simulate_geometric_brownian_paths,
)


class _DummyModel:
	def predict_proba(self, X):
		return np.array([[0.1, 0.6, 0.1, 0.05, 0.1, 0.05]])

	def predict(self, X):
		return np.array([2])


def test_simulate_brownian_paths_shape_and_origin():
	time_grid, paths = simulate_brownian_paths(20, 10, 1.0, seed=42)
	assert time_grid.shape == (11,)
	assert paths.shape == (20, 11)
	assert np.allclose(paths[:, 0], 0.0)


def test_simulate_brownian_with_drift_preserves_shape():
	time_grid, paths = simulate_brownian_paths(10, 8, 1.0, seed=42)
	drift_paths = simulate_brownian_with_drift(paths, time_grid, mu=0.3, sigma=1.2)
	assert drift_paths.shape == paths.shape


def test_simulate_geometric_brownian_paths_positive():
	time_grid, geo_paths = simulate_geometric_brownian_paths(
		10,
		8,
		1.0,
		s0=1.0,
		mu=0.5,
		sigma=0.2,
		seed=42,
	)
	assert time_grid.shape[0] == geo_paths.shape[1]
	assert np.all(geo_paths > 0.0)


def test_classify_time_slices_builds_expected_columns():
	time_grid = np.array([0.0, 0.5, 1.0])
	paths = np.array(
		[
			[0.0, 0.1, 0.3],
			[0.0, -0.2, 0.1],
			[0.0, 0.05, -0.1],
		]
	)
	results = classify_time_slices(
		paths,
		time_grid,
		_DummyModel(),
		theoretical_mean_fn=lambda t: t,
		theoretical_std_fn=lambda t: np.sqrt(t),
		initial_best_law="Normale",
	)
	assert list(results["predicted_law"]) == ["Normale", "Normale", "Normale"]
	assert "theoretical_mean" in results.columns
	assert "theoretical_std" in results.columns
	assert pd.isna(results.loc[0, "proba_Normale"])