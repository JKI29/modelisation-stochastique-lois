import numpy as np
import pandas as pd

from .feature_extraction import CLASS_NAMES, predict_distribution


def simulate_brownian_paths(
	n_paths: int,
	n_steps: int,
	horizon: float,
	seed: int | None = None,
	rng=None,
) -> tuple[np.ndarray, np.ndarray]:
	if rng is None:
		rng = np.random.default_rng(seed)

	time_grid = np.linspace(0.0, horizon, n_steps + 1)
	dt = time_grid[1] - time_grid[0]
	increments = np.sqrt(dt) * rng.normal(size=(n_paths, n_steps))
	paths = np.concatenate(
		[np.zeros((n_paths, 1)), np.cumsum(increments, axis=1)],
		axis=1,
	)

	return time_grid, paths


def simulate_brownian_with_drift(
	brownian_paths: np.ndarray,
	time_grid: np.ndarray,
	mu: float,
	sigma: float,
) -> np.ndarray:
	return mu * time_grid[None, :] + sigma * brownian_paths


def simulate_geometric_brownian_paths(
	n_paths: int,
	n_steps: int,
	horizon: float,
	s0: float,
	mu: float,
	sigma: float,
	seed: int | None = None,
	rng=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
	time_grid, brownian_paths = simulate_brownian_paths(
		n_paths=n_paths,
		n_steps=n_steps,
		horizon=horizon,
		seed=seed,
		rng=rng,
	)
	paths = s0 * np.exp(
		(mu - 0.5 * sigma**2) * time_grid[None, :] + sigma * brownian_paths
	)

	return time_grid, paths


def classify_time_slices(
	paths: np.ndarray,
	time_grid: np.ndarray,
	model,
	*,
	theoretical_mean_fn=None,
	theoretical_std_fn=None,
	start_index: int = 0,
	initial_best_law: str | None = None,
	class_names: list[str] | None = None,
) -> pd.DataFrame:
	if paths.shape[1] != len(time_grid):
		raise ValueError("paths and time_grid must have matching time dimensions")
	if not 0 <= start_index < len(time_grid):
		raise ValueError("start_index must be within the time grid bounds")

	if class_names is None:
		class_names = CLASS_NAMES

	records = []
	for idx in range(start_index, len(time_grid)):
		current_time = time_grid[idx]
		x_cloud = paths[:, idx]

		if current_time == 0.0 and initial_best_law is not None:
			probas = {name: np.nan for name in class_names}
			best_law = initial_best_law
			estimated_mean = float(np.mean(x_cloud))
			estimated_std = 0.0
		else:
			probas, best_law, estimated_mean, estimated_std = predict_distribution(
				x_cloud,
				model,
			)

		row = {
			"time": current_time,
			"predicted_law": best_law,
			"estimated_mean": estimated_mean,
			"estimated_std": estimated_std,
		}
		if theoretical_mean_fn is not None:
			row["theoretical_mean"] = float(theoretical_mean_fn(current_time))
		if theoretical_std_fn is not None:
			row["theoretical_std"] = float(theoretical_std_fn(current_time))

		row.update({f"proba_{name}": value for name, value in probas.items()})
		records.append(row)

	return pd.DataFrame(records)
