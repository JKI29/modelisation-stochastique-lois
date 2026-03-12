from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t


def generate_laws_csv(
	output_path: str | Path,
	n_params: int = 300,
	n_samples: int = 2000,
	seed: int = 42,
) -> pd.DataFrame:
	rng = np.random.default_rng(seed)
	data: dict[str, list] = {}

	# 1. Uniform
	id_law = 1
	for i in range(n_params):
		a = rng.uniform(-2, 1)
		b = a + rng.uniform(1, 6)
		x = rng.uniform(a, b, n_samples)
		col_name = f"Uniforme_{i+1}"
		data[col_name] = ["Uniforme", id_law, f"(a={a:.3f}, b={b:.3f})", *x.tolist()]

	# 2. Normal
	id_law = 2
	for i in range(n_params):
		mu = rng.uniform(-3, 3)
		sigma = rng.uniform(0.4, 2)
		x = rng.normal(mu, sigma, n_samples)
		col_name = f"Normale_{i+1}"
		data[col_name] = ["Normale", id_law, f"(mu={mu:.3f}, sigma={sigma:.3f})", *x.tolist()]

	# 3. Log-normal
	id_law = 3
	for i in range(n_params):
		mu = rng.uniform(0, 1)
		sigma = rng.uniform(0.25, 1)
		x = rng.lognormal(mu, sigma, n_samples)
		col_name = f"LogNormale_{i+1}"
		data[col_name] = ["LogNormale", id_law, f"(mu={mu:.3f}, sigma={sigma:.3f})", *x.tolist()]

	# 4. Gamma
	id_law = 4
	for i in range(n_params):
		k = rng.uniform(0.8, 6)
		theta = rng.uniform(0.4, 2)
		x = rng.gamma(k, theta, n_samples)
		col_name = f"Gamma_{i+1}"
		data[col_name] = ["Gamma", id_law, f"(k={k:.3f}, theta={theta:.3f})", *x.tolist()]

	# 5. Student-t
	id_law = 5
	for i in range(n_params):
		nu = rng.uniform(5, 20)
		mu = rng.uniform(-1, 1)
		s = rng.uniform(0.6, 2)
		x = mu + s * t.rvs(df=nu, size=n_samples, random_state=rng)
		col_name = f"Student_{i+1}"
		data[col_name] = ["Student", id_law, f"(nu={nu:.3f}, mu={mu:.3f}, s={s:.3f})", *x.tolist()]

	# 6. Pareto
	id_law = 6
	for i in range(n_params):
		alpha = rng.uniform(4.5, 8)
		x_m = 1
		x = x_m * (1 + rng.pareto(alpha, n_samples))
		col_name = f"Pareto_{i+1}"
		data[col_name] = ["Pareto", id_law, f"(alpha={alpha:.3f}, x_m={x_m})", *x.tolist()]

	df = pd.DataFrame(data)
	output_path = Path(output_path)
	df.to_csv(output_path, index=False, header=True)
	return df
