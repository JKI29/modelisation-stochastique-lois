import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew


CLASS_NAMES = ["Uniforme", "Normale", "LogNormale", "Gamma", "Student", "Pareto"]


def compute_raw(col: pd.Series) -> pd.Series:
	x = col.values.astype(float)
	skewness = skew(x, bias=False)
	kurt = kurtosis(x, fisher=True, bias=False)
	q95, q50, q99 = np.percentile(x, [95, 50, 99])
	ratio_q = (q99 - q50) / (q95 - q50)
	ratio_mm = np.mean(x) / np.median(x)
	q75, q25 = np.percentile(x, [75, 25])
	iqr = q75 - q25
	sigma = np.std(x, ddof=1)
	tail_3sigma = np.mean(np.abs(x) > 3 * sigma)

	return pd.Series([skewness, kurt, iqr, ratio_q, ratio_mm, tail_3sigma])


def clean_with_median(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
	df_clean = df.copy()
	df_clean = df_clean.replace([np.inf, -np.inf], np.nan)

	if verbose:
		anomalies_report = df_clean.isna().sum()
		print(" Nombre d'anomalies detectees par colonne :")
		print(anomalies_report)
		print("\nTotal anomalies :", anomalies_report.sum())

	for col in df_clean.columns:
		median_value = df_clean[col].median()
		df_clean[col] = df_clean[col].fillna(median_value)

	return df_clean


def extract_features_from_cloud(x_cloud: np.ndarray) -> pd.Series:
	s = pd.Series(x_cloud, dtype=float)

	mean = s.mean()
	median = s.median()
	std = s.std(ddof=1)

	base = pd.Series([mean, median, std], index=["mean", "median", "std"])
	extra = compute_raw(s)

	return pd.concat([base, extra])


def predict_distribution(x_cloud: np.ndarray, model):
	feats = extract_features_from_cloud(x_cloud).values.reshape(1, -1)
	probas = model.predict_proba(feats)[0]
	pred_class_idx = model.predict(feats)[0]

	best_law = CLASS_NAMES[pred_class_idx - 1]

	cloud_mean = float(np.mean(x_cloud))
	cloud_std = float(np.std(x_cloud, ddof=1))

	proba_dict = {name: float(p) for name, p in zip(CLASS_NAMES, probas)}

	return proba_dict, best_law, cloud_mean, cloud_std
