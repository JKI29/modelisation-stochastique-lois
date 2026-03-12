import numpy as np
import pandas as pd

from .feature_extraction import predict_distribution


def extract_close_prices(market_data: pd.DataFrame) -> pd.Series:
	if isinstance(market_data.columns, pd.MultiIndex):
		close_prices = market_data.xs("Close", axis=1, level=0).iloc[:, 0]
	else:
		close_prices = market_data["Close"]

	return close_prices.dropna()


def download_market_data(
	ticker: str,
	start_date: str,
	end_date: str,
	*,
	auto_adjust: bool = True,
	progress: bool = False,
) -> pd.DataFrame:
	import yfinance as yf

	market_data = yf.download(
		ticker,
		start=start_date,
		end=end_date,
		auto_adjust=auto_adjust,
		progress=progress,
	)
	close_prices = extract_close_prices(market_data)

	return close_prices.to_frame(name="close")


def compute_log_returns(close_prices: pd.Series) -> pd.Series:
	log_returns = np.log(close_prices / close_prices.shift(1)).dropna()
	log_returns.name = "log_return"
	return log_returns


def probability_table(probas: dict[str, float]) -> pd.DataFrame:
	return pd.DataFrame(
		{
			"law": list(probas.keys()),
			"probability": list(probas.values()),
		}
	).sort_values("probability", ascending=False)


def analyze_return_series(log_returns: pd.Series, model) -> dict[str, object]:
	probas, best_law, estimated_mean, estimated_std = predict_distribution(
		log_returns.values,
		model,
	)
	return {
		"probas": probas,
		"best_law": best_law,
		"predicted_law": best_law,
		"estimated_mean": estimated_mean,
		"estimated_std": estimated_std,
		"sample_size": int(len(log_returns)),
		"probability_table": probability_table(probas),
	}


def rolling_window_analysis(
	series: pd.Series,
	model,
	window_size: int,
	step_size: int = 1,
) -> pd.DataFrame:
	records = []
	for end_idx in range(window_size, len(series) + 1, step_size):
		window = series.iloc[end_idx - window_size : end_idx]
		probas, best_law, estimated_mean, estimated_std = predict_distribution(
			window.values,
			model,
		)

		row = {
			"date": window.index[-1],
			"predicted_law": best_law,
			"estimated_mean": estimated_mean,
			"estimated_std": estimated_std,
			"empirical_mean": float(window.mean()),
			"empirical_std": float(window.std(ddof=0)),
		}
		row.update({f"proba_{name}": value for name, value in probas.items()})
		records.append(row)

	return pd.DataFrame(records)


def analyze_multiple_tickers(
	tickers: list[str],
	start_date: str,
	end_date: str,
	model,
) -> pd.DataFrame:
	records = []
	for ticker in tickers:
		market_data = download_market_data(ticker, start_date, end_date)
		log_returns = compute_log_returns(market_data["close"])
		probas, best_law, estimated_mean, estimated_std = predict_distribution(
			log_returns.values,
			model,
		)

		row = {
			"ticker": ticker,
			"n_obs": int(len(log_returns)),
			"predicted_law": best_law,
			"estimated_mean": estimated_mean,
			"estimated_std": estimated_std,
			"empirical_mean": float(log_returns.mean()),
			"empirical_std": float(log_returns.std(ddof=0)),
		}
		row.update({f"proba_{name}": value for name, value in probas.items()})
		records.append(row)

	return pd.DataFrame(records)