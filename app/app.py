
from __future__ import annotations

from pathlib import Path
import sys

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
MODEL_PATH = ROOT / "models" / "model_rf_calibrated.pkl"

if str(SRC) not in sys.path:
	sys.path.insert(0, str(SRC))

from distribution_learner import (  # noqa: E402
	analyze_multiple_tickers,
	analyze_return_series,
	classify_time_slices,
	compute_log_returns,
	download_market_data,
	rolling_window_analysis,
	simulate_brownian_paths,
	simulate_brownian_with_drift,
	simulate_geometric_brownian_paths,
)


PRIMARY = "#1d6996"
SECONDARY = "#2a9d8f"
ACCENT = "#e9c46a"
WARNING = "#bc6c25"
PROBA_COLORS = ["#1d6996", "#f4a261", "#2a9d8f", "#d1495b", "#7b6d8d", "#8f5a3c"]


st.set_page_config(
	page_title="Projet Distributions",
	page_icon="📈",
	layout="wide",
	initial_sidebar_state="expanded",
)


def inject_styles() -> None:
	st.markdown(
		"""
		<style>
		.stApp {
			background:
				radial-gradient(circle at top left, rgba(244, 196, 48, 0.18), transparent 28%),
				radial-gradient(circle at top right, rgba(38, 70, 83, 0.18), transparent 30%),
				linear-gradient(180deg, #f7f3ea 0%, #f2efe8 100%);
		}
		[data-testid="stAppViewContainer"] {
			color: #24343d;
		}
		[data-testid="stAppViewContainer"] .main .block-container,
		[data-testid="stAppViewContainer"] .main .block-container p,
		[data-testid="stAppViewContainer"] .main .block-container li,
		[data-testid="stAppViewContainer"] .main .block-container label,
		[data-testid="stAppViewContainer"] .main .block-container span,
		[data-testid="stAppViewContainer"] .main .block-container div,
		[data-testid="stAppViewContainer"] .main .block-container h1,
		[data-testid="stAppViewContainer"] .main .block-container h2,
		[data-testid="stAppViewContainer"] .main .block-container h3 {
			color: #24343d;
		}
		[data-testid="stSidebar"] {
			background: linear-gradient(180deg, #242735 0%, #1f2230 100%);
		}
		[data-testid="stSidebar"] * {
			color: #f5f1e8;
		}
		[data-testid="stSidebar"] .stSelectbox label,
		[data-testid="stSidebar"] .stSlider label,
		[data-testid="stSidebar"] .stTextInput label,
		[data-testid="stSidebar"] .stDateInput label,
		[data-testid="stSidebar"] .stCheckbox label,
		[data-testid="stSidebar"] .stRadio label {
			color: #f5f1e8;
		}
		[data-testid="stTabs"] [role="tab"] {
			color: #4a5b65;
		}
		[data-testid="stTabs"] [aria-selected="true"] {
			color: #1f2230;
			font-weight: 700;
		}
		[data-testid="stMetric"] {
			background: rgba(255, 255, 255, 0.58);
			border: 1px solid rgba(38, 70, 83, 0.08);
			padding: 0.65rem 0.8rem;
			border-radius: 14px;
		}
		[data-testid="stMetric"] label,
		[data-testid="stMetric"] div {
			color: #24343d;
		}
		[data-testid="stDataFrame"] {
			background: rgba(255, 255, 255, 0.7);
			border-radius: 14px;
		}
		.hero {
			padding: 1.4rem 1.6rem;
			border-radius: 20px;
			background: linear-gradient(135deg, rgba(38, 70, 83, 0.96), rgba(42, 157, 143, 0.9));
			color: #f7f3ea;
			box-shadow: 0 18px 40px rgba(38, 70, 83, 0.18);
			margin-bottom: 1rem;
		}
		.hero h1 {
			margin: 0;
			font-size: 2.2rem;
		}
		.hero p {
			margin-top: 0.7rem;
			font-size: 1rem;
			max-width: 56rem;
			color: #f7f3ea;
		}
		.hero h1,
		.hero h2,
		.hero h3,
		.hero p,
		.hero span,
		.hero strong {
			color: #f7f3ea !important;
		}
		.info-card {
			padding: 1rem 1.1rem;
			border-radius: 18px;
			background: rgba(255, 255, 255, 0.72);
			border: 1px solid rgba(38, 70, 83, 0.08);
			box-shadow: 0 10px 24px rgba(0, 0, 0, 0.05);
		}
		.info-card, .info-card h3, .info-card p, .info-card strong {
			color: #24343d !important;
		}
		.section-intro {
			padding: 0.9rem 0 0.2rem 0;
		}
		.section-intro h2 {
			color: #24343d !important;
			font-size: 2.55rem;
			margin-bottom: 0.4rem;
		}
		.section-intro p {
			max-width: 62rem;
			color: #30444f !important;
		}
		.kicker {
			text-transform: uppercase;
			letter-spacing: 0.08em;
			font-size: 0.74rem;
			font-weight: 700;
			color: #2a9d8f;
		}
		.note-box {
			padding: 0.9rem 1rem;
			border-left: 4px solid #e9c46a;
			background: rgba(255, 255, 255, 0.76);
			border-radius: 12px;
			margin: 0.6rem 0 1rem 0;
			color: #24343d !important;
		}
		.note-box, .note-box p, .note-box span, .note-box strong {
			color: #24343d !important;
		}
		.metric-card {
			padding: 0.9rem 1rem;
			background: rgba(255, 255, 255, 0.72);
			border-radius: 16px;
			border: 1px solid rgba(38, 70, 83, 0.08);
			color: #24343d !important;
		}
		.metric-card, .metric-card strong, .metric-card span, .metric-card p {
			color: #24343d !important;
		}
		</style>
		""",
		unsafe_allow_html=True,
	)


@st.cache_resource
def load_model():
	return joblib.load(MODEL_PATH)


@st.cache_data(show_spinner=False)
def fetch_market_data(ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
	return download_market_data(ticker, start_date=start_date, end_date=end_date)


@st.cache_data(show_spinner=False)
def compute_market_analysis(
	ticker: str,
	start_date: str,
	end_date: str,
	window_size: int,
	step_size: int,
) -> dict[str, object]:
	market_data = download_market_data(ticker, start_date=start_date, end_date=end_date)
	close_prices = market_data["close"]
	log_returns = compute_log_returns(close_prices)
	model = load_model()
	global_analysis = analyze_return_series(log_returns, model)
	dynamic_results = rolling_window_analysis(
		log_returns,
		model,
		window_size=window_size,
		step_size=step_size,
	)
	return {
		"market_data": market_data,
		"close_prices": close_prices,
		"log_returns": log_returns,
		"global_analysis": global_analysis,
		"dynamic_results": dynamic_results,
	}


@st.cache_data(show_spinner=False)
def compute_multi_asset_analysis(
	tickers: tuple[str, ...],
	start_date: str,
	end_date: str,
) -> pd.DataFrame:
	return analyze_multiple_tickers(list(tickers), start_date, end_date, load_model())


@st.cache_data(show_spinner=False)
def compute_simulation_analysis(
	process_name: str,
	n_paths: int,
	n_steps: int,
	horizon: float,
	seed: int,
	mu: float,
	sigma: float,
	s0: float,
	analysis_space: str,
) -> dict[str, object]:
	model = load_model()

	if process_name == "Brownien standard":
		time_grid, paths = simulate_brownian_paths(n_paths, n_steps, horizon, seed=seed)
		results = classify_time_slices(
			paths,
			time_grid,
			model,
			theoretical_mean_fn=lambda current_time: 0.0,
			theoretical_std_fn=lambda current_time: np.sqrt(current_time),
			initial_best_law="Indéterminée",
		)
		results = finalize_initial_row(results, 0.0)
		return {
			"time_grid": time_grid,
			"trajectory_paths": paths,
			"trajectory_title": "Trajectoires simulées du brownien standard",
			"trajectory_ylabel": "B_t",
			"results": results,
			"value_label": "B_t",
			"moment_fig": plot_moment_evolution(
				results,
				mean_label="Moyenne théorique",
				std_label="Écart-type théorique = √t",
				mean_ref_col="theoretical_mean",
				std_ref_col="theoretical_std",
			),
			"proba_fig": plot_probability_evolution(results, "Probabilités d'appartenance pour le brownien standard"),
		}

	if process_name == "Brownien avec dérive":
		time_grid, base_paths = simulate_brownian_paths(n_paths, n_steps, horizon, seed=seed)
		paths = simulate_brownian_with_drift(base_paths, time_grid, mu=mu, sigma=sigma)
		results = classify_time_slices(
			paths,
			time_grid,
			model,
			theoretical_mean_fn=lambda current_time: mu * current_time,
			theoretical_std_fn=lambda current_time: sigma * np.sqrt(current_time),
			initial_best_law="Indéterminée",
		)
		results = finalize_initial_row(results, 0.0)
		return {
			"time_grid": time_grid,
			"trajectory_paths": paths,
			"trajectory_title": "Trajectoires simulées de X_t = μt + σB_t",
			"trajectory_ylabel": "X_t",
			"results": results,
			"value_label": "X_t",
			"moment_fig": plot_moment_evolution(
				results,
				mean_label="Moyenne théorique = μt",
				std_label="Écart-type théorique = σ√t",
				mean_ref_col="theoretical_mean",
				std_ref_col="theoretical_std",
			),
			"proba_fig": plot_probability_evolution(results, "Probabilités d'appartenance pour X_t = μt + σB_t"),
		}

	time_grid, simulated_paths = simulate_geometric_brownian_paths(
		n_paths,
		n_steps,
		horizon,
		s0=s0,
		mu=mu,
		sigma=sigma,
		seed=seed,
	)
	if analysis_space == "log(S_t)":
		paths = np.log(simulated_paths)
		results = classify_time_slices(
			paths,
			time_grid,
			model,
			theoretical_mean_fn=lambda current_time: np.log(s0) + (mu - 0.5 * sigma**2) * current_time,
			theoretical_std_fn=lambda current_time: sigma * np.sqrt(current_time),
			initial_best_law="Indéterminée",
		)
		results = finalize_initial_row(results, float(np.log(s0)))
		value_label = "log(S_t)"
		moment_fig = plot_moment_evolution(
			results,
			mean_label="Moyenne théorique de log(S_t)",
			std_label="Écart-type théorique = σ√t",
			mean_ref_col="theoretical_mean",
			std_ref_col="theoretical_std",
		)
		proba_fig = plot_probability_evolution(results, "Probabilités d'appartenance pour log(S_t)")
	else:
		paths = simulated_paths
		results = classify_time_slices(
			paths,
			time_grid,
			model,
			theoretical_mean_fn=lambda current_time: s0 * np.exp(mu * current_time),
			theoretical_std_fn=lambda current_time: s0 * np.exp(mu * current_time) * np.sqrt(np.exp(sigma**2 * current_time) - 1),
			initial_best_law="Indéterminée",
		)
		results = finalize_initial_row(results, float(s0))
		value_label = "S_t"
		moment_fig = plot_moment_evolution(
			results,
			mean_label="Moyenne théorique de S_t",
			std_label="Écart-type théorique de S_t",
			mean_ref_col="theoretical_mean",
			std_ref_col="theoretical_std",
		)
		proba_fig = plot_probability_evolution(results, "Probabilités d'appartenance pour S_t")

	return {
		"time_grid": time_grid,
		"trajectory_paths": paths,
		"trajectory_title": "Trajectoires simulées du processus log-normal",
		"trajectory_ylabel": value_label,
		"results": results,
		"value_label": value_label,
		"moment_fig": moment_fig,
		"proba_fig": proba_fig,
	}


def finalize_initial_row(results: pd.DataFrame, mean_value: float) -> pd.DataFrame:
	results = results.copy()
	results.loc[0, "estimated_mean"] = mean_value
	results.loc[0, "estimated_std"] = 0.0
	return results


def render_page_intro(kicker: str, title: str, description: str) -> None:
	st.markdown(
		f"""
		<div class="section-intro">
			<div class="kicker">{kicker}</div>
			<h2>{title}</h2>
			<p>{description}</p>
		</div>
		""",
		unsafe_allow_html=True,
	)


def render_note(text: str) -> None:
	st.markdown(f'<div class="note-box">{text}</div>', unsafe_allow_html=True)


def style_axes(ax, *, title: str | None = None, xlabel: str | None = None, ylabel: str | None = None) -> None:
	if title:
		ax.set_title(title, fontsize=15, fontweight="semibold", pad=12)
	if xlabel:
		ax.set_xlabel(xlabel)
	if ylabel:
		ax.set_ylabel(ylabel)
	ax.grid(alpha=0.22, color="#6b7a86", linewidth=0.8)
	ax.set_facecolor("#fffdf8")
	for spine in ax.spines.values():
		spine.set_alpha(0.18)


def render_bullet_summary(title: str, points: list[str]) -> None:
	st.markdown(f"**{title}**")
	for point in points:
		st.write(f"- {point}")


def describe_simulation_load(n_paths: int, n_steps: int) -> str:
	workload = n_paths * n_steps
	if workload <= 80000:
		return "rapide"
	if workload <= 220000:
		return "intermédiaire"
	return "coûteuse"


def describe_market_load(series_length: int, window_size: int, step_size: int) -> tuple[int, str]:
	window_count = max(0, ((series_length - window_size) // step_size) + 1)
	if window_count <= 80:
		level = "rapide"
	elif window_count <= 220:
		level = "intermédiaire"
	else:
		level = "coûteuse"
	return window_count, level


def build_simulation_interpretation(process_name: str, results: pd.DataFrame, value_label: str) -> list[str]:
	counts = results["predicted_law"].value_counts(dropna=False)
	top_law = str(counts.index[0])
	final_mean = float(results["estimated_mean"].iloc[-1])
	final_std = float(results["estimated_std"].iloc[-1])
	points = [
		f"La loi la plus fréquente sur l'horizon étudié est {top_law}.",
		f"En fin d'horizon, le modèle estime pour {value_label} une moyenne d'environ {final_mean:.4f} et un écart-type d'environ {final_std:.4f}.",
	]
	if "theoretical_mean" in results.columns and "theoretical_std" in results.columns:
		mean_gap = abs(float(results["estimated_mean"].iloc[-1] - results["theoretical_mean"].iloc[-1]))
		std_gap = abs(float(results["estimated_std"].iloc[-1] - results["theoretical_std"].iloc[-1]))
		points.append(
			f"L'écart final entre estimation et théorie reste faible : environ {mean_gap:.4f} sur la moyenne et {std_gap:.4f} sur l'écart-type."
		)
	if process_name == "Brownien standard":
		points.append("Cette cohérence est attendue : à temps fixé, les marginales d'un brownien standard sont normales.")
	elif process_name == "Brownien avec dérive":
		points.append("La dérive décale surtout la moyenne, tandis que la volatilité continue à piloter la dispersion des coupes temporelles.")
	else:
		if value_label == "log(S_t)":
			points.append("Le passage au logarithme remet le processus dans un cadre gaussien plus conforme aux hypothèses du classifieur.")
		else:
			points.append("L'analyse directe sur S_t doit favoriser la log-normale, ce qui relie directement l'interface aux mathématiques financières du projet.")
	return points


def build_market_interpretation(
	ticker: str,
	global_analysis: dict[str, object],
	dynamic_results: pd.DataFrame,
) -> tuple[list[str], list[str]]:
	global_points = [
		f"Sur l'ensemble de la période, l'actif {ticker} est classé comme {global_analysis['predicted_law']}.",
		f"La moyenne globale estimée est {global_analysis['estimated_mean']:.6f} et l'écart-type global estimé est {global_analysis['estimated_std']:.6f}.",
	]
	if global_analysis["predicted_law"] in {"Student", "Pareto"}:
		global_points.append("Le modèle privilégie donc une lecture à queues épaisses plutôt qu'un cadre gaussien simple.")
	else:
		global_points.append("La loi globale reste relativement proche d'un cadre classique parmi les lois apprises par le modèle.")

	dominant_counts = dynamic_results["predicted_law"].value_counts(dropna=False)
	dynamic_points = [
		f"La loi la plus fréquente sur les fenêtres glissantes est {dominant_counts.index[0]}.",
		f"L'analyse dynamique couvre {len(dynamic_results)} fenêtres, ce qui permet de suivre les changements de régime sur la période.",
	]
	if {"empirical_mean", "estimated_mean", "empirical_std", "estimated_std"}.issubset(dynamic_results.columns):
		mean_gap = float((dynamic_results["estimated_mean"] - dynamic_results["empirical_mean"]).abs().mean())
		std_gap = float((dynamic_results["estimated_std"] - dynamic_results["empirical_std"]).abs().mean())
		dynamic_points.append(
			f"En moyenne, l'écart entre moments estimés et moments empiriques reste de {mean_gap:.6f} pour la moyenne et {std_gap:.6f} pour l'écart-type."
		)
	if dominant_counts.index[0] != global_analysis["predicted_law"]:
		dynamic_points.append("La loi dominante localement diffère de la loi globale, ce qui suggère une structure temporelle non stable.")
	else:
		dynamic_points.append("La lecture globale et la lecture locale racontent ici une histoire relativement cohérente sur la période étudiée.")
	return global_points, dynamic_points


def build_comparison_interpretation(comparison_df: pd.DataFrame) -> list[str]:
	ordered = comparison_df.sort_values("estimated_std", ascending=False)
	most_volatile = ordered.iloc[0]
	most_gaussian = comparison_df.sort_values("proba_Normale", ascending=False).iloc[0]
	points = [
		f"L'actif le plus volatil dans cette comparaison est {most_volatile['ticker']} avec un écart-type estimé d'environ {most_volatile['estimated_std']:.4f}.",
		f"L'actif le plus proche d'une lecture gaussienne parmi l'échantillon est {most_gaussian['ticker']} selon la probabilité associée à la loi Normale.",
	]
	student_dominance = (comparison_df["predicted_law"] == "Student").sum()
	if student_dominance == len(comparison_df):
		points.append("Tous les actifs comparés restent dominés par la loi Student, ce qui renforce l'idée de queues plus épaisses que la normale simple.")
	else:
		points.append("Les actifs ne racontent pas tous la même histoire, ce qui suggère des profils de distribution réellement distincts selon les marchés.")
	return points


def probability_summary(results: pd.DataFrame) -> pd.DataFrame:
	proba_columns = [column for column in results.columns if column.startswith("proba_")]
	summary = results[proba_columns].mean().sort_values(ascending=False).rename("probability")
	summary.index = [name.replace("proba_", "") for name in summary.index]
	return summary.reset_index().rename(columns={"index": "law"})


def plot_moment_evolution(
	results: pd.DataFrame,
	*,
	mean_label: str,
	std_label: str,
	time_col: str = "time",
	mean_ref_col: str | None = None,
	std_ref_col: str | None = None,
) -> plt.Figure:
	fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
	fig.patch.set_facecolor("#fffaf2")

	axes[0].plot(results[time_col], results["estimated_mean"], label="Moyenne estimée", linewidth=2.4, color=PRIMARY)
	if mean_ref_col is not None:
		axes[0].plot(results[time_col], results[mean_ref_col], "--", label=mean_label, linewidth=1.8, color=WARNING)
	style_axes(axes[0], ylabel="Moyenne")
	axes[0].legend()

	axes[1].plot(results[time_col], results["estimated_std"], label="Écart-type estimé", linewidth=2.4, color=SECONDARY)
	if std_ref_col is not None:
		axes[1].plot(results[time_col], results[std_ref_col], "--", label=std_label, linewidth=1.8, color=ACCENT)
	style_axes(axes[1], xlabel="Temps" if time_col == "time" else "Date", ylabel="Écart-type")
	axes[1].legend()

	plt.tight_layout()
	return fig


def plot_probability_evolution(results: pd.DataFrame, title: str, x_col: str = "time") -> plt.Figure:
	proba_columns = [column for column in results.columns if column.startswith("proba_")]
	fig, ax = plt.subplots(figsize=(10, 5))
	fig.patch.set_facecolor("#fffaf2")

	if x_col == "date" and len(results) > 120:
		average_probas = results[proba_columns].mean().sort_values(ascending=False)
		average_probas.index = [name.replace("proba_", "") for name in average_probas.index]
		average_probas.plot(kind="bar", ax=ax, color=[PRIMARY, SECONDARY, ACCENT, WARNING, "#7b6d8d", "#8f5a3c"])
		style_axes(ax, title=title, xlabel="Loi", ylabel="Probabilité moyenne")
	else:
		for idx, column in enumerate(proba_columns):
			ax.plot(
				results[x_col],
				results[column],
				label=column.replace("proba_", ""),
				linewidth=2,
				color=PROBA_COLORS[idx % len(PROBA_COLORS)],
			)
		style_axes(ax, title=title, xlabel="Temps" if x_col == "time" else "Date", ylabel="Probabilité")
		ax.legend(loc="best")

	ax.set_ylim(0, 1.05)
	fig.tight_layout()
	return fig


def plot_trajectories(time_grid: np.ndarray, paths: np.ndarray, title: str, ylabel: str) -> plt.Figure:
	fig, ax = plt.subplots(figsize=(10, 5))
	fig.patch.set_facecolor("#fffaf2")
	for idx in range(min(20, paths.shape[0])):
		ax.plot(time_grid, paths[idx], alpha=0.55, linewidth=1.2, color=PROBA_COLORS[idx % len(PROBA_COLORS)])
	ax.plot(time_grid, paths.mean(axis=0), color="#111111", linewidth=2.6, label="Moyenne empirique")
	style_axes(ax, title=title, xlabel="Temps", ylabel=ylabel)
	ax.legend(loc="best")
	fig.tight_layout()
	return fig


def render_home() -> None:
	render_page_intro(
		"Accueil",
		"Projet Distributions",
		"Cette interface prolonge les notebooks du projet pour explorer la reconnaissance de lois, les processus stochastiques et les données financières réelles à partir d'un Random Forest calibré.",
	)
	st.markdown(
		"""
		<div class="hero">
			<h1>Projet Distributions</h1>
			<p>
				Cette interface prolonge les notebooks du projet pour explorer la reconnaissance de lois,
				les processus stochastiques et les données financières réelles à partir d'un Random Forest calibré.
			</p>
		</div>
		""",
		unsafe_allow_html=True,
	)

	col1, col2 = st.columns([1.2, 1])
	with col1:
		st.markdown(
			"""
			<div class="info-card">
				<h3>Ce que fait l'application</h3>
				<p>
					L'application charge le modèle calibré appris dans le notebook 2,
					puis réutilise exactement les helpers mutualisés du dossier src pour :
					simuler des processus, classer des coupes temporelles et analyser des log-rendements réels.
				</p>
			</div>
			""",
			unsafe_allow_html=True,
		)
	with col2:
		st.markdown(
			"""
			<div class="info-card">
				<h3>Vues disponibles</h3>
				<p><strong>Accueil</strong> : cadrage du projet.</p>
				<p><strong>Processus simulés</strong> : brownien standard, brownien avec dérive, processus log-normal.</p>
				<p><strong>Données réelles</strong> : Yahoo Finance, log-rendements, analyse globale et glissante.</p>
			</div>
			""",
			unsafe_allow_html=True,
		)

	st.subheader("Référence méthodologique")
	st.write(
		"Le modèle renvoie une loi prédite, des probabilités d'appartenance, une moyenne estimée et un écart-type estimé."
	)
	st.write(
		"L'objectif n'est pas de reconstruire un modèle de marché complet, mais de comparer un cadre probabiliste simple à des comportements observés."
	)

	st.subheader("Parcours recommandé")
	step1, step2, step3 = st.columns(3)
	with step1:
		st.markdown(
			"""
			<div class="metric-card">
				<strong>1. Comprendre le modèle</strong><br>
				Le classifieur apprend à reconnaître des lois usuelles sur des nuages synthétiques.
			</div>
			""",
			unsafe_allow_html=True,
		)
	with step2:
		st.markdown(
			"""
			<div class="metric-card">
				<strong>2. Tester les processus</strong><br>
				Les vues simulées permettent de confronter le modèle à des lois marginales théoriques.
			</div>
			""",
			unsafe_allow_html=True,
		)
	with step3:
		st.markdown(
			"""
			<div class="metric-card">
				<strong>3. Passer aux marchés</strong><br>
				La vue réelle met en évidence l'écart entre cadre gaussien simple et données financières.
			</div>
			""",
			unsafe_allow_html=True,
		)


def render_simulations(model) -> None:
	render_page_intro(
		"Simulation",
		"Processus simulés",
		"Cette vue reprend les étapes 3 et 4 dans une interface compacte, avec des paramètres ajustables et des lectures probabilistes instantanées.",
	)

	defaults = st.session_state.setdefault(
		"simulation_config",
		{
			"process_name": "Brownien standard",
			"n_paths": 1000,
			"n_steps": 80,
			"horizon": 1.0,
			"seed": 42,
			"mu": 0.8,
			"sigma": 1.4,
			"s0": 100.0,
			"analysis_space": "log(S_t)",
		},
	)

	st.sidebar.markdown("### Paramètres de simulation")
	with st.sidebar.form("simulation_form"):
		process_name = st.selectbox(
			"Processus simulé",
			["Brownien standard", "Brownien avec dérive", "Processus log-normal"],
			index=["Brownien standard", "Brownien avec dérive", "Processus log-normal"].index(defaults["process_name"]),
		)
		n_paths = st.slider("Nombre de trajectoires", 300, 3000, int(defaults["n_paths"]), 100)
		n_steps = st.slider("Nombre de pas de temps", 30, 160, int(defaults["n_steps"]), 10)
		horizon = st.slider("Horizon T", 0.5, 3.0, float(defaults["horizon"]), 0.1)
		seed = st.number_input("Seed", min_value=0, value=int(defaults["seed"]), step=1)
		mu = st.slider("Dérive μ", -2.0, 2.0, float(defaults["mu"]), 0.1)
		sigma = st.slider("Volatilité σ", 0.05, 3.0, float(defaults["sigma"]), 0.05)
		s0 = st.slider("Valeur initiale S0", 0.5, 200.0, float(defaults["s0"]), 0.5)
		analysis_space = st.radio("Espace d'analyse", ["log(S_t)", "S_t"], index=["log(S_t)", "S_t"].index(defaults["analysis_space"]), horizontal=True)
		submitted = st.form_submit_button("Lancer la simulation", use_container_width=True)

	if submitted:
		st.session_state["simulation_config"] = {
			"process_name": process_name,
			"n_paths": n_paths,
			"n_steps": n_steps,
			"horizon": horizon,
			"seed": int(seed),
			"mu": mu,
			"sigma": sigma,
			"s0": s0,
			"analysis_space": analysis_space,
		}

	config = st.session_state["simulation_config"]
	config_process_name = str(config["process_name"])
	render_note("Les paramètres ne sont appliqués qu'après clic sur Lancer la simulation. Cela évite les recalculs lourds à chaque mouvement de slider.")

	process_descriptions = {
		"Brownien standard": "À temps fixé, la marginale théorique est normale de moyenne 0 et d'écart-type √t.",
		"Brownien avec dérive": "La dérive décale la moyenne en μt tandis que la volatilité contrôle l'écart-type σ√t.",
		"Processus log-normal": "Le processus lui-même est log-normal, mais son logarithme retrouve une structure gaussienne à temps fixé.",
	}
	render_note(process_descriptions[config_process_name])
	render_note(
		f"Charge estimée : {describe_simulation_load(int(config['n_paths']), int(config['n_steps']))}. "
		f"Configuration actuelle : {int(config['n_paths'])} trajectoires × {int(config['n_steps'])} pas de temps."
	)

	with st.spinner("Simulation en cours..."):
		analysis = compute_simulation_analysis(
			config["process_name"],
			int(config["n_paths"]),
			int(config["n_steps"]),
			float(config["horizon"]),
			int(config["seed"]),
			float(config["mu"]),
			float(config["sigma"]),
			float(config["s0"]),
			str(config["analysis_space"]),
		)

	process_name = str(config["process_name"])
	time_grid = analysis["time_grid"]
	trajectory_paths = analysis["trajectory_paths"]
	trajectory_title = str(analysis["trajectory_title"])
	trajectory_ylabel = str(analysis["trajectory_ylabel"])
	results = analysis["results"]
	value_label = str(analysis["value_label"])
	moment_fig = analysis["moment_fig"]
	proba_fig = analysis["proba_fig"]

	counts = results["predicted_law"].value_counts(dropna=False).rename_axis("law").reset_index(name="count")
	proba_summary = probability_summary(results)
	top_probability_law = proba_summary.iloc[0]["law"]

	metric1, metric2, metric3, metric4 = st.columns(4)
	metric1.metric("Processus", process_name)
	metric2.metric("Loi la plus fréquente", counts.iloc[0]["law"])
	metric3.metric("Loi la plus probable en moyenne", top_probability_law)
	metric4.metric("Dates évaluées", len(results))

	interpretation_points = build_simulation_interpretation(process_name, results, value_label)
	tab1, tab2, tab3, tab4, tab5 = st.tabs(["Trajectoires", "Moments", "Probabilités", "Interprétation", "Données"])
	with tab1:
		st.pyplot(plot_trajectories(time_grid, trajectory_paths, trajectory_title, trajectory_ylabel))
		st.caption("Les trajectoires affichées correspondent à l'espace dans lequel l'analyse est effectuée.")
	with tab2:
		st.pyplot(moment_fig)
		st.caption("Le graphe compare les moments estimés par le modèle aux quantités théoriques associées au processus choisi.")
	with tab3:
		left, right = st.columns([1.4, 0.8])
		with left:
			st.pyplot(proba_fig)
		with right:
			st.subheader("Résumé probabiliste")
			st.dataframe(proba_summary, hide_index=True, use_container_width=True)
			st.dataframe(counts, hide_index=True, use_container_width=True)
		st.caption("La loi la plus fréquente et la loi la plus probable en moyenne peuvent diverger selon le processus et l'horizon considérés.")
	with tab4:
		render_bullet_summary("Lecture du résultat", interpretation_points)
	with tab5:
		st.subheader("Aperçu des résultats dynamiques")
		st.dataframe(results.head(12), use_container_width=True)


def render_market_data(model) -> None:
	render_page_intro(
		"Marché",
		"Données réelles",
		"Cette vue reprend l'analyse des log-rendements du notebook 5, avec un affichage plus guidé et une comparaison multi-actifs déclenchée à la demande.",
	)

	defaults = st.session_state.setdefault(
		"market_config",
		{
			"ticker": "BTC-USD",
			"start_date": "2018-01-01",
			"end_date": "2025-01-01",
			"window_size": 60,
			"step_size": 5,
			"run_comparison": False,
			"multi_tickers_raw": "AAPL, MSFT, SPY, BTC-USD",
		},
	)

	st.sidebar.markdown("### Paramètres marché")
	with st.sidebar.form("market_form"):
		ticker = st.text_input("Ticker principal", value=defaults["ticker"]).strip() or "BTC-USD"
		start_date = st.date_input("Date de début", value=pd.Timestamp(defaults["start_date"])).strftime("%Y-%m-%d")
		end_date = st.date_input("Date de fin", value=pd.Timestamp(defaults["end_date"])).strftime("%Y-%m-%d")
		window_size = st.slider("Taille de fenêtre", 20, 180, int(defaults["window_size"]), 5)
		step_size = st.slider("Pas de glissement", 1, 20, int(defaults["step_size"]), 1)
		run_comparison = st.checkbox("Activer la comparaison multi-actifs", value=bool(defaults["run_comparison"]))
		multi_tickers_raw = st.text_input("Tickers de comparaison", value=defaults["multi_tickers_raw"])
		market_submitted = st.form_submit_button("Analyser l'actif", use_container_width=True)

	if market_submitted:
		st.session_state["market_config"] = {
			"ticker": ticker,
			"start_date": start_date,
			"end_date": end_date,
			"window_size": window_size,
			"step_size": step_size,
			"run_comparison": run_comparison,
			"multi_tickers_raw": multi_tickers_raw,
		}

	config = st.session_state["market_config"]
	ticker = str(config["ticker"])
	start_date = str(config["start_date"])
	end_date = str(config["end_date"])
	window_size = int(config["window_size"])
	step_size = int(config["step_size"])
	run_comparison = bool(config["run_comparison"])
	multi_tickers_raw = str(config["multi_tickers_raw"])
	multi_tickers = [ticker_name.strip() for ticker_name in multi_tickers_raw.split(",") if ticker_name.strip()]
	render_note("Les téléchargements et calculs ne sont relancés qu'après clic sur Analyser l'actif. Cela rend l'interface beaucoup plus stable à l'usage.")

	try:
		with st.spinner("Analyse du marché en cours..."):
			analysis_bundle = compute_market_analysis(ticker, start_date, end_date, window_size, step_size)
	except Exception as exc:
		st.error(f"Impossible de charger les données pour {ticker} : {exc}")
		st.stop()

	market_data = analysis_bundle["market_data"]
	log_returns = analysis_bundle["log_returns"]
	global_analysis = analysis_bundle["global_analysis"]
	dynamic_results = analysis_bundle["dynamic_results"]
	window_count, market_load = describe_market_load(len(log_returns), window_size, step_size)
	global_points, dynamic_points = build_market_interpretation(ticker, global_analysis, dynamic_results)
	comparison_df = None
	if run_comparison:
		try:
			with st.spinner("Comparaison multi-actifs en cours..."):
				comparison_df = compute_multi_asset_analysis(tuple(multi_tickers), start_date, end_date)
		except Exception as exc:
			st.warning(f"La comparaison multi-actifs a échoué : {exc}")

	st.subheader("Résumé global")
	col1, col2, col3, col4 = st.columns(4)
	col1.metric("Actif", ticker)
	col2.metric("Loi prédite", global_analysis["predicted_law"])
	col3.metric("Moyenne estimée", f"{global_analysis['estimated_mean']:.6f}")
	col4.metric("Écart-type estimé", f"{global_analysis['estimated_std']:.6f}")
	render_note(
		"La lecture globale synthétise l'ensemble de la période. L'analyse dynamique ci-dessous permet ensuite de voir comment la loi locale évolue selon les fenêtres glissantes."
	)
	render_note(
		f"Charge estimée de l'analyse dynamique : {market_load}. "
		f"La configuration actuelle produit environ {window_count} fenêtres glissantes à évaluer."
	)

	overview_tab, dynamic_tab, interpretation_tab, comparison_tab = st.tabs(["Actif principal", "Analyse dynamique", "Interprétation", "Comparaison multi-actifs"])

	with overview_tab:
		fig, axes = plt.subplots(2, 1, figsize=(10, 7))
		fig.patch.set_facecolor("#fffaf2")
		axes[0].plot(log_returns.index, log_returns.values, color="#1d6996")
		style_axes(axes[0], title=f"Log-rendements journaliers de {ticker}", ylabel="Log-rendement")
		axes[1].hist(log_returns.values, bins=50, density=True, alpha=0.8, color="#e9c46a", edgecolor="#264653")
		style_axes(axes[1], title="Histogramme empirique des log-rendements", xlabel="Log-rendement", ylabel="Densité")
		fig.tight_layout()
		st.pyplot(fig)

		col_table, col_stats = st.columns([1.2, 0.8])
		with col_table:
			st.subheader("Probabilités globales")
			st.dataframe(global_analysis["probability_table"], hide_index=True, use_container_width=True)
		with col_stats:
			st.subheader("Statistiques descriptives")
			stats_df = log_returns.describe().rename("value").reset_index().rename(columns={"index": "stat"})
			st.dataframe(stats_df, hide_index=True, use_container_width=True)

	with dynamic_tab:
		dominant_counts = dynamic_results["predicted_law"].value_counts(dropna=False).rename_axis("law").reset_index(name="count")
		proba_summary = probability_summary(dynamic_results)
		metric1, metric2, metric3 = st.columns(3)
		metric1.metric("Fenêtres évaluées", len(dynamic_results))
		metric2.metric("Loi la plus fréquente", dominant_counts.iloc[0]["law"])
		metric3.metric("Pas de glissement", step_size)
		st.pyplot(
			plot_moment_evolution(
				dynamic_results,
				mean_label="Moyenne empirique",
				std_label="Écart-type empirique",
				time_col="date",
				mean_ref_col="empirical_mean",
				std_ref_col="empirical_std",
			)
		)
		st.pyplot(
			plot_probability_evolution(
				dynamic_results,
				f"Probabilités d'appartenance pour les log-rendements de {ticker}",
				x_col="date",
			)
		)
		render_note(
			"La loi qui gagne le plus souvent sur les fenêtres glissantes n'est pas forcément celle qui possède la plus grande probabilité moyenne sur toute la période."
		)
		left, right = st.columns([1.3, 0.7])
		with left:
			st.dataframe(dynamic_results.tail(12), use_container_width=True)
		with right:
			st.dataframe(dominant_counts, hide_index=True, use_container_width=True)
			st.dataframe(proba_summary, hide_index=True, use_container_width=True)

	with interpretation_tab:
		render_bullet_summary("Lecture globale", global_points)
		render_bullet_summary("Lecture dynamique", dynamic_points)
		if comparison_df is not None:
			render_bullet_summary("Lecture comparative", build_comparison_interpretation(comparison_df))

	with comparison_tab:
		if comparison_df is None:
			st.info("Active la comparaison multi-actifs dans la barre latérale pour lancer cette partie, plus coûteuse en téléchargement et calcul.")
		else:
			comparison_columns = [
				"ticker",
				"predicted_law",
				"proba_Normale",
				"proba_Student",
				"proba_Pareto",
				"estimated_std",
				"empirical_std",
			]
			st.dataframe(
				comparison_df[comparison_columns].sort_values("proba_Normale", ascending=False),
				hide_index=True,
				use_container_width=True,
			)

			bar_fig, bar_ax = plt.subplots(figsize=(10, 5))
			bar_fig.patch.set_facecolor("#fffaf2")
			plot_data = comparison_df.set_index("ticker")[["proba_Normale", "proba_Student", "proba_Pareto"]]
			plot_data.plot(kind="bar", ax=bar_ax, color=[PRIMARY, "#f4a261", SECONDARY])
			style_axes(bar_ax, title="Comparaison des probabilités de lois par actif", xlabel="Ticker", ylabel="Probabilité")
			bar_ax.set_ylim(0, 1.05)
			bar_fig.tight_layout()
			st.pyplot(bar_fig)
			render_note("Cette comparaison ne cherche pas une vérité définitive, mais met en regard plusieurs profils de distribution avec le même pipeline d'analyse.")


def main() -> None:
	inject_styles()
	model = load_model()

	st.sidebar.title("Navigation")
	page = st.sidebar.radio(
		"Vue",
		["Accueil", "Processus simulés", "Données réelles"],
	)
	st.sidebar.caption("Modèle utilisé : Random Forest calibré sauvegardé dans models/model_rf_calibrated.pkl")

	if page == "Accueil":
		render_home()
	elif page == "Processus simulés":
		render_simulations(model)
	else:
		render_market_data(model)


if __name__ == "__main__":
	main()
