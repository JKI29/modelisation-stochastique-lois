# Projet Modélisation stochastique automatisée et identification de lois

Ce projet étudie la reconnaissance de lois de probabilité à partir de nuages de points, puis l'extension de cette logique à des processus stochastiques et à des données financières réelles.

Le fil directeur est le suivant :
- générer des lois usuelles ;
- extraire des caractéristiques statistiques ;
- entraîner un modèle de classification de lois ;
- réutiliser ce modèle sur des processus dynamiques ;
- confronter enfin ce cadre théorique à des données réelles issues de Yahoo Finance.

## Vue d'ensemble

Le projet est organisé en cinq étapes principales.

1. [notebooks/01_generation_lois.ipynb](notebooks/01_generation_lois.ipynb)
Génération d'un jeu de données synthétique contenant plusieurs lois usuelles : uniforme, normale, log-normale, gamma, Student et Pareto.

2. [notebooks/02_classification_lois.ipynb](notebooks/02_classification_lois.ipynb)
Extraction de features statistiques, apprentissage de plusieurs modèles de classification, puis choix d'un Random Forest calibré capable de fournir des probabilités d'appartenance à chaque loi.

3. [notebooks/03_processus_brownien.ipynb](notebooks/03_processus_brownien.ipynb)
Étude dynamique de coupes transversales de mouvements browniens standards et browniens avec dérive. Le modèle calibré est réutilisé pour identifier les lois marginales à temps fixe et suivre l'évolution de la moyenne, de l'écart-type et des probabilités prédites.

4. [notebooks/04_processus_lognormaux.ipynb](notebooks/04_processus_lognormaux.ipynb)
Étude d'un processus log-normal via le mouvement brownien géométrique. Le logarithme du processus est analysé afin de retrouver une structure gaussienne et de relier le projet aux mathématiques financières.

5. [notebooks/05_donnees_reelles_yfinance.ipynb](notebooks/05_donnees_reelles_yfinance.ipynb)
Application du pipeline à des données réelles de marché téléchargées depuis Yahoo Finance. Le notebook calcule les log-rendements, visualise leur structure, applique le modèle appris et suit dynamiquement les lois prédites sur fenêtres glissantes.

## État du projet

Le cœur scientifique du projet est en place :
- génération des données synthétiques ;
- classification statique de lois ;
- extension à des processus dynamiques ;
- lien avec les mathématiques financières ;
- première confrontation à des données réelles.

Le projet est donc à un stade avancé, avec une logique complète allant de la théorie à l'analyse appliquée.

## Installation

1. Créer un environnement Python

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

2. Installer les dépendances du projet

```powershell
pip install -r requirements.txt
```

3. Installer Jupyter si nécessaire

```powershell
pip install jupyter
```

Remarque : le notebook sur données réelles installe `yfinance` automatiquement si le package n'est pas déjà disponible dans l'environnement.

Remarque : le fichier [data/lois_usuelles.csv](data/lois_usuelles.csv) peut être volumineux. Il n'a pas vocation à être versionné sur GitHub et peut être régénéré à partir du notebook [notebooks/01_generation_lois.ipynb](notebooks/01_generation_lois.ipynb).

Remarque : pour la version GitHub du projet, seul le modèle [models/model_rf_calibrated.pkl](models/model_rf_calibrated.pkl) a vocation à être conservé. Les autres modèles intermédiaires peuvent être régénérés localement à partir de [notebooks/02_classification_lois.ipynb](notebooks/02_classification_lois.ipynb).

## Utilisation

Ouvrir les notebooks dans VS Code et exécuter les cellules dans l'ordre.

Guide rapide :
1. Ouvrir un notebook.
2. Sélectionner le kernel Python de l'environnement installé.
3. Exécuter les cellules avec "Run All" ou cellule par cellule.

Ordre conseillé de lecture et d'exécution :
1. [notebooks/01_generation_lois.ipynb](notebooks/01_generation_lois.ipynb)
2. [notebooks/02_classification_lois.ipynb](notebooks/02_classification_lois.ipynb)
3. [notebooks/03_processus_brownien.ipynb](notebooks/03_processus_brownien.ipynb)
4. [notebooks/04_processus_lognormaux.ipynb](notebooks/04_processus_lognormaux.ipynb)
5. [notebooks/05_donnees_reelles_yfinance.ipynb](notebooks/05_donnees_reelles_yfinance.ipynb)

Si [data/lois_usuelles.csv](data/lois_usuelles.csv) est absent, il faut commencer par exécuter [notebooks/01_generation_lois.ipynb](notebooks/01_generation_lois.ipynb) pour le recréer avant d'utiliser [notebooks/02_classification_lois.ipynb](notebooks/02_classification_lois.ipynb).

## Interface Streamlit

Le projet contient aussi une interface interactive Streamlit dans [app/app.py](app/app.py).

Pour la lancer depuis la racine du projet :

```powershell
python -m streamlit run app/app.py
```

Un script PowerShell est également fourni pour simplifier le lancement : [run_streamlit.ps1](run_streamlit.ps1)

```powershell
.\run_streamlit.ps1
```

Par défaut, ce script lance l'application sur le port 8501. Il est possible de choisir un autre port :

```powershell
.\run_streamlit.ps1 -Port 8507
```

Une fois la commande lancée, ouvrir l'URL locale affichée dans le terminal, par exemple `http://localhost:8501`.

## Résultats principaux

- Le Random Forest calibré fournit une classification probabiliste exploitable des lois usuelles.
- Sur les processus browniens, les lois marginales à temps fixe sont bien reconnues comme normales.
- Sur les processus log-normaux, le passage au logarithme permet de retrouver une structure gaussienne conforme à la théorie.
- Sur données réelles, les log-rendements apparaissent souvent plus proches de lois à queues épaisses comme Student ou Pareto que d'une normale simple.

Cette dernière observation est importante : elle montre que le cadre théorique brownien / log-normal reste utile comme référence, mais qu'il ne décrit pas parfaitement la structure effective des marchés.

## Structure du projet

- [app](app) : interface Streamlit pour explorer les simulations et les données réelles.
- [src/distribution_learner](src/distribution_learner) : fonctions réutilisables pour la génération, l'extraction de features et la prédiction.
- [notebooks](notebooks) : notebooks d'exploration, d'analyse et de restitution.
- [data](data) : données brutes et jeux synthétiques.
- [models](models) : modèles entraînés, avec conservation prioritaire du Random Forest calibré utilisé par l'application et les notebooks finaux.
- [tests](tests) : tests minimaux sur les fonctions mutualisées.
- [run_streamlit.ps1](run_streamlit.ps1) : script de lancement rapide de l'application.

## Limites et prolongements

Le projet repose sur un ensemble limité de lois apprises et sur une approche par fenêtres glissantes. Il constitue donc une base d'analyse probabiliste interprétable plutôt qu'un modèle complet de marché.

Des prolongements naturels sont possibles :
- comparer plus d'actifs ou plus de classes d'actifs ;
- étudier des sous-périodes de marché distinctes ;
- enrichir le cadre avec des modèles à volatilité variable ou à changement de régime ;
- enrichir encore l'interface Streamlit et transformer progressivement les notebooks en outil d'analyse plus automatisé.

