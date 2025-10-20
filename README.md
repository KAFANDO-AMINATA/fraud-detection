# Détection de fraude dans les transactions numériques

## Description
Ce projet a pour objectif de **détecter les transactions frauduleuses** dans un dataset financier à l’aide de **Python et machine learning supervisé**.  
Un **dashboard interactif Streamlit** permet de visualiser les anomalies détectées et d’explorer les résultats du modèle LightGBM avec **SHAP** pour l’interprétabilité des prédictions.

---

## Technologies utilisées
- Langage : Python
- Machine Learning : LightGBM, Scikit-learn
- Analyse & Visualisation : Pandas, Matplotlib, Seaborn, SHAP
- Dashboard : Streamlit, streamlit-shap
- Gestion de versions : Git / GitHub

---

## Objectifs
1. Prétraitement et nettoyage des données
2. Feature engineering pour enrichir les variables
3. Développement d’un modèle supervisé pour détecter la fraude
4. Visualisation et interprétation des résultats avec SHAP et Streamlit
5. Création d’un dashboard interactif pour explorer les transactions et les scores de fraude

---

## Fonctionnalités du dashboard
- Affichage interactif des transactions et de leurs scores de fraude
- Visualisation des variables les plus importantes contribuant à la fraude
- Interprétation des prédictions grâce aux graphiques SHAP
- Exploration intuitive des données via filtres et graphiques

---

## Structure du projet
```
fraud-detection/
│
├─ data et notebook/     # Fichiers de données CSV et Jupyter notebooks avec analyses et modèles
├─ rapports/             # Rapports PDF ou documents explicatifs
├─ tableau_de_bord/      # Fichiers Streamlit (app.py, utils.py)
├─ images/               # Captures et GIF pour le README
├─ results/              # Graphiques, visualisations et exports
├─ requirements.txt      # Dépendances Python
├─ README.md             # Ce fichier
```

---

## Installation
1. Cloner le projet :
```bash
git clone https://github.com/kafandoaminata/fraud-detection.git
cd fraud-detection/tableau_de_bord
```
2. Installer les dépendances :
```bash
pip install -r ../requirements.txt
```

---

## Lancer le dashboard
```bash
streamlit run app.py
```
- Le navigateur s’ouvre automatiquement sur le dashboard.
- URL locale par défaut : `http://localhost:8501`

---

## Exemple de visualisation

### Dashboard principal
![Dashboard aperçu](images/dashboard.png)

### Interaction avec les filtres et visualisation des scores de fraude
![Dashboard interactif](images/dashboard.gif)

---

## Résultats attendus
- Identification des transactions à risque
- Visualisation interactive des scores de fraude et anomalies
- Compréhension des facteurs contribuant à la fraude grâce à SHAP
- Interface intuitive pour explorer les données et les prédictions

---

## requirements.txt
```text
# Core libraries
numpy
pandas
scikit-learn
matplotlib
seaborn

# Machine learning
lightgbm
shap

# Dashboard
streamlit
streamlit-shap

```



