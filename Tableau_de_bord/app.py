# -*- coding: utf-8 -*-
import streamlit as st
import pandas as pd
import shap
import lightgbm as lgb
import matplotlib.pyplot as plt
import joblib
from streamlit_shap import st_shap


# Charger les données
@st.cache_data
def load_data():
    df = pd.read_csv("df.csv")
    return df

# Charger le modèle
@st.cache_resource
def load_model():
    model, features = joblib.load("mon_modele_lgbm.pkl")
    return model, features

# Interface
st.title(" Détection de Fraude dans les Transactions Numériques")
st.write("Projet basé sur le dataset IEEE-CIS Fraud Detection")

# Données et modèle
df = load_data()
model, model_features = load_model()

# Préparation
X = df[model_features].copy()
for col in X.select_dtypes(include='object').columns:
    X[col] = X[col].astype('category')

# --- RECHERCHE PAR ID ---
st.subheader("Recherchez une transaction par son ID")
search_id = st.text_input("Entrez l'ID de la transaction (ex: 1234567)")

# --- OPTION DE SÉLECTION SI PAS D'ID ---
df["info_transaction"] = df.index.astype(str) + " | Montant: " + df["TransactionAmt"].astype(str)

# Priorité à l'ID saisi
if search_id and search_id.isdigit() and int(search_id) in df['TransactionID'].values:
    index = df[df['TransactionID'] == int(search_id)].index[0]
    st.success(f"Transaction {search_id} trouvée à l'index {index}")
else:
    if search_id:
        st.warning("Transaction ID non trouvé. Utilisez le menu déroulant ci-dessous.")
    selection = st.selectbox("Ou choisissez une transaction :", df["info_transaction"])
    index = int(selection.split(" |")[0])

# Extraire l'observation sélectionnée
x_instance = X.iloc[index:index+1]

# Prédiction
proba = model.predict_proba(x_instance)[0][1]
st.subheader(f"Probabilité de fraude : {proba:.2%}")

# SHAP local
explainer = shap.TreeExplainer(model)
shap_values_instance = explainer.shap_values(x_instance)

st.subheader(" Explication de la prédiction (SHAP local)")
shap.initjs()
expected_value = explainer.expected_value[1] if isinstance(explainer.expected_value, list) else explainer.expected_value
shap_value = shap_values_instance[1] if isinstance(shap_values_instance, list) else shap_values_instance

st_shap(shap.force_plot(
    expected_value,
    shap_value[0],
    x_instance.iloc[0]
))


# SHAP global
st.subheader(" Importance globale des variables")
sample = X.sample(n=500, random_state=42)
shap_values_sample = explainer.shap_values(sample)

fig_global, ax = plt.subplots()
shap.summary_plot(
    shap_values_sample if not isinstance(shap_values_sample, list) else shap_values_sample[1],
    sample,
    plot_type="bar",
    show=False
)
st.pyplot(fig_global)
