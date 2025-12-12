import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import altair as alt

# --- Configurações da página ---
st.set_page_config(page_title="Dashboard de Ações", layout="wide")
st.title("📊 Previsão Simples de Ações (Sem TensorFlow)")

# --- Carregar Dados ---
df = pd.read_csv("exemplo_acoes.csv")
st.write("### Dados Carregados")
st.write(df.head())

# Converter a coluna Date para datetime
df["Date"] = pd.to_datetime(df["Date"])

# Criar um índice numérico para usar como variável X
df["Index"] = np.arange(len(df))

# Separar treino e teste
train_size = int(len(df) * 0.8)
train = df.iloc[:train_size]
test = df.iloc[train_size:]

# Modelo de regressão linear
model = LinearRegression()
model.fit(train[["Index"]], train["Close"])

# Fazer previsões
test["Prediction"] = model.predict(test[["Index"]])

# --- Visualização ---
st.write("### Gráfico de Previsão (Regressão Linear)")

chart_train = (
    alt.Chart(train)
    .mark_line()
    .encode(x="Date", y="Close")
    .properties(title="Preço Real")
)

chart_test_real = (
    alt.Chart(test)
    .mark_line(color="green")
    .encode(x="Date", y="Close")
)

chart_prediction = (
    alt.Chart(test)
    .mark_line(color="red")
    .encode(x="Date", y="Prediction")
)

st.altair_chart(
    chart_train + chart_test_real + chart_prediction,
    use_container_width=True
)

st.success("Dashboard carregado com sucesso — sem TensorFlow!")

