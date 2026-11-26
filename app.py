import streamlit as st
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

st.title("🎓 ¿Aprueba o Reprueba? - Regresión Logística")
st.markdown("Mueve los sliders y mira la probabilidad de aprobar")

horas = st.slider("Horas de estudio por semana", 0, 12, 5)
nota = st.slider("Nota del examen anterior", 0, 100, 65)

# Modelo entrenado con la misma lógica de main.py
np.random.seed(42)
n = 1000
h = np.random.normal(5, 2, n).clip(0, 12)
na = np.random.normal(65, 15, n).clip(0, 100)
prob = 1 / (1 + np.exp(-(0.8*h + 0.08*na - 6)))
y = (np.random.rand(n) < prob).astype(int)

X = np.column_stack([h, na])
scaler = StandardScaler()
X_s = scaler.fit_transform(X)
modelo = LogisticRegression().fit(X_s, y)

# Predecir
entrada = scaler.transform([[horas, nota]])
proba = modelo.predict_proba(entrada)[0][1]
pred = modelo.predict(entrada)[0]

st.divider()
col1, col2 = st.columns(2)
with col1:
    st.metric("Probabilidad de Aprobar", f"{proba:.1%}")
with col2:
    st.metric("Predicción", "✅ Aprueba" if pred==1 else "❌ Reprueba")

st.progress(float(proba))

if proba > 0.8:
    st.success("¡Va muy bien! Sigue así.")
elif proba > 0.5:
    st.warning("Va en el límite. Estudia 1-2 horas más y sube bastante.")
else:
    st.error("En riesgo. Necesita más horas de estudio o apoyo.")