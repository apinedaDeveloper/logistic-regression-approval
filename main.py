# main.py - Regresión Logística: ¿Aprueba o Reprueba?

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 1. CARGAR DATOS
# Datos sintéticos: 1000 estudiantes
np.random.seed(42)
n = 1000
horas = np.random.normal(5, 2, n).clip(0, 12)
nota_anterior = np.random.normal(65, 15, n).clip(0, 100)

# Regla real: si horas*10 + nota_anterior > 110, aprueba
prob_aprueba = 1 / (1 + np.exp(-(0.8*horas + 0.08*nota_anterior - 6)))
aprueba = (np.random.rand(n) < prob_aprueba).astype(int)

df = pd.DataFrame({
    'horas_estudio': horas,
    'nota_anterior': nota_anterior,
    'aprueba': aprueba
})
df.to_csv('data/estudiantes.csv', index=False)
print(f"Datos creados: {len(df)} estudiantes")
print(df.head())

# 2. PREPARAR
X = df[['horas_estudio', 'nota_anterior']]
y = df['aprueba']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Escalar: Regresión Logística necesita datos escalados
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. ENTRENAR
modelo = LogisticRegression()
modelo.fit(X_train_scaled, y_train)

print(f"\nCoeficientes: {modelo.coef_}")
print(f"Intercepto: {modelo.intercept_}")
print(f"¿Qué significa? Por cada hora extra de estudio, el log-odds de aprobar sube {modelo.coef_[0][0]:.2f}")

# 4. EVALUAR
y_pred = modelo.predict(X_test_scaled)
y_proba = modelo.predict_proba(X_test_scaled)[:, 1]

print(f"\nAccuracy: {accuracy_score(y_test, y_pred):.2%}")
print("\nMatriz de Confusión:")
print(confusion_matrix(y_test, y_pred))
print("\nReporte:")
print(classification_report(y_test, y_pred, target_names=['Reprueba', 'Aprueba']))

# 5. PREDECIR UN CASO NUEVO
# Estudiante: 2 horas, nota anterior 50
nuevo_df = pd.DataFrame([[2, 50]], columns=['horas_estudio', 'nota_anterior'])
#nuevo = scaler.transform([[2, 50]])
nuevo = scaler.transform(nuevo_df)
pred = modelo.predict(nuevo)[0]
proba = modelo.predict_proba(nuevo)[0][1]
print(f"\nEstudiante (2h, nota 50): {'Aprueba' if pred==1 else 'Reprueba'} con {proba:.1%} de probabilidad")

# Estudiante: 8 horas, nota anterior 85
nuevo2_df = pd.DataFrame([[8, 85]], columns=['horas_estudio', 'nota_anterior'])
#nuevo2 = scaler.transform([[8, 85]])
nuevo2 = scaler.transform(nuevo2_df)
pred2 = modelo.predict(nuevo2)[0]
proba2 = modelo.predict_proba(nuevo2)[0][1]
print(f"Estudiante (8h, nota 85): {'Aprueba' if pred2==1 else 'Reprueba'} con {proba2:.1%} de probabilidad")