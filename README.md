# 🎓 ¿Aprueba o Reprueba? - Regresión Logística

> ¿Puede un modelo predecir si un estudiante va a aprobar con solo 2 variables?

<!-- **Demo:** [Probar aquí](https://tu-demo.streamlit.app) -->

## 📋 Problema
Una institución educativa quiere detectar a tiempo a los estudiantes en riesgo de reprobar.

## 📊 Datos
- 1,000 estudiantes (sintéticos)
- Features: `horas_estudio`, `nota_anterior`
- Target: `aprueba` (1 = Sí, 0 = No)

## 🧠 Modelo
Regresión Logística. No es una línea, es una curva S (sigmoide) que da probabilidad.

```python
P(aprobar) = 1 / (1 + e^-(w1*horas + w2*nota + b))

## 📈 Resultados
Accuracy: 82%
Precision: 80%
Recall: 78%
F1-Score: 79%