# ==========================================================
# UIII Act 9 - Aprendizaje Semisupervisado
# Deteccion de fuga de datos internos
# Nombre: Ian Gutierrez
# NC: 0091
# Ejercicio 25
# ==========================================================


# UIII Act 9 - Aprendizaje Semisupervisado
# Deteccion de Fraude Bancario
# Ian Gutierrez - NC 0091

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score


# ==========================================
# PASO 1. PREPARACION DE DATOS
# ==========================================

os.makedirs("datos-0091", exist_ok=True)

np.random.seed(42)

# Generamos 80 transacciones normales
monto_normal = np.random.normal(
    loc=150, scale=60, size=80
).clip(10, 400)

hora_normal = np.random.normal(
    loc=14, scale=3, size=80
).clip(8, 21)

# Generamos 20 transacciones fraudulentas
monto_fraude = np.random.normal(
    loc=1800, scale=400, size=20
).clip(900, 3000)

hora_fraude = np.random.normal(
    loc=3, scale=1.5, size=20
).clip(0, 6)


# Unimos los datos
montos = np.concatenate([monto_normal, monto_fraude])
horas = np.concatenate([hora_normal, hora_fraude])

# Etiquetas reales: 0 = Normal, 1 = Fraude
etiquetas_reales = np.array([0] * 80 + [1] * 20)


# ==========================================
# PASO 2. ETIQUETAS CONOCIDAS Y DESCONOCIDAS
# ==========================================

# Todas comienzan sin etiqueta (-1)
etiquetas_semisupervisadas = np.full(100, -1)

# Solo conocemos 5 normales y 5 fraudulentas
indices_conocidos = [
    0, 1, 2, 3, 4,
    80, 81, 82, 83, 84
]

etiquetas_semisupervisadas[indices_conocidos] = (
    etiquetas_reales[indices_conocidos]
)


# Creamos la tabla de transacciones
df = pd.DataFrame({
    "Transaccion_ID": [
        f"TX-{i:03d}" for i in range(1, 101)
    ],
    "Monto_USD": np.round(montos, 2),
    "Hora_Dia": np.round(horas, 1),
    "Etiqueta_Conocida": etiquetas_semisupervisadas
})


# Guardamos los datos iniciales
df.to_csv(
    "datos-0091/transacciones-0091.csv",
    index=False
)

print("===== TRANSACCIONES BANCARIAS =====")
print(df.head(10))

print("\n===== RESUMEN DE ETIQUETAS INICIALES =====")
print(
    df["Etiqueta_Conocida"].value_counts()
    .rename({
        -1: "Sin Etiquetar",
        0: "Normal",
        1: "Fraude"
    })
)


# ==========================================
# PASO 3. ESCALADO DE CARACTERISTICAS
# ==========================================

X = df[["Monto_USD", "Hora_Dia"]]
y_semi = df["Etiqueta_Conocida"]

scaler = StandardScaler()

X_escalado = scaler.fit_transform(X)


# ==========================================
# PASO 4. MODELO SEMISUPERVISADO
# ==========================================

# Creamos el modelo base
modelo_base = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Aplicamos Self-Training
modelo_semisupervisado = SelfTrainingClassifier(
    estimator=modelo_base,
    threshold=0.85,
    verbose=True
)

# Entrenamos el modelo
modelo_semisupervisado.fit(
    X_escalado,
    y_semi
)


# ==========================================
# PASO 5. PREDICCIONES FINALES
# ==========================================

df["Prediccion_Final"] = (
    modelo_semisupervisado.predict(X_escalado)
)

df["Estado_Final"] = df["Prediccion_Final"].map({
    0: "Legitima",
    1: "FRAUDE DETECTADO"
})

print("\n===== RESULTADOS DEL AUTO-ENTRENAMIENTO =====")
print(df["Estado_Final"].value_counts())

print("\n===== FRAUDES DESCUBIERTOS AUTOMATICAMENTE =====")

fraudes_descubiertos = df[
    (df["Etiqueta_Conocida"] == -1) &
    (df["Prediccion_Final"] == 1)
]

print(fraudes_descubiertos.head(5))


# Guardamos los resultados finales
df.to_csv(
    "datos-0091/resultados-0091.csv",
    index=False
)


# ==========================================
# PASO 6. EVALUACION DE PRECISION
# ==========================================

precision = accuracy_score(
    etiquetas_reales,
    df["Prediccion_Final"]
)

print("\n===== EVALUACION DEL MODELO =====")
print("Porcentaje de acierto:", round(precision * 100, 2), "%")


# ==========================================
# PASO 7. GRAFICAS ANTES Y DESPUES
# ==========================================

fig, axes = plt.subplots(1, 2, figsize=(14, 5))


# Grafica 1: Datos iniciales
sns.scatterplot(
    data=df,
    x="Hora_Dia",
    y="Monto_USD",
    hue="Etiqueta_Conocida",
    palette={
        -1: "lightgray",
        0: "dodgerblue",
        1: "crimson"
    },
    s=90,
    ax=axes[0]
)

axes[0].set_title(
    "1. Datos Iniciales (90% Sin Etiquetar en Gris)"
)

axes[0].set_xlabel("Hora del Dia (0 - 24 hrs)")
axes[0].set_ylabel("Monto de Transaccion ($ USD)")


# Grafica 2: Resultados semisupervisados
sns.scatterplot(
    data=df,
    x="Hora_Dia",
    y="Monto_USD",
    hue="Estado_Final",
    palette={
        "Legitima": "dodgerblue",
        "FRAUDE DETECTADO": "crimson"
    },
    s=90,
    ax=axes[1]
)

axes[1].set_title(
    "2. Resultado Semisupervisado (Etiquetas Propagadas)"
)

axes[1].set_xlabel("Hora del Dia (0 - 24 hrs)")
axes[1].set_ylabel("Monto de Transaccion ($ USD)")


plt.tight_layout()

# Guardamos la imagen de las dos graficas
plt.savefig(
    "datos-0091/graficas-0091.png",
    dpi=300,
    bbox_inches="tight"
)

# Mostramos las graficas en pantalla
plt.show()


# ==========================================
# PASO 8. EVALUADOR EN TIEMPO REAL
# ==========================================

print("\n===== EVALUADOR DE TRANSACCIONES =====")

monto = float(input("Ingresa el monto de la transaccion en USD: "))
hora = float(input("Ingresa la hora de la transaccion (0 a 24): "))

# Preparamos los datos para el modelo
nueva_transaccion = pd.DataFrame({
    "Monto_USD": [monto],
    "Hora_Dia": [hora]
})

# Escalamos la nueva transaccion
nueva_escalada = scaler.transform(nueva_transaccion)

# Realizamos la prediccion
resultado = modelo_semisupervisado.predict(nueva_escalada)

print("\n===== RESULTADO DE LA TRANSACCION =====")

if resultado[0] == 1:
    print("ALERTA: POSIBLE FRAUDE DETECTADO")
    print("Se recomienda bloquear la transaccion.")
else:
    print("TRANSACCION LEGITIMA")
    print("La transaccion puede aprobarse.")


print("\n===== PROGRAMA FINALIZADO =====")


print("programa realizado por ian gutierrez NC = 0091")