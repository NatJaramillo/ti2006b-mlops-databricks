# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # Estadística básica con Plotly – TI2006B
# MAGIC
# MAGIC | Campo | Valor |
# MAGIC |---|---|
# MAGIC | **Pregunta** | ¿Cómo varían los montos de las transacciones entre canales (Online vs. Store)? |
# MAGIC | **Fuente de datos** | Datos **sintéticos** generados en este notebook (semilla `42`). No se usan datos del Reto porque están bajo acuerdo de confidencialidad. |
# MAGIC | **Unidades** | `amount` en unidades sintéticas (sin moneda real). `channel` es categórico: Online / Store. |
# MAGIC | **Política de valores faltantes** | Se excluyen las filas con `amount` o `channel` nulos (`dropna`). Se reporta cuántas se excluyen y se verifica que la suma de los conteos por grupo sea igual a las filas analizadas. |
# MAGIC | **Filtros o muestreo** | Ninguno. Se analizan las 200 filas generadas, menos los valores faltantes. |
# MAGIC
# MAGIC **Reproducción:** ejecutar todas las celdas en orden en una sesión limpia (*Run all*). Dependencias: `numpy`, `pandas`, `plotly` (las versiones se imprimen abajo).

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Datos y revisión de calidad

# COMMAND ----------

# MAGIC %pip install plotly

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import numpy as np
import pandas as pd
import plotly
import plotly.express as px

SEED = 42
rng = np.random.default_rng(SEED)
df = pd.DataFrame({
    "channel": ["Online"] * 100 + ["Store"] * 100,
    "amount": np.round(rng.lognormal(3.5, 0.6, 200), 2),
})
df.loc[0, "amount"] = np.nan  # valor faltante intencional para probar la política

print("Versions:", np.__version__, pd.__version__, plotly.__version__)
print("Rows:", len(df))
print("Missing values:\n", df[["amount", "channel"]].isna().sum())

clean = df.dropna(subset=["amount", "channel"]).copy()
if len(clean) < 2 or not np.isfinite(clean["amount"]).all():
    raise ValueError("Need at least two finite amounts")
print("Analyzed rows:", len(clean), "| Excluded rows:", len(df) - len(clean))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Estadística descriptiva

# COMMAND ----------

print(clean["amount"].describe().round(2))          # count, mean, std (muestral, ddof=1), min, Q1, mediana, Q3, max
print("Median:", round(clean["amount"].median(), 2))

by_channel = clean.groupby("channel")["amount"].agg(
    ["count", "mean", "median", "std", "min", "max"]
).round(2)
print(by_channel)

# Conciliación de conteos: la suma por grupo debe ser igual a las filas analizadas
assert by_channel["count"].sum() == len(clean), "Group counts do not add up to analyzed rows"
print("Count check OK:", int(by_channel["count"].sum()), "==", len(clean))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Visualizaciones interactivas (Plotly)

# COMMAND ----------

histogram = px.histogram(
    clean, x="amount", nbins=20, title="Transaction amount distribution",
    labels={"amount": "Amount (synthetic units)"},
)
histogram.add_vline(x=clean["amount"].mean(), line_dash="dash", annotation_text="Mean")
histogram.add_vline(x=clean["amount"].median(), line_dash="dot", annotation_text="Median",
                    annotation_position="top left")
histogram.show()

# COMMAND ----------

box = px.box(
    clean, x="channel", y="amount", title="Amounts by channel",
    labels={"amount": "Amount (synthetic units)", "channel": "Channel"},
)
box.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Métrica para la alerta de Databricks SQL
# MAGIC Se guarda un resumen de cada ejecución en una tabla Delta. Una **alerta de Databricks SQL** consulta la última fila y avisa si hay valores faltantes o si cambian las filas analizadas.
# MAGIC Ajusta el catálogo y el esquema si tu workspace usa otros (en Free Edition existe `workspace.default`).

# COMMAND ----------

from datetime import datetime, timezone

SUMMARY_TABLE = "workspace.default.basic_stats_summary"

summary = pd.DataFrame([{
    "run_ts": datetime.now(timezone.utc).isoformat(),
    "rows_raw": int(len(df)),
    "missing_amount": int(df["amount"].isna().sum()),
    "rows_analyzed": int(len(clean)),
    "mean_amount": float(round(clean["amount"].mean(), 2)),
    "median_amount": float(round(clean["amount"].median(), 2)),
    "std_amount": float(round(clean["amount"].std(), 2)),
}])
spark.createDataFrame(summary).write.mode("append").saveAsTable(SUMMARY_TABLE)
display(spark.table(SUMMARY_TABLE).orderBy("run_ts", ascending=False))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Conclusiones (revisado desde GitHub)
# MAGIC
# MAGIC - **Filas:** 200 crudas, 1 monto faltante excluido, **199 analizadas** (Online 99 + Store 100 = 199).
# MAGIC - **Estadísticas globales:** media **37.61**, mediana **32.06**, desviación estándar muestral **23.12**, mínimo **9.21**, Q1 **22.31**, Q3 **45.72**, máximo **190.25**.
# MAGIC - **Observación basada en estadísticas:** la media (37.61) es mayor que la mediana (32.06), lo que indica asimetría a la derecha; unos pocos montos altos jalan la media hacia arriba.
# MAGIC - **Observación basada en la gráfica:** en el box plot las medianas de ambos canales son parecidas (Online 32.78, Store 30.64), pero Store muestra más dispersión (std 27.84 vs 17.01) y más valores atípicos altos, incluido el máximo de 190.25.
# MAGIC - **Interpretación:** como ambos canales se generan con la misma distribución log-normal, las diferencias observadas se deben al azar del muestreo y no a un efecto real del canal.
# MAGIC - **Limitación:** los datos son sintéticos y la muestra es pequeña (~100 por canal). No se hizo prueba estadística y la exclusión del faltante deja grupos desiguales (99 vs 100).
