# ML Pipeline con MLflow

## Objetivo
Implementar un pipeline completo de Machine Learning para predecir costos de seguros, incluyendo entrenamiento, selección automática del mejor modelo, scoring y monitoreo.

## Entrenamiento
Se incorporó un conjunto de test (inicialmente no existía), permitiendo una evaluación final objetiva.

## Selección del modelo
Se modificó el código para que MLflow seleccione automáticamente el mejor modelo según la métrica test_rmse.
El modelo con menor error se etiqueta como **champion**.

Ventajas frente a la comparación manual:
- Automatización
- Menor error humano
- Reproducibilidad

## Scoring y MLflow
Se agregaron archivos:
- run_mlflow.py (training)
- run_mlflow_scoring.py (scoring)

El scoring:
- utiliza el modelo champion
- calcula métricas (RMSE, MAE, R², MAPE)
- registra resultados en MLflow

## RMSE
RMSE (Root Mean Squared Error) mide el error promedio de predicción.
Valores menores indican mejor desempeño.

## Monitoreo y Drift
Se simula drift variando el tamaño de muestra (n_samples) y usando selección aleatoria (ORDER BY RANDOM()).
Se analizan:
- Performance drift → cambios en RMSE
- Data drift → cambios en métricas de entrada (bmi_mean, age_mean)

También se generó un script para graficar la evolución histórica del RMSE.

## Resultados
Las imágenes de MLflow se encuentran en:
results/

## Observaciones
- No se contaba con requirements.txt → se instalaron dependencias manualmente
- Se utilizó PostgreSQL
- No se utilizó Docker por limitaciones de hardware
- Se separó la lógica con respecto a la ejecucion de Mlflow de training y scoring
- La carpeta `mlruns/` no se incluye en el repositorio debido a su tamaño, ya que contiene artefactos de MLflow (modelos, métricas y logs). Estos se generan automáticamente al ejecutar el pipeline.

## Conclusión
Se implementó un pipeline que entrena múltiples modelos, selecciona el mejor automáticamente y monitorea su rendimiento en distintos escenarios simulando producción.
