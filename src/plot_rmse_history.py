import mlflow
from mlflow.tracking import MlflowClient
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime

EXPERIMENT_NAME = "MetLife_Scoring"
OUTPUT_CSV = "rmse_history.csv"
OUTPUT_PNG = "rmse_history.png"

client = MlflowClient()
experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
if experiment is None:
    raise ValueError(f"No existe el experimento '{EXPERIMENT_NAME}' en MLflow")

runs = client.search_runs(
    experiment_ids=[experiment.experiment_id],
    order_by=["attributes.start_time ASC"]
)

rows = []
for run in runs:
    rmse = run.data.metrics.get("rmse")
    run_name = run.data.tags.get("mlflow.runName", run.info.run_id)
    start_time_ms = run.info.start_time
    if rmse is not None and start_time_ms is not None:
        rows.append({
            "run_name": run_name,
            "rmse": rmse,
            "start_time_ms": start_time_ms,
            "start_time": datetime.fromtimestamp(start_time_ms / 1000.0).strftime("%Y-%m-%d %H:%M:%S"),
            "run_id": run.info.run_id,
        })

if not rows:
    raise ValueError("No encontré runs con la métrica 'rmse' en el experimento MetLife_Scoring")

df = pd.DataFrame(rows)
df.to_csv(OUTPUT_CSV, index=False)

plt.figure(figsize=(12, 6))
plt.plot(df["run_name"], df["rmse"], marker="o")
plt.title("Evolución histórica del RMSE - MetLife_Scoring")
plt.xlabel("Run")
plt.ylabel("RMSE")
plt.xticks(rotation=45, ha="right")
plt.grid(True)
plt.tight_layout()
plt.savefig(OUTPUT_PNG, dpi=150, bbox_inches="tight")
plt.close()

print(f"Archivo CSV generado: {OUTPUT_CSV}")
print(f"Imagen generada: {OUTPUT_PNG}")
print(df[["run_name", "start_time", "rmse"]].to_string(index=False))
