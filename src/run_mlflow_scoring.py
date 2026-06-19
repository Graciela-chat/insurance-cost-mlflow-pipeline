import os
import mlflow
from datetime import datetime

from scoring import (
    create_scoring_dataset,
    load_scoring_data,
    load_training_model,
    generate_predictions,
    save_predictions_to_db,
    evaluate_predictions,
    get_db_engine
)

def run_scoring_with_tracking():

    mlflow.set_experiment("MetLife_Scoring")

    n_samples = int(os.getenv("SCORING_SAMPLE_SIZE", 10))

    run_name = f"Scoring_{datetime.now().strftime('%m%d_%H%M')}"

    print(f"Iniciando scoring con MLflow (Run: {run_name})")

    with mlflow.start_run(run_name=run_name):

        # Parámetros
        mlflow.log_param("sample_size", n_samples)

        # Pipeline original
        engine = get_db_engine()

        create_scoring_dataset(engine, n_samples=n_samples)

        scoring_df = load_scoring_data(engine)

        model = load_training_model()

        results_df = generate_predictions(model, scoring_df)

        save_predictions_to_db(engine, results_df)

        metrics = evaluate_predictions(results_df)

        # Métricas
        mlflow.log_metric("rmse", metrics["rmse"])
        mlflow.log_metric("mae", metrics["mae"])
        mlflow.log_metric("r2", metrics["r2"])
        mlflow.log_metric("mape", metrics["mape"])
        mlflow.log_metric("n_samples", metrics["n_samples"])

        # Guardar resultados como artefacto
        results_file = "scoring_results.csv"
        results_df.to_csv(results_file, index=False)

        mlflow.log_artifact(results_file)

        print("Scoring completado y registrado en MLflow")

if __name__ == "__main__":
    run_scoring_with_tracking()