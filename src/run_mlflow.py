import os
import mlflow
import mlflow.sklearn
from datetime import datetime
from sklearn.model_selection import train_test_split
from mlflow.tracking import MlflowClient

from training import (
    get_db_engine, load_training_data, prepare_features_target,
    train_model, evaluate_dataset, save_model, generate_report
)


def run_pipeline_with_tracking():
    # 1. Configurar el experimento en MLflow
    mlflow.set_experiment("MetLife_Insurance_Cost")

    # Capturamos las variables de entorno para guardarlas como parámetros
    n_iter = int(os.getenv('HIPERPARAM_ITERATIONS', 30)) #cambie
    cv_folds = int(os.getenv('CV_FOLDS', 5))
    run_name = f"XGBoost_External_{datetime.now().strftime('%m%d_%H%M')}"

    print(f"Iniciando pipeline con MLflow tracking (Run: {run_name})...")

    # 2. Iniciar la corrida de MLflow
    with mlflow.start_run(run_name=run_name):

        # Registrar configuración inicial
        mlflow.log_param("search_method", "RandomizedSearchCV")
        mlflow.log_param("cv_folds", cv_folds)
        mlflow.log_param("n_iter", n_iter)

        # ---- EJECUCIÓN DEL PIPELINE ORIGINAL ----
        engine = get_db_engine()
        df = load_training_data(engine)
        X, y_transformed, y_original = prepare_features_target(df)

        # 1. Split train/test
        X_train_full, X_test, y_train_full, y_test, y_train_orig_full, y_test_orig = train_test_split(
            X, y_transformed, y_original, test_size=0.2, random_state=43, shuffle=True
        )

        # 2. Split train/validation
        X_train, X_val, y_train, y_val, y_train_orig, y_val_orig = train_test_split(
            X_train_full, y_train_full, y_train_orig_full, test_size=0.2, random_state=43, shuffle=True
        )

        # Entrenar (ejecuta tu RandomizedSearchCV tal cual lo tienes)
        best_model, random_search = train_model(X_train, y_train)

        train_metrics, _ = evaluate_dataset(
            best_model,
            X_train,
            y_train,
            y_train_orig,
            "train"
        )

        val_metrics, _ = evaluate_dataset(
            best_model,
            X_val,
            y_val,
            y_val_orig,
            "validation"
        )

        test_metrics, _ = evaluate_dataset(
            best_model,
            X_test,
            y_test,
            y_test_orig,
            "test"
        )
        overfitting_score = train_metrics['r2'] - val_metrics['r2']

        # Guardar local (mantiene tus archivos pkl y json intactos)

        metrics = {
            'train': train_metrics,
            'validation': val_metrics,
            'test': test_metrics,
            'overfitting_score': overfitting_score
        }

        model_path = save_model(best_model, metrics, random_search.best_params_)
        generate_report(metrics, random_search.best_params_, random_search)
        # ----------------------------------------

        # 3. REGISTRAR RESULTADOS EN MLFLOW
        # Limpiamos los nombres de los parámetros encontrados
        best_params_clean = {k.replace('model__', ''): v for k, v in random_search.best_params_.items()}
        mlflow.log_params(best_params_clean)

        mlflow.log_metric("best_cv_rmse", -random_search.best_score_)

        # TRAIN
        mlflow.log_metric("train_rmse", train_metrics['rmse'])
        mlflow.log_metric("train_r2", train_metrics['r2'])

        # VALIDATION
        mlflow.log_metric("val_rmse", val_metrics['rmse'])
        mlflow.log_metric("val_r2", val_metrics['r2'])
        mlflow.log_metric("val_mae", val_metrics['mae'])
        mlflow.log_metric("val_mape", val_metrics['mape'])

        # TEST (el más importante)
        mlflow.log_metric("test_rmse", test_metrics['rmse'])
        mlflow.log_metric("test_r2", test_metrics['r2'])
        mlflow.log_metric("test_mae", test_metrics['mae'])
        mlflow.log_metric("test_mape", test_metrics['mape'])

        # OVERFITTING
        mlflow.log_metric("overfitting_score", overfitting_score)
        #####

        # Guardar el artefacto del pipeline serializado en MLflow
        mlflow.sklearn.log_model(
            sk_model=best_model,
            artifact_path="insurance_xgb_pipeline",
            input_example=X_train.head(3)
        )

        client = MlflowClient()
        mlflow.set_tag("stage", "candidate") ##
        experiment = client.get_experiment_by_name("MetLife_Insurance_Cost")
        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=["metrics.test_rmse ASC"]
        )

        # limpiar champion anterior
        for run in runs:
            if run.data.tags.get("stage") == "champion":
                client.set_tag(run.info.run_id, "stage", "archived")

        # marcar nuevo champion
        best_run = runs[0]
        client.set_tag(best_run.info.run_id, "stage", "champion")

        print("Pipeline completado y trackeado en MLflow con éxito.")

if __name__ == "__main__":

    run_pipeline_with_tracking()