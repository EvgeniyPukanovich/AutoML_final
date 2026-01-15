import mlflow
import mlflow.sklearn
import pandas as pd
from pycaret.regression import * 
from mlflow.tracking import MlflowClient
import os

MLFLOW_URI = os.getenv('MLFLOW_TRACKING_URI', "http://mlflow:5000")
mlflow.set_tracking_uri(MLFLOW_URI)

EXPERIMENT_NAME = "diamonds_price_automl"
mlflow.set_experiment(EXPERIMENT_NAME)

def train_and_register():
    print("Загрузка данных...")
    try:
        data = pd.read_csv('/opt/airflow/data/diamonds.csv')
    except FileNotFoundError:
        print("Локальный файл не найден, пробуем скачать через PyCaret...")
        from pycaret.datasets import get_data
        data = get_data('diamonds', verbose=False)

    print("Инициализация PyCaret (Regression setup)...")
    # n_jobs=1 обязательно для Docker, чтобы не убить контейнер по памяти
    # log_experiment=False, так как мы логируем вручную ниже
    s = setup(data, target='price', session_id=123, 
              verbose=False, html=False, log_experiment=False,
              n_jobs=1)

    print("Обучение...")
    # Используем быстрые модели регрессии:
    # dt - Decision Tree
    # lr - Linear Regression
    # gbr - Gradient Boosting Regressor (чуть медленнее, но точнее)
    best_model = compare_models(include=['dt', 'lr', 'gbr'], fold=3, n_select=1, sort='R2')
    
    final_model = finalize_model(best_model)
    
    # Вытаскиваем метрики из PyCaret
    results_df = pull()
    r2 = results_df.iloc[0]['R2']
    rmse = results_df.iloc[0]['RMSE']
    
    print(f"Best Model Metrics: R2={r2}, RMSE={rmse}")

    print("Логирование и регистрация в MLflow...")
    model_name = "DiamondsPricePrediction"

    with mlflow.start_run(run_name="Retrain_Diamonds_Regression") as run:
        mlflow.log_metric("R2", float(r2))
        mlflow.log_metric("RMSE", float(rmse))
        
        mlflow.sklearn.log_model(
            sk_model=final_model,
            artifact_path="model",
            registered_model_name=model_name
        )
        print("Модель отправлена на сервер и зарегистрирована.")

    print("Обновление стадии модели...")
    client = MlflowClient()
    
    latest_version_info = client.get_latest_versions(model_name, stages=["None"])
    
    if latest_version_info:
        latest_version = latest_version_info[0].version
        print(f"Перевод версии {latest_version} в Staging...")
        
        client.transition_model_version_stage(
            name=model_name,
            version=latest_version,
            stage="Staging"
        )
        print("Успешно завершено.")
    else:
        print("Версия модели не найдена (возможно, авто-регистрация не сработала).")

if __name__ == "__main__":
    try:
        train_and_register()
    except Exception as e:
        print(f"CRITICAL ERROR: {e}")
        exit(1)