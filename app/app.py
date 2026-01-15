from flask import Flask, request, jsonify
import mlflow.pyfunc
import pandas as pd
import random
import os
import csv
from datetime import datetime

app = Flask(__name__)

# Конфигурация
MLFLOW_URI = os.getenv('MLFLOW_TRACKING_URI')
mlflow.set_tracking_uri(MLFLOW_URI)
MODEL_NAME = "DiamondsPricePrediction"
LOG_FILE = "logs/api_requests.csv"

# Загрузка моделей (Глобально при старте, чтобы не грузить на каждый запрос)
# В реальном проде лучше использовать кеширование или отдельные контейнеры


# Настройка логирования
if not os.path.exists('logs'):
    os.makedirs('logs')
if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['timestamp', 'model_version', 'input_carat', 'input_cut', 'prediction'])

@app.route('/predict', methods=['POST'])
def predict():
    print("Loading models...")
    try:
        model_a = mlflow.pyfunc.load_model(model_uri=f"models:/{MODEL_NAME}/Production")
        print("Model A (Production) loaded.")
    except Exception as e:
        print(f"Failed to load Production model: {e}")
        model_a = None

    try:
        model_b = mlflow.pyfunc.load_model(model_uri=f"models:/{MODEL_NAME}/Staging")
        print("Model B (Staging) loaded.")
    except Exception as e:
        print(f"Failed to load Staging model: {e}")
        model_b = None

    data = request.json
    # Предполагаем, что приходит json вида {"carat": 0.5, "cut": "Ideal", ...}
    # Преобразуем в DataFrame для PyCaret модели
    df = pd.DataFrame([data])
    
    # Логика A/B сплита
    # Если модели B нет, всё шлем на A.
    split_ratio = float(os.getenv('AB_SPLIT_RATIO', 0.7)) # 70% на А
    
    is_staging = False
    
    if model_b and random.random() > split_ratio:
        is_staging = True
        model = model_b
        version = "Staging"
    elif model_a:
        model = model_a
        version = "Production"
    else:
        return jsonify({"error": "No models available"}), 500

    # Предсказание
    try:
        prediction = model.predict(df)[0]
    except Exception as e:
        return jsonify({"error": str(e)}), 400

    # Логирование
    with open(LOG_FILE, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            datetime.now().isoformat(),
            version,
            data.get('carat'),
            data.get('cut'),
            prediction
        ])

    return jsonify({
        "model_version": version,
        "prediction_price": prediction
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8000, debug=True)