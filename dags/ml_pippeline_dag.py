from airflow import DAG
from airflow.operators.python import BranchPythonOperator
from airflow.operators.bash import BashOperator
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from pycaret.datasets import get_data
import os

default_args = {
    'owner': 'airflow',
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

# --- Вспомогательные функции для расчета PSI ---
def calculate_psi(expected, actual, buckettype='bins', buckets=10, axis=0):
    def scale_range (input, min, max):
        input += -(np.min(input))
        input /= np.max(input) / (max - min)
        input += min
        return input

    breakpoints = np.arange(0, buckets + 1) / (buckets) * 100

    if buckettype == 'bins':
        breakpoints = scale_range(breakpoints, np.min(expected), np.max(expected))
    elif buckettype == 'quantiles':
        breakpoints = np.stack([np.percentile(expected, b) for b in breakpoints])

    expected_percents = np.histogram(expected, breakpoints)[0] / len(expected)
    actual_percents = np.histogram(actual, breakpoints)[0] / len(actual)

    def sub_psi(e_perc, a_perc):
        if a_perc == 0: a_perc = 0.0001
        if e_perc == 0: e_perc = 0.0001
        
        value = (e_perc - a_perc) * np.log(e_perc / a_perc)
        return(value)

    psi_value = np.sum(sub_psi(expected_percents[i], actual_percents[i]) for i in range(0, len(expected_percents)))
    return psi_value

def check_drift_logic(**kwargs):
    print("Loading data for drift check...")
    data = pd.read_csv('/opt/airflow/data/diamonds.csv')
    
    # Делим данные: 80% исторические (Reference), 20% новые (Current)
    split_idx = int(len(data) * 0.8)
    reference_data = data.iloc[:split_idx]
    current_data = data.iloc[split_idx:]
    
    psi = calculate_psi(reference_data['carat'], current_data['carat'], buckettype='quantiles')
    
    print(f"Calculated PSI for 'carat': {psi}")
    
    # Порог из переменной окружения или дефолтный 0.1
    THRESHOLD = float(os.getenv('DRIFT_THRESHOLD', 0.1))
    
    if psi > THRESHOLD:
        print(f"DRIFT DETECTED! PSI ({psi:.4f}) > Threshold ({THRESHOLD}). triggering retraining.")
        return 'trigger_retraining'
    else:
        print(f"No significant drift. PSI ({psi:.4f}) <= Threshold ({THRESHOLD}).")
        return 'no_drift'

# --- Определение DAG ---
with DAG(
    'diamonds_drift_pipeline_v2',
    default_args=default_args,
    description='Monitor diamonds data drift and retrain model if needed',
    schedule_interval='@daily',
    start_date=datetime(2026, 1, 1),
    catchup=False,
) as dag:

    check_drift_task = BranchPythonOperator(
        task_id='check_data_drift',
        python_callable=check_drift_logic,
    )

    retrain_task = BashOperator(
        task_id='trigger_retraining',
        bash_command='python /opt/airflow/scripts/train_automl.py'
    )

    no_drift_task = BashOperator(
        task_id='no_drift',
        bash_command='echo "Data is stable, no retraining needed."'
    )

    check_drift_task >> [retrain_task, no_drift_task]