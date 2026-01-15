FROM apache/airflow:2.7.1-python3.9
USER root
RUN apt-get update && apt-get install -y libgomp1
USER airflow

COPY airflow-requirements.txt /requirements.txt
RUN pip install --no-cache-dir -r /requirements.txt
