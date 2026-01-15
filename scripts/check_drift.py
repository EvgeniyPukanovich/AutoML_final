import pandas as pd
import numpy as np
import sys
import os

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

def check_drift():
    data = pd.read_csv('/opt/airflow/data/diamonds.csv')

    split_idx = int(len(data) * 0.8)
    reference_data = data.iloc[:split_idx]
    current_data = data.iloc[split_idx:]
    
    psi = calculate_psi(reference_data['carat'], current_data['carat'], buckettype='quantiles')
    
    threshold = float(os.getenv('DRIFT_THRESHOLD', 0.1))
    
    print(f"Calculated PSI: {psi}")
    
    if psi > threshold:
        print(f"DRIFT DETECTED! PSI ({psi:.4f}) > Threshold ({threshold})")
        return True # Drift есть, нужно переобучение
    else:
        print(f"No significant drift. PSI ({psi:.4f}) <= Threshold ({threshold})")
        return False

if __name__ == "__main__":
    is_drift = check_drift()
    sys.exit(0 if not is_drift else 1) 