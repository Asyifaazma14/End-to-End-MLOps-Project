import time
import random
import requests

EXPORTER_PREDICT_URL = "http://127.0.0.1:8000/predict"

import time
import random
import requests
import numpy as np # Tambahkan numpy jika tersedia untuk tipe data presisi

EXPORTER_PREDICT_URL = "http://127.0.0.1:8000/predict"

def make_payload():
    # Mengirim 10 fitur sesuai urutan di data_bersih_eksperimen.csv
    return {
        "inputs": [[
            1,      # Gender (int)
            27,     # Age (int)
            9,      # Occupation (int)
            6.1,    # Sleep Duration (float)
            6,      # Quality of Sleep (int)
            42,     # Physical Activity Level (int)
            6,      # Stress Level (int)
            3,      # BMI Category (int)
            77,     # Heart Rate (int)
            4200    # Daily Steps (int)
        ]]
    }

if __name__ == "__main__":
    for i in range(500):
        try:
            r = requests.post(EXPORTER_PREDICT_URL, json=make_payload())
            print(f"Iterasi {i} | Status: {r.status_code}")
        except Exception as e:
            print(f"Error: {e}")
        time.sleep(0.3)

if __name__ == "__main__":
    print("Memulai simulasi trafik...")
    for i in range(500):
        try:
            r = requests.post(EXPORTER_PREDICT_URL, json=make_payload(), timeout=10)
            print(f"Iterasi {i} | Status: {r.status_code}")
        except Exception as e:
            print(f"Error: {e}")
        time.sleep(0.3)