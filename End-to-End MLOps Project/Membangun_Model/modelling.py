import os
import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

DATA_CLEAN_PATH = os.getenv(
    "DATA_CLEAN_PATH",
    "namadataset_preprocessing/data_bersih_eksperimen.csv"
)
TARGET_COL = os.getenv("TARGET_COL", "Sleep Disorder")

EXPERIMENT_NAME = os.getenv("EXPERIMENT_NAME", "Sleep_Health_Experiment_Asyifa_Baseline")
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")


def main():
    # Load cleaned data (hasil preprocessing)
    df = pd.read_csv(DATA_CLEAN_PATH)
    df.columns = df.columns.str.strip()

    if TARGET_COL not in df.columns:
        raise ValueError(
            f"TARGET_COL '{TARGET_COL}' tidak ditemukan. Kolom tersedia: {df.columns.tolist()}"
        )

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # MLflow setup (LOCAL)
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    mlflow.sklearn.autolog(
        log_models=True,
        log_input_examples=True,
        log_model_signatures=True
    )


    # 1 kombinasi parameter saja (TANPA tuning)
    params = {"n_estimators": 200, "max_depth": 10}

    with mlflow.start_run(run_name=f"RF_baseline_{params['n_estimators']}_{params['max_depth']}"):
        rf = RandomForestClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            random_state=42
        )
        rf.fit(X_train, y_train)

        # Tidak perlu hitung metrik manual; autolog akan catat.
        # (Kalau kamu ingin lihat print saja, boleh, tapi jangan mlflow.log_* manual)
        _ = rf.score(X_test, y_test)
        print("[OK] Training selesai. Cek MLflow UI untuk metrik & artefak.")


if __name__ == "__main__":
    main()
