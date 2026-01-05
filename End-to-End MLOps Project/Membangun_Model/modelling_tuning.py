import os
import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, RandomizedSearchCV

DATA_CLEAN_PATH = os.getenv(
    "DATA_CLEAN_PATH",
    "namadataset_preprocessing/data_bersih_eksperimen.csv"
)
TARGET_COL = os.getenv("TARGET_COL", "Sleep Disorder")

EXPERIMENT_NAME = os.getenv("EXPERIMENT_NAME_TUNING", "Sleep_Health_Experiment_Asyifa_Tuning")

# Local (skilled) default:
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")

# Advanced (Dagshub): set via env/Secrets, JANGAN hardcode di file
MLFLOW_TRACKING_USERNAME = os.getenv("MLFLOW_TRACKING_USERNAME", "")
MLFLOW_TRACKING_PASSWORD = os.getenv("MLFLOW_TRACKING_PASSWORD", "")

RANDOM_STATE = int(os.getenv("RANDOM_STATE", "42"))
TEST_SIZE = float(os.getenv("TEST_SIZE", "0.2"))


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
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    # MLflow setup (LOCAL atau DAGSHUB)
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    # Kalau pakai Dagshub, credentials harus ada (via env/secrets)
    if "dagshub.com" in MLFLOW_TRACKING_URI.lower():
        if not MLFLOW_TRACKING_USERNAME or not MLFLOW_TRACKING_PASSWORD:
            raise ValueError(
                "Dagshub dipilih tapi MLFLOW_TRACKING_USERNAME/PASSWORD belum di-set.\n"
                "Simpan token di GitHub Secrets / environment variable, jangan taruh di file."
            )

    # WAJIB: autolog saja (tanpa logging manual)
    mlflow.sklearn.autolog(log_models=True)

    # Model sama dengan baseline: RandomForest
    rf = RandomForestClassifier(random_state=RANDOM_STATE)

    # Tuning beberapa kombinasi hyperparameter
    param_dist = {
        "n_estimators": [50, 100, 200, 300, 500],
        "max_depth": [None, 5, 10, 15, 20],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", "log2", None],
    }

    search = RandomizedSearchCV(
        estimator=rf,
        param_distributions=param_dist,
        n_iter=20,
        cv=3,
        scoring="f1_weighted",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=1,
        refit=True
    )

    with mlflow.start_run(run_name="RF_tuning_randomizedsearch"):
        search.fit(X_train, y_train)
        best_model = search.best_estimator_
        score = best_model.score(X_test, y_test)

        print("[OK] Tuning selesai.")
        print("Best params:", search.best_params_)
        print("Test score:", score)
        print("Cek MLflow UI untuk metrik & artefak.")


if __name__ == "__main__":
    main()
