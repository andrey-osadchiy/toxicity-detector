import os
import yaml
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score


def load_config(config_path: str = "configs/train_config.yaml") -> dict:
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg


def load_data(cfg: dict):
    data_path = cfg["data"]["path"]
    text_col = cfg["data"]["text_column"]
    target_col = cfg["data"]["target_column"]

    df = pd.read_csv(data_path)

    # На всякий случай приведём текст к str
    X = df[text_col].astype(str).values
    y = df[target_col].values

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=cfg["data"]["test_size"],
        random_state=cfg["data"]["random_state"],
        stratify=y,
    )
    return X_train, X_test, y_train, y_test


def train_baseline(cfg: dict):
    # 1. Загружаем данные
    X_train, X_test, y_train, y_test = load_data(cfg)

    # 2. Фичи: TF-IDF
    vec_cfg = cfg["features"]
    vectorizer = TfidfVectorizer(
        max_features=vec_cfg["max_features"],
        ngram_range=tuple(vec_cfg["ngram_range"]),
    )

    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # 3. Модель: LogisticRegression
    model_cfg = cfg["model"]
    clf = LogisticRegression(
        C=model_cfg["C"],
        max_iter=model_cfg["max_iter"],
        n_jobs=-1,
    )

    clf.fit(X_train_vec, y_train)

    # 4. Оценка
    y_pred = clf.predict(X_test_vec)
    f1 = f1_score(y_test, y_pred, average="macro")
    print(f"F1 macro on test: {f1:.4f}")

    # 5. Сохраняем модель + векторизатор
    os.makedirs("models", exist_ok=True)
    model_path = os.path.join("models", "baseline.joblib")

    artifact = {
        "vectorizer": vectorizer,
        "model": clf,
        "f1_macro": f1,
    }

    joblib.dump(artifact, model_path)
    print(f"Saved model to: {model_path}")


if __name__ == "__main__":
    config = load_config()
    train_baseline(config)
