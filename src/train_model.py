"""Модельді оқыту: TF-IDF белгілері мен үш классификаторды салыстыру.

Обучение и сравнение моделей.

Эксперимент: 3 варианта признаков × 3 алгоритма = 9 комбинаций.
  Признаки:   TF-IDF по словам (1–2-граммы),
              TF-IDF по символьным n-граммам (2–5, внутри слов),
              комбинация словесных и символьных признаков.
  Алгоритмы:  Multinomial Naive Bayes, Logistic Regression, линейный SVM.

Порядок:
1. Разделение датасета 80/20 со стратификацией по категориям.
2. 5-кратная кросс-валидация на ОБУЧАЮЩЕЙ выборке для каждой комбинации.
   Векторизатор в каждом фолде обучается только на обучающей части фолда.
3. Лучшая комбинация выбирается по среднему macro-F1 кросс-валидации
   (тестовая выборка в выборе не участвует).
4. Все 9 комбинаций обучаются на всей обучающей выборке и проверяются
   на тестовой (для таблицы сравнения).
5. Лучшая модель сохраняется как sklearn Pipeline в models/best_model.joblib.

Запуск из корня проекта:  python src/train_model.py
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
import scipy.sparse as sp
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data_preprocessing import RANDOM_STATE  # noqa: E402

DATA_FILE = ROOT / "data" / "news_dataset.csv"
SPLIT_DIR = ROOT / "data" / "splits"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

TEST_SIZE = 0.2
N_FOLDS = 5

FEATURE_NAMES = {
    "word": "TF-IDF сөздер (1–2-грамм)",
    "char": "TF-IDF символдар (2–5-грамм)",
    "word+char": "TF-IDF сөздер + символдар",
}
MODEL_NAMES = {
    "nb": "Multinomial Naive Bayes",
    "logreg": "Logistic Regression",
    "svm": "Linear SVM",
}


def word_vectorizer() -> TfidfVectorizer:
    # \w в Python понимает казахские буквы (ә, ғ, қ, ң, ө, ұ, ү, һ, і).
    # Стоп-слова не удаляются: стандартные английские/русские списки не
    # подходят для казахского языка.
    return TfidfVectorizer(
        analyzer="word",
        lowercase=True,
        token_pattern=r"(?u)\b\w\w+\b",
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.9,
        max_features=100_000,
        sublinear_tf=True,
    )


def char_vectorizer() -> TfidfVectorizer:
    # Символьные n-граммы внутри слов: «жаңалық», «жаңалықтар»,
    # «жаңалықтардың» имеют общие n-граммы основы, поэтому модель
    # связывает разные словоформы без стемминга.
    return TfidfVectorizer(
        analyzer="char_wb",
        lowercase=True,
        ngram_range=(2, 5),
        min_df=3,
        max_features=150_000,
        sublinear_tf=True,
    )


def make_features(kind: str):
    if kind == "word":
        return word_vectorizer()
    if kind == "char":
        return char_vectorizer()
    if kind == "word+char":
        return FeatureUnion([("word", word_vectorizer()), ("char", char_vectorizer())])
    raise ValueError(kind)


def make_classifier(kind: str):
    if kind == "nb":
        return MultinomialNB(alpha=0.1)
    if kind == "logreg":
        # alpha — сила регуляризации (alpha = 1/C, в scikit-learn ≥ 1.10 параметр C устарел).
        return LogisticRegression(alpha=0.1, max_iter=3000, class_weight="balanced")
    if kind == "svm":
        # LinearSVC не умеет predict_proba, поэтому оборачиваем в калибратор:
        # так приложение может показывать вероятности категорий.
        return CalibratedClassifierCV(
            LinearSVC(C=0.5, class_weight="balanced"), cv=3, method="sigmoid"
        )
    raise ValueError(kind)


def vectorize(train_texts, other_texts):
    """Обучает словесный и символьный векторизаторы на train, возвращает 3 варианта."""
    wv, cv = word_vectorizer(), char_vectorizer()
    w_tr, w_ot = wv.fit_transform(train_texts), wv.transform(other_texts)
    c_tr, c_ot = cv.fit_transform(train_texts), cv.transform(other_texts)
    return {
        "word": (w_tr, w_ot),
        "char": (c_tr, c_ot),
        "word+char": (sp.hstack([w_tr, c_tr]).tocsr(), sp.hstack([w_ot, c_ot]).tocsr()),
    }


def scores(y_true, y_pred) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted"),
    }


def model_input(df: pd.DataFrame) -> pd.Series:
    """Заголовок + текст (уже очищены в data_preprocessing.py)."""
    return (df["title"].fillna("") + ". " + df["text"].fillna("")).str.strip()


def main() -> None:
    t_start = time.perf_counter()
    df = pd.read_csv(DATA_FILE, encoding="utf-8")
    X = model_input(df)
    y = df["category"]

    idx_train, idx_test = train_test_split(
        df.index, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    df.loc[idx_train].to_csv(SPLIT_DIR / "train.csv", index=False, encoding="utf-8")
    df.loc[idx_test].to_csv(SPLIT_DIR / "test.csv", index=False, encoding="utf-8")
    X_train, y_train = X.loc[idx_train].to_numpy(), y.loc[idx_train].to_numpy()
    X_test, y_test = X.loc[idx_test].to_numpy(), y.loc[idx_test].to_numpy()
    print(f"Обучающая выборка: {len(X_train)}, тестовая: {len(X_test)}")

    # ---------------- 1. Кросс-валидация на обучающей выборке ----------------
    cv_rows = []
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    for fold, (tr, va) in enumerate(skf.split(X_train, y_train), start=1):
        t0 = time.perf_counter()
        feats = vectorize(X_train[tr], X_train[va])
        print(f"Фолд {fold}/{N_FOLDS}: векторизация {time.perf_counter() - t0:.1f} с")
        for fkind, (F_tr, F_va) in feats.items():
            for mkind in MODEL_NAMES:
                clf = make_classifier(mkind)
                t1 = time.perf_counter()
                clf.fit(F_tr, y_train[tr])
                pred = clf.predict(F_va)
                cv_rows.append({
                    "features": fkind, "model": mkind, "fold": fold,
                    "f1_macro": f1_score(y_train[va], pred, average="macro"),
                    "accuracy": accuracy_score(y_train[va], pred),
                    "fit_seconds": time.perf_counter() - t1,
                })
    cv_df = pd.DataFrame(cv_rows)
    cv_summary = (
        cv_df.groupby(["features", "model"])
        .agg(cv_f1_macro_mean=("f1_macro", "mean"), cv_f1_macro_std=("f1_macro", "std"),
             cv_accuracy_mean=("accuracy", "mean"))
        .reset_index()
    )

    # ---------------- 2. Обучение на всей train, проверка на test ----------------
    t0 = time.perf_counter()
    feats = vectorize(X_train, X_test)
    vec_time = time.perf_counter() - t0
    test_rows = []
    for fkind, (F_tr, F_te) in feats.items():
        for mkind in MODEL_NAMES:
            clf = make_classifier(mkind)
            t1 = time.perf_counter()
            clf.fit(F_tr, y_train)
            fit_s = time.perf_counter() - t1
            pred = clf.predict(F_te)
            row = {"features": fkind, "model": mkind, "train_seconds": fit_s,
                   "n_features": F_tr.shape[1]}
            row.update({f"test_{k}": v for k, v in scores(y_test, pred).items()})
            test_rows.append(row)
    results = cv_summary.merge(pd.DataFrame(test_rows), on=["features", "model"])
    results["features_name"] = results["features"].map(FEATURE_NAMES)
    results["model_name"] = results["model"].map(MODEL_NAMES)
    results = results.sort_values("cv_f1_macro_mean", ascending=False).reset_index(drop=True)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    results.round(4).to_csv(REPORTS_DIR / "model_comparison.csv", index=False, encoding="utf-8")
    cv_df.round(4).to_csv(REPORTS_DIR / "cv_folds.csv", index=False, encoding="utf-8")

    # ---------------- 3. Лучшая модель -> Pipeline ----------------
    best = results.iloc[0]
    pipeline = Pipeline([
        ("features", make_features(best["features"])),
        ("clf", make_classifier(best["model"])),
    ])
    t0 = time.perf_counter()
    pipeline.fit(X_train, y_train)
    best_train_s = time.perf_counter() - t0
    best_scores = scores(y_test, pipeline.predict(X_test))

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODELS_DIR / "best_model.joblib", compress=3)

    total_s = time.perf_counter() - t_start
    info = {
        "model": best["model"],
        "model_name": MODEL_NAMES[best["model"]],
        "features": best["features"],
        "features_name": FEATURE_NAMES[best["features"]],
        "classes": list(pipeline.classes_),
        "n_features": int(best["n_features"]),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "cv_folds": N_FOLDS,
        "cv_f1_macro_mean": float(best["cv_f1_macro_mean"]),
        "cv_f1_macro_std": float(best["cv_f1_macro_std"]),
        "test_metrics": {k: float(v) for k, v in best_scores.items()},
        "best_model_train_seconds": round(best_train_s, 2),
        "full_experiment_seconds": round(total_s, 1),
        "final_vectorization_seconds": round(vec_time, 2),
        "params": {k: repr(v) for k, v in pipeline.named_steps["clf"].get_params().items()
                   if not k.startswith("estimator__") and k != "estimator"},
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "random_state": RANDOM_STATE,
    }
    (MODELS_DIR / "model_info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    pd.set_option("display.width", 160)
    print("\nСравнение (отсортировано по macro-F1 кросс-валидации):")
    print(results[["features", "model", "cv_f1_macro_mean", "cv_f1_macro_std",
                   "test_accuracy", "test_f1_macro", "train_seconds"]].round(4).to_string())
    print(f"\nЛучшая модель: {info['model_name']} + {info['features_name']}")
    print(f"Тест: accuracy={best_scores['accuracy']:.4f}, macro-F1={best_scores['f1_macro']:.4f}")
    print(f"Обучение лучшей модели: {best_train_s:.1f} с; весь эксперимент: {total_s:.1f} с")


if __name__ == "__main__":
    main()
