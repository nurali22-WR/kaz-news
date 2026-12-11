"""Модель сапасын бағалау: метрикалар, қате матрицасы, графиктер, қателерді талдау.

Оценка качества сохранённой лучшей модели на тестовой выборке.

Создаёт в папке reports/:
  metrics.json                  — accuracy, precision, recall, F1 (macro / weighted)
  classification_report.csv/txt — метрики по каждой категории
  confused_pairs.csv            — какие категории модель путает чаще всего
  misclassified_examples.csv    — примеры ошибок с уверенностью модели
  top_features.csv              — самые значимые признаки каждой категории (если доступно)
  figures/confusion_matrix.png, confusion_matrix_normalized.png,
  figures/model_comparison.png, per_class_f1.png

Запуск из корня проекта (после train_model.py):  python src/evaluate_model.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.train_model import MODEL_NAMES, FEATURE_NAMES, model_input  # noqa: E402

ACCENT = "#185FA5"
PALETTE = [ACCENT, "#85B7EB", "#B4B7BD"]
sns.set_theme(style="white", rc={"axes.spines.top": False, "axes.spines.right": False,
                                 "axes.edgecolor": "#C9CCD1", "axes.titleweight": "bold",
                                 "axes.titlesize": 12, "grid.color": "#ECEEF1"})

MODEL_FILE = ROOT / "models" / "best_model.joblib"
TEST_FILE = ROOT / "data" / "splits" / "test.csv"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"


def plot_confusion(cm: np.ndarray, labels: list[str], normalized: bool, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 7.5))
    data = cm.astype(float) / cm.sum(axis=1, keepdims=True) if normalized else cm
    sns.heatmap(data, annot=True, fmt=".2f" if normalized else "d", cmap="Blues",
                xticklabels=labels, yticklabels=labels, cbar=False, ax=ax)
    ax.set_xlabel("Болжанған санат")
    ax.set_ylabel("Нақты санат")
    ax.set_title("Қате матрицасы" + (" (нормаланған)" if normalized else ""))
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_comparison(path: Path) -> None:
    comp = pd.read_csv(REPORTS_DIR / "model_comparison.csv")
    comp["Белгілер"] = comp["features"].map(FEATURE_NAMES)
    comp["Алгоритм"] = comp["model"].map(MODEL_NAMES)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, col, title in [
        (axes[0], "cv_f1_macro_mean", "Кросс-валидация, macro-F1 (оқыту жиыны)"),
        (axes[1], "test_f1_macro", "Тест жиыны, macro-F1"),
    ]:
        sns.barplot(data=comp, x="Алгоритм", y=col, hue="Белгілер", ax=ax,
                    palette=PALETTE)
        ax.set_title(title)
        ax.set_xlabel("")
        ax.set_ylabel("macro-F1")
        lo = max(0.0, comp[["cv_f1_macro_mean", "test_f1_macro"]].min().min() - 0.05)
        ax.set_ylim(lo, 1.0)
        for c in ax.containers:
            ax.bar_label(c, fmt="%.3f", fontsize=7, padding=2)
        ax.legend(fontsize=8, loc="upper right", frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_per_class(report: dict, labels: list[str], path: Path) -> None:
    rows = [{"Санат": c, "Метрика": m, "Мән": report[c][k]}
            for c in labels for m, k in [("Precision", "precision"), ("Recall", "recall"),
                                        ("F1", "f1-score")]]
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=pd.DataFrame(rows), y="Санат", x="Мән", hue="Метрика", ax=ax,
                palette=PALETTE)
    ax.set_xlim(0, 1.0)
    ax.set_ylabel("")
    ax.set_title("Санаттар бойынша сапа (тест жиыны)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def top_features(pipeline, labels: list[str], n: int = 15) -> pd.DataFrame | None:
    """Самые весомые признаки для каждой категории (для LR и NB)."""
    clf = pipeline.named_steps["clf"]
    feats = pipeline.named_steps["features"]
    if hasattr(clf, "calibrated_classifiers_"):
        # SVM с калибровкой: усредняем веса линейных SVM из всех фолдов калибровки.
        weights = np.mean([cc.estimator.coef_ for cc in clf.calibrated_classifiers_], axis=0)
    elif hasattr(clf, "coef_"):
        weights = clf.coef_
    elif hasattr(clf, "feature_log_prob_"):
        # log P(признак | класс) минус среднее по классам — отличительность признака.
        weights = clf.feature_log_prob_ - clf.feature_log_prob_.mean(axis=0)
    else:
        return None
    names = feats.get_feature_names_out()
    rows = []
    for i, label in enumerate(clf.classes_):
        for rank, j in enumerate(np.argsort(weights[i])[::-1][:n], start=1):
            rows.append({"category": label, "rank": rank, "feature": names[j],
                         "weight": round(float(weights[i, j]), 4)})
    return pd.DataFrame(rows)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pipeline = joblib.load(MODEL_FILE)
    test = pd.read_csv(TEST_FILE, encoding="utf-8")
    X_test, y_test = model_input(test), test["category"].to_numpy()
    labels = list(pipeline.classes_)

    y_pred = pipeline.predict(X_test)
    proba = pipeline.predict_proba(X_test)

    metrics = {
        "test_size": int(len(y_test)),
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_macro": precision_score(y_test, y_pred, average="macro"),
        "recall_macro": recall_score(y_test, y_pred, average="macro"),
        "f1_macro": f1_score(y_test, y_pred, average="macro"),
        "precision_weighted": precision_score(y_test, y_pred, average="weighted"),
        "recall_weighted": recall_score(y_test, y_pred, average="weighted"),
        "f1_weighted": f1_score(y_test, y_pred, average="weighted"),
        "n_errors": int((y_test != y_pred).sum()),
    }
    (REPORTS_DIR / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    report = classification_report(y_test, y_pred, labels=labels, output_dict=True, digits=4)
    pd.DataFrame(report).T.round(4).to_csv(REPORTS_DIR / "classification_report.csv",
                                           encoding="utf-8")
    (REPORTS_DIR / "classification_report.txt").write_text(
        classification_report(y_test, y_pred, labels=labels, digits=4), encoding="utf-8")

    cm = confusion_matrix(y_test, y_pred, labels=labels)
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(
        REPORTS_DIR / "confusion_matrix.csv", encoding="utf-8")
    plot_confusion(cm, labels, False, FIG_DIR / "confusion_matrix.png")
    plot_confusion(cm, labels, True, FIG_DIR / "confusion_matrix_normalized.png")
    plot_comparison(FIG_DIR / "model_comparison.png")
    plot_per_class(report, labels, FIG_DIR / "per_class_f1.png")

    # --- Анализ ошибок ---
    pairs = [{"true": labels[i], "predicted": labels[j], "count": int(cm[i, j]),
              "share_of_true_class": round(cm[i, j] / cm[i].sum(), 4)}
             for i in range(len(labels)) for j in range(len(labels)) if i != j and cm[i, j] > 0]
    pd.DataFrame(pairs).sort_values("count", ascending=False).to_csv(
        REPORTS_DIR / "confused_pairs.csv", index=False, encoding="utf-8")

    wrong = y_test != y_pred
    errors = test.loc[wrong, ["id", "title", "category", "source_url"]].copy()
    errors["predicted"] = y_pred[wrong]
    errors["confidence"] = proba[wrong].max(axis=1).round(4)
    errors["text_start"] = test.loc[wrong, "text"].str[:300]
    errors.sort_values("confidence", ascending=False).to_csv(
        REPORTS_DIR / "misclassified_examples.csv", index=False, encoding="utf-8")

    tf = top_features(pipeline, labels)
    if tf is not None:
        tf.to_csv(REPORTS_DIR / "top_features.csv", index=False, encoding="utf-8")

    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                      for k, v in metrics.items()}, ensure_ascii=False, indent=2))
    print(classification_report(y_test, y_pred, labels=labels, digits=4))
    print("Чаще всего путаются:")
    print(pd.DataFrame(pairs).sort_values("count", ascending=False).head(6).to_string(index=False))


if __name__ == "__main__":
    main()
