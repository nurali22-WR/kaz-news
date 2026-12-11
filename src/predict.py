"""Жаңа жаңалықты жіктеу: сақталған модельді жүктеу және болжам жасау.

Классификация нового текста сохранённой моделью.
Текст проходит ту же очистку clean_text(), что и обучающие данные.

Пример из командной строки (из корня проекта):
    python src/predict.py "Қазақстан құрамасы футболдан ... жеңіске жетті"
"""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data_preprocessing import clean_text  # noqa: E402

MODEL_FILE = ROOT / "models" / "best_model.joblib"
MIN_WORDS = 5


class TextTooShortError(ValueError):
    """Текст пустой или слишком короткий для надёжной классификации."""


@lru_cache(maxsize=1)
def load_model(path: Path = MODEL_FILE):
    if not path.exists():
        raise FileNotFoundError(
            f"Модель табылмады: {path}. Алдымен `python src/train_model.py` іске қосыңыз."
        )
    return joblib.load(path)


def predict_news(text: str, title: str = "") -> dict:
    """Возвращает категорию и вероятности всех категорий (по убыванию)."""
    title_c, text_c = clean_text(title), clean_text(text)
    model_text = f"{title_c}. {text_c}" if title_c else text_c
    if len(model_text.split()) < MIN_WORDS:
        raise TextTooShortError(f"Мәтін тым қысқа: кемінде {MIN_WORDS} сөз енгізіңіз.")

    model = load_model()
    proba = model.predict_proba([model_text])[0]
    ranked = sorted(zip(model.classes_, proba), key=lambda p: p[1], reverse=True)
    return {
        "category": ranked[0][0],
        "confidence": float(ranked[0][1]),
        "probabilities": {c: float(p) for c, p in ranked},
        "clean_text": model_text,
    }


if __name__ == "__main__":
    sample = " ".join(sys.argv[1:]) or (
        "Қазақстандық боксшы әлем чемпионатының финалында жеңіске жетіп, алтын медаль алды."
    )
    res = predict_news(sample)
    print("Санат:", res["category"], f"({res['confidence']:.1%})")
    for cat, p in res["probabilities"].items():
        print(f"  {cat:<28} {p:.1%}")
