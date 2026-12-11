"""Деректерді дайындау: Tengri News жаңалықтарынан тақырыптық датасет құрастыру.

Подготовка данных: из сырого датасета Tengri News (Kaggle) собирается
размеченный датасет data/news_dataset.csv.

Что делает скрипт:
1. Определяет рубрику каждой статьи по разделу сайта в её URL.
2. Сопоставляет рубрики с 7 тематическими категориями (CATEGORY_MAP).
3. Очищает тексты функцией clean_text() — ТОЙ ЖЕ, что применяется к
   пользовательскому тексту в приложении.
4. Удаляет пустые, слишком короткие тексты и дубликаты.
5. Ограничивает каждую категорию MAX_PER_CLASS статьями.
6. Сохраняет датасет, статистику и графики распределения.

Запуск из корня проекта:  python src/data_preprocessing.py
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_FILE = ROOT / "data" / "raw" / "tengri_news.csv"
OUT_FILE = ROOT / "data" / "news_dataset.csv"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"

RANDOM_STATE = 42
MAX_PER_CLASS = 1500
MIN_TEXT_LEN = 150  # символов после очистки

# ---------------------------------------------------------------------------
# Рубрики сайта -> тематические категории (на казахском языке).
# Географические рубрики (kazakhstan_news, world_news, регионы) и общие
# (news, story, article) НЕ используются: они не описывают тему новости.
# ---------------------------------------------------------------------------
CATEGORY_MAP: dict[str, str] = {
    # Оқиғалар мен қылмыс — происшествия и криминал
    "crime": "Оқиғалар мен қылмыс",
    "events": "Оқиғалар мен қылмыс",
    "totenshe": "Оқиғалар мен қылмыс",
    "accidents": "Оқиғалар мен қылмыс",
    # Саяхат — туризм и путешествия (поддомен kaz.tengritravel.kz)
    "tengritravel": "Саяхат",
    "travel": "Саяхат",
    # Спорт
    "allsports": "Спорт",
    "sports": "Спорт",
    "boxing": "Спорт",
    "football": "Спорт",
    "tennis": "Спорт",
    "hockey": "Спорт",
    "cycle_racing": "Спорт",
    # Мәдениет — культура и шоу-бизнес
    "music": "Мәдениет",
    "cinema": "Мәдениет",
    "show": "Мәдениет",
    "oner": "Мәдениет",
    "books": "Мәдениет",
    "culture": "Мәдениет",
    "style": "Мәдениет",
    # Экономика
    "naryk": "Экономика",
    "money": "Экономика",
    "private_finance": "Экономика",
    "economic": "Экономика",
    "buildings": "Экономика",
    # Ғылым және технологиялар
    "science": "Ғылым және технологиялар",
    "internet": "Ғылым және технологиялар",
    "gadgets": "Ғылым және технологиялар",
    "damu": "Ғылым және технологиялар",
    "tech": "Ғылым және технологиялар",
    "smart-generation": "Ғылым және технологиялар",
    # Денсаулық
    "densaulyq": "Денсаулық",
}

CATEGORIES: list[str] = sorted(set(CATEGORY_MAP.values()))

# ---------------------------------------------------------------------------
# Очистка текста
# ---------------------------------------------------------------------------
# Предложения-«хвосты» сайта (призывы подписаться, реклама, подпись
# корреспондента). Их нужно удалять: иначе модель выучит не тему, а
# служебный текст конкретной рубрики (утечка метки), например
# «Instagram-дағы Kaz.tengritravel.kz-ке қосылыңыз!» встречается только в «Саяхат».
_BOILERPLATE_SENTENCE = re.compile(
    r"tengri|telegram|instagram|facebook|вконтакте|youtube|tiktok|"
    r"жазылыңыз|жазыл!|тіркеліңіз|қосылыңыз|aviata|авиата|"
    r"парақшаларынан оқи|сілтеме бойынша|сілтемесіз жаңалық|"
    r"^соңғы жаңалықтар\.?$|^қазақстан жаңалықтары\.?$|толық мәліметті таба аласыз|жазылып алыңыз|©",
    flags=re.IGNORECASE,
)
# «..., - деп хабарлайды Tengrinews.kz тілшісі» внутри предложения.
_REPORTER_PHRASE = re.compile(
    r"[,]?\s*[-–—]?\s*деп хабарлайды\s+\S*\s*(тілшісі)?", flags=re.IGNORECASE
)
_HTML_TAG = re.compile(r"<[^>]+>")
_URL = re.compile(r"https?://\S+|www\.\S+")
_EMAIL = re.compile(r"\S+@\S+\.\S+")
_SPACES = re.compile(r"\s+")
_SENT_SPLIT = re.compile(r"(?<=[.!?…])\s+")

# В казахских текстах иногда вместо кириллической «ә» набирают
# латинскую шву «ə». Приводим к единому написанию, чтобы «дəл» и «дәл»
# считались одним словом.
_CHAR_FIX = str.maketrans({"ə": "ә", "Ə": "Ә", " ": " ", "​": ""})


def clean_text(text: str) -> str:
    """Очищает текст новости. Используется и при обучении, и в приложении.

    Казахские буквы (ә, ғ, қ, ң, ө, ұ, ү, һ, і) не затрагиваются.
    Стоп-слова и стемминг не применяются: для казахского языка нет
    надёжных стандартных списков, а словоформы учитываются символьными
    n-граммами на этапе векторизации.
    """
    if not isinstance(text, str):
        return ""
    text = html.unescape(text)
    text = text.translate(_CHAR_FIX)
    text = _HTML_TAG.sub(" ", text)
    text = _URL.sub(" ", text)
    text = _EMAIL.sub(" ", text)
    text = _REPORTER_PHRASE.sub("", text)
    text = _SPACES.sub(" ", text).strip()
    sentences = [s for s in _SENT_SPLIT.split(text) if not _BOILERPLATE_SENTENCE.search(s)]
    return " ".join(sentences).strip()


def make_model_input(title: str, text: str) -> str:
    """Текст, который подаётся модели: заголовок + текст новости."""
    title = clean_text(title)
    text = clean_text(text)
    return f"{title}. {text}" if title else text


# ---------------------------------------------------------------------------
# Сборка датасета
# ---------------------------------------------------------------------------
def extract_section(url: str) -> str | None:
    """Раздел сайта из URL: kaz.tengrinews.kz/<раздел>/... или tengritravel."""
    if not isinstance(url, str):
        return None
    if "tengritravel.kz" in url:
        return "tengritravel"
    m = re.search(r"tengrinews\.kz/([^/]+)/", url)
    return m.group(1) if m else None


def build_dataset() -> pd.DataFrame:
    raw = pd.read_csv(RAW_FILE, encoding="utf-8")
    stats: dict = {"raw_rows": int(len(raw))}

    raw["section"] = raw["url"].map(extract_section)
    stats["raw_sections"] = raw["section"].value_counts(dropna=False).to_dict()

    df = raw[raw["section"].isin(CATEGORY_MAP)].copy()
    df["category"] = df["section"].map(CATEGORY_MAP)
    stats["after_mapping"] = int(len(df))
    stats["excluded_not_topical"] = int(len(raw) - len(df))

    df["title"] = df["title"].map(clean_text)
    df["text"] = df["text"].map(clean_text)

    before = len(df)
    df = df[df["text"].str.len() >= MIN_TEXT_LEN]
    stats["removed_short_or_empty"] = int(before - len(df))

    # Дубликаты: одинаковый текст, одинаковое начало текста (перепечатки
    # с мелкими правками) или одинаковый заголовок. Убираем, чтобы похожие
    # тексты не попали одновременно в обучающую и тестовую выборки.
    before = len(df)
    norm = df["text"].str.lower().str.replace(r"\W+", " ", regex=True).str.strip()
    df = df[~norm.duplicated()]
    norm = df["text"].str.lower().str.replace(r"\W+", " ", regex=True).str.strip()
    df = df[~norm.str[:200].duplicated()]
    df = df[~df["title"].str.lower().duplicated()]
    stats["removed_duplicates"] = int(before - len(df))

    stats["per_class_before_cap"] = df["category"].value_counts().to_dict()

    # Ограничение размера класса (случайная выборка, воспроизводимо).
    parts = [
        g.sample(n=min(len(g), MAX_PER_CLASS), random_state=RANDOM_STATE)
        for _, g in df.groupby("category")
    ]
    df = pd.concat(parts).sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
    df.insert(0, "id", range(1, len(df) + 1))
    df = df.rename(columns={"url": "source_url"})[
        ["id", "title", "text", "category", "section", "source_url"]
    ]

    stats["final_rows"] = int(len(df))
    stats["per_class_final"] = df["category"].value_counts().to_dict()
    stats["text_len_chars"] = df["text"].str.len().describe().round(1).to_dict()
    stats["text_len_words"] = df["text"].str.split().str.len().describe().round(1).to_dict()
    stats["missing_values"] = df.isna().sum().to_dict()
    stats["max_per_class"] = MAX_PER_CLASS
    stats["source"] = "Kazakh News Articles Dataset (Kaggle, Tengri News), MIT"
    stats["source_url"] = "https://www.kaggle.com/datasets/kuantaiulysalamat/kazakh-news-articles-dataset"
    return df, stats


def plot_distribution(df: pd.DataFrame, stats: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="white", rc={"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#C9CCD1", "axes.titleweight": "bold", "axes.titlesize": 12})

    order = df["category"].value_counts().index
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.countplot(data=df, y="category", order=order, color="#185FA5", ax=ax)
    ax.set_xlabel("Мақала саны")
    ax.set_ylabel("")
    ax.set_title("Санаттар бойынша мақалалар саны (дайын датасет)")
    for c in ax.containers:
        ax.bar_label(c, padding=3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "category_distribution.png", dpi=150)
    plt.close(fig)

    before = pd.Series(stats["per_class_before_cap"]).sort_values()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    before.plot.barh(ax=ax, color="#B4B7BD")
    ax.axvline(MAX_PER_CLASS, color="#185FA5", ls="--", label=f"Шектеу: {MAX_PER_CLASS}")
    ax.set_xlabel("Мақала саны")
    ax.set_title("Тазалаудан кейін, шектеуге дейін")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "category_distribution_before_cap.png", dpi=150)
    plt.close(fig)

    tmp = df.assign(words=df["text"].str.split().str.len())
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.boxplot(data=tmp, y="category", x="words", order=order, color="#85B7EB",
                showfliers=False, ax=ax)
    ax.set_xlabel("Сөз саны")
    ax.set_ylabel("")
    ax.set_title("Мәтін ұзындығы (сөз саны)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "text_length.png", dpi=150)
    plt.close(fig)


def main() -> None:
    df, stats = build_dataset()
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_FILE, index=False, encoding="utf-8")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "dataset_info.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    plot_distribution(df, stats)

    print(f"Сохранено: {OUT_FILE} ({len(df)} записей)")
    print("Исключено нетематических статей:", stats["excluded_not_topical"])
    print("Удалено коротких/пустых:", stats["removed_short_or_empty"])
    print("Удалено дубликатов:", stats["removed_duplicates"])
    print("Распределение по категориям:")
    for cat, n in stats["per_class_final"].items():
        print(f"  {cat:<28} {n}")


if __name__ == "__main__":
    main()
