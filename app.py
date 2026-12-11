"""Қазақша жаңалықтарды жіктеу жүйесі — Streamlit қосымшасы.

Іске қосу (жоба түбірінен):  streamlit run app.py
Модель алдын ала оқытылып, models/best_model.joblib файлында сақталуы керек.

Дизайн: ақ фон, бір көк акцент (#185FA5), мәтін — Montserrat,
тақырыптар — газет стиліндегі PT Serif. Түстер .streamlit/config.toml файлында.
"""

from __future__ import annotations

import html
import json
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

from src.predict import MODEL_FILE, TextTooShortError, load_model, predict_news

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"
FIGS = REPORTS / "figures"

st.set_page_config(page_title="Қазақша жаңалықтарды жіктеу", page_icon="📰", layout="centered")

CATEGORY_INFO = {
    "Оқиғалар мен қылмыс": "Оқиғалар, қылмыс, төтенше жағдайлар, сот істері",
    "Саяхат": "Туризм, саяхат, елдер мен қалалар",
    "Спорт": "Футбол, бокс, теннис, хоккей және басқа спорт түрлері",
    "Мәдениет": "Музыка, кино, шоу-бизнес, өнер, кітаптар",
    "Экономика": "Нарық, қаржы, баға, жылжымайтын мүлік",
    "Ғылым және технологиялар": "Ғылым, интернет, гаджеттер, жаңа технологиялар",
    "Денсаулық": "Медицина, аурулар, денсаулық сақтау",
}

AUTHOR = "Ғалым Нұрали, КИКО-301 тобының 3-курс студенті"

MONTHS_KZ = ["қаңтар", "ақпан", "наурыз", "сәуір", "мамыр", "маусым",
             "шілде", "тамыз", "қыркүйек", "қазан", "қараша", "желтоқсан"]

# ----------------------------------------------------------------------------
# Стильдер
# ----------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Montserrat:wght@400;500;600&family=PT+Serif:wght@400;700&display=swap');

:root { --accent: #185FA5; --accent-soft: #E6F1FB; --ink: #1F1F1F;
        --muted: #6B6B66; --line: #E3E5E8; --paper: #F5F6F8; }

html, body, .stApp, .stMarkdown, p, li, label, input, textarea, button, table,
[data-testid="stMetricValue"], [data-testid="stMetricLabel"], [data-testid="stCaptionContainer"] {
    font-family: 'Montserrat', 'Segoe UI', sans-serif !important;
}
h1, h2, h3, .serif { font-family: 'PT Serif', Georgia, serif !important;
                     font-weight: 700 !important; color: var(--ink); letter-spacing: -0.01em; }
h1 { font-size: 2.1rem !important; }
h2 { font-size: 1.45rem !important; margin-top: 1.6rem !important; }
h3 { font-size: 1.15rem !important; }
p, li { line-height: 1.65; }

/* Жоғарғы мәзір — ортада */
[data-testid="stTopNav"] { justify-content: center; }
[data-testid="stTopNav"] + div { position: absolute; right: 0; width: auto !important; }

.block-container { max-width: 860px; padding-top: 4.2rem; padding-bottom: 4rem; }

/* Газет «бас тақтасы» */
.masthead { border-top: 3px solid var(--ink); border-bottom: 1px solid var(--ink);
            padding: 10px 0 12px; margin: 0 0 1.6rem; text-align: center; }
.masthead .mh-meta { display: flex; justify-content: space-between; font-size: 0.72rem;
                     color: var(--muted); text-transform: uppercase; letter-spacing: 0.08em; }
.masthead .mh-title { font-family: 'PT Serif', Georgia, serif; font-weight: 700;
                      font-size: 2rem; line-height: 1.15; margin: 6px 0 4px; color: var(--ink); }
.masthead .mh-sub { font-size: 0.85rem; color: var(--muted); }

.kicker { font-size: 0.72rem; font-weight: 600; color: var(--accent); text-transform: uppercase;
          letter-spacing: 0.1em; margin-bottom: -0.4rem; }
.lead { font-size: 1.05rem; color: #3D3D3A; }

/* Метрикалар */
[data-testid="stMetric"] { background: var(--paper); border-radius: 8px; padding: 14px 16px; }
[data-testid="stMetricLabel"] p { font-size: 0.78rem !important; color: var(--muted) !important; }
[data-testid="stMetricValue"] { font-size: 1.6rem !important; font-weight: 500; }

/* Санаттар карточкалары */
.cat-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 10px; }
.cat-card { border: 1px solid var(--line); border-radius: 8px; padding: 12px 14px; }
.cat-card .name { font-family: 'PT Serif', Georgia, serif; font-weight: 700; font-size: 1.02rem; }
.cat-card .desc { font-size: 0.82rem; color: var(--muted); margin-top: 2px; }

/* Нәтиже карточкасы */
.result { border: 1px solid var(--line); border-left: 4px solid var(--accent); border-radius: 0 8px 8px 0;
          padding: 16px 20px; margin: 1.2rem 0 1rem; }
.result .label { font-size: 0.75rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.08em; }
.result .cat { font-family: 'PT Serif', Georgia, serif; font-weight: 700; font-size: 1.9rem;
               color: var(--ink); line-height: 1.2; margin: 2px 0 4px; }
.result .conf { font-size: 0.9rem; color: var(--muted); }
.result .conf b { color: var(--accent); font-weight: 600; }

.prob { display: grid; grid-template-columns: 210px 1fr 56px; align-items: center;
        gap: 12px; padding: 7px 0; border-bottom: 1px solid var(--line); font-size: 0.88rem; }
.prob:last-child { border-bottom: none; }
.prob .bar { height: 6px; background: var(--paper); border-radius: 3px; overflow: hidden; }
.prob .bar div { height: 6px; background: #B4B7BD; border-radius: 3px; }
.prob.top { font-weight: 600; }
.prob.top .bar div { background: var(--accent); }
.prob .val { text-align: right; color: var(--muted); font-variant-numeric: tabular-nums; }

.note { background: var(--paper); border-radius: 8px; padding: 10px 14px; font-size: 0.85rem; color: #3D3D3A; }
hr { border-color: var(--line) !important; }
.footer { text-align: center; font-size: 0.75rem; color: var(--muted); margin-top: 3rem;
          border-top: 1px solid var(--line); padding-top: 12px; }

@media (max-width: 640px) {
  .prob { grid-template-columns: 1fr 48px; }
  .prob .bar { grid-column: 1 / -1; grid-row: 2; }
  .masthead .mh-title { font-size: 1.5rem; }
}
</style>
"""


def kicker(text: str) -> None:
    st.markdown(f'<div class="kicker">{html.escape(text)}</div>', unsafe_allow_html=True)


def masthead() -> None:
    today = date.today()
    st.markdown(
        f"""<div class="masthead">
          <div class="mh-meta"><span>№7 нұсқа</span>
          <span>{today.day} {MONTHS_KZ[today.month - 1]} {today.year}</span></div>
          <div class="mh-title">Қазақша жаңалықтарды жіктеу</div>
          <div class="mh-sub">Машиналық оқыту негізіндегі тақырыптық жіктеу жүйесі</div>
        </div>""",
        unsafe_allow_html=True,
    )


# ----------------------------------------------------------------------------
# Деректерді жүктеу (кэшпен)
# ----------------------------------------------------------------------------
def read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None


@st.cache_resource(show_spinner="Модель жүктелуде...")
def get_model():
    return load_model()


@st.cache_data
def get_test_examples() -> pd.DataFrame | None:
    path = ROOT / "data" / "splits" / "test.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path, encoding="utf-8")
    # Әр санаттан 3 нақты жаңалық (тест жиынынан — модель оларды оқу кезінде көрмеген)
    return (df.groupby("category", group_keys=False).head(3)
              .sort_values("category").reset_index(drop=True))


def show_image(name: str, caption: str) -> None:
    path = FIGS / name
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.info(f"График табылмады: {name}. `python src/evaluate_model.py` іске қосыңыз.")


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def fmt_int(n: int) -> str:
    return f"{n:,}".replace(",", " ")


# ----------------------------------------------------------------------------
# Беттер
# ----------------------------------------------------------------------------
def page_home() -> None:
    kicker("Жоба туралы қысқаша")
    st.markdown("# Жаңалықтың тақырыбын бірнеше секундта анықтаңыз")
    st.markdown(
        '<p class="lead">Жүйе қазақ тіліндегі жаңалық мәтінін талдап, оның тақырыптық '
        "санатын машиналық оқыту моделі арқылы автоматты түрде анықтайды.</p>",
        unsafe_allow_html=True,
    )
    info = read_json(ROOT / "models" / "model_info.json")
    c1, c2, c3 = st.columns(3)
    c1.metric("Санаттар", len(CATEGORY_INFO))
    if info:
        c2.metric("Тест дәлдігі", pct(info["test_metrics"]["accuracy"]))
        c3.metric("Оқыту мысалдары", fmt_int(info["train_size"]))

    st.markdown("## Қосымшаның мақсаты")
    st.markdown(
        "- Жаңалықтарды тақырып бойынша жылдам сұрыптау.\n"
        "- Жаңалық сайттары мен редакцияларға мақалаларды санаттарға бөлуге көмектесу.\n"
        "- Қазақ тіліндегі мәтіндерді өңдеуде машиналық оқытудың қолданылуын көрсету."
    )
    st.markdown("## Жүйе анықтайтын санаттар")
    cards = "".join(
        f'<div class="cat-card"><div class="name">{html.escape(k)}</div>'
        f'<div class="desc">{html.escape(v)}</div></div>'
        for k, v in CATEGORY_INFO.items()
    )
    st.markdown(f'<div class="cat-grid">{cards}</div>', unsafe_allow_html=True)
    st.write("")
    st.page_link(PAGE_CLASSIFY, label="Жаңалықты жіктеуге өту →")


def page_classify() -> None:
    kicker("Жіктеу")
    st.markdown("# Жаңалықты жіктеу")
    if not MODEL_FILE.exists():
        st.error("Оқытылған модель табылмады. Алдымен `python src/train_model.py` іске қосыңыз.")
        return
    try:
        get_model()
    except Exception as exc:  # noqa: BLE001
        st.error(f"Модельді жүктеу мүмкін болмады: {exc}")
        return

    # Өрістердің мәнін виджет құрылмай тұрып өзгерту үшін on_click callback қолданылады.
    def fill_example(row: pd.Series) -> None:
        st.session_state["title_input"] = row["title"]
        st.session_state["news_input"] = row["text"]

    def clear_inputs() -> None:
        st.session_state["title_input"] = ""
        st.session_state["news_input"] = ""

    examples = get_test_examples()
    if examples is not None:
        with st.expander("Тест жиынынан нақты жаңалық мысалын алу"):
            options = ["—"] + [f"[{r.category}] {r.title}" for r in examples.itertuples()]
            choice = st.selectbox("Мысал таңдаңыз", options, index=0,
                                  help="Бұл жаңалықтарды модель оқу кезінде көрмеген.")
            if choice != "—":
                st.button("Мысалды өріске қою", on_click=fill_example,
                          args=(examples.iloc[options.index(choice) - 1],))

    title = st.text_input("Тақырып (міндетті емес)", key="title_input",
                          placeholder="Мысалы: Қазақстан құрамасы іріктеу кезеңінде жеңді")
    text = st.text_area("Жаңалық мәтіні", height=220, key="news_input",
                        placeholder="Жаңалық мәтінін осында қойыңыз...")
    col_a, col_b, _ = st.columns([1, 1, 4])
    run = col_a.button("Жіктеу", type="primary", width="stretch")
    col_b.button("Тазалау", on_click=clear_inputs, width="stretch")

    if not run:
        return
    if not text.strip() and not title.strip():
        st.warning("Мәтін бос. Жаңалық мәтінін енгізіңіз.")
        return
    try:
        res = predict_news(text, title)
    except TextTooShortError as exc:
        st.warning(str(exc))
        return
    except Exception as exc:  # noqa: BLE001
        st.error(f"Жіктеу кезінде қате шықты: {exc}")
        return

    st.markdown(
        f"""<div class="result">
          <div class="label">Болжанған санат</div>
          <div class="cat">{html.escape(res['category'])}</div>
          <div class="conf">Модельдің сенімділігі: <b>{pct(res['confidence'])}</b></div>
        </div>""",
        unsafe_allow_html=True,
    )
    if res["confidence"] < 0.5:
        st.markdown('<div class="note">Сенімділік төмен: мәтін бірнеше тақырыпқа ұқсас '
                    "болуы мүмкін.</div>", unsafe_allow_html=True)

    st.markdown("### Санаттардың ықтималдықтары")
    rows = "".join(
        f'<div class="prob{" top" if cat == res["category"] else ""}">'
        f"<span>{html.escape(cat)}</span>"
        f'<div class="bar"><div style="width:{max(p * 100, 0.5):.1f}%"></div></div>'
        f'<span class="val">{pct(p)}</span></div>'
        for cat, p in res["probabilities"].items()
    )
    st.markdown(f"<div>{rows}</div>", unsafe_allow_html=True)


def page_model() -> None:
    kicker("Модель")
    st.markdown("# Модель туралы")
    info = read_json(ROOT / "models" / "model_info.json")
    ds = read_json(REPORTS / "dataset_info.json")
    if not info:
        st.error("model_info.json табылмады. Алдымен модельді оқытыңыз.")
        return

    st.markdown("## Қолданылған алгоритм")
    c1, c2, c3 = st.columns(3)
    c1.metric("Алгоритм", info["model_name"])
    c2.metric("Белгілер", "Сөздер + символдар" if info["features"] == "word+char"
              else info["features_name"])
    c3.metric("Белгілер саны", fmt_int(info["n_features"]))
    st.markdown(
        f"Ең жақсы модель **9 нұсқаның** ішінен {info['cv_folds']}-қатпарлы "
        f"кросс-валидацияның орташа macro-F1 мәні бойынша таңдалды "
        f"(**{info['cv_f1_macro_mean']:.4f} ± {info['cv_f1_macro_std']:.4f}**). "
        "Тест жиыны таңдауға қатыспады."
    )
    st.markdown(
        "**Мәтінді өңдеу.** HTML мен сілтемелерді жою, сайттың қызметтік сөйлемдерін "
        "(жазылу шақырулары, тілші қолтаңбасы) алып тастау, бос орындарды қалыпқа келтіру, "
        "латын «ə» әрпін қазақтың «ә» әрпіне ауыстыру. Ағылшын/орыс стоп-сөздері мен "
        "стемминг қолданылмайды. Сөз формаларын (жаңалық, жаңалықтар, жаңалықтардың) "
        "символдық n-граммалар ескереді."
    )

    st.markdown("## Датасет")
    if ds:
        c1, c2, c3 = st.columns(3)
        c1.metric("Бастапқы мақалалар", fmt_int(ds["raw_rows"]))
        c2.metric("Дайын датасет", fmt_int(ds["final_rows"]))
        c3.metric("Санаттар", len(ds["per_class_final"]))
        st.markdown(
            f"**Дереккөз:** [{ds['source']}]({ds['source_url']}). "
            "Санаттар мақала сілтемесіндегі сайт бөлімінен (рубрикадан) алынды. "
            "Географиялық бөлімдер (Қазақстан жаңалықтары, Әлем жаңалықтары) тақырыпты "
            "сипаттамайтындықтан алынып тасталды. Әр санат 1500 мақаламен шектелді."
        )
    show_image("category_distribution.png", "Санаттар бойынша мақалалар саны")
    show_image("text_length.png", "Мәтін ұзындығы (сөз саны)")

    st.markdown("## Оқыту параметрлері")
    st.markdown(
        f"- Оқыту / тест: **{info['train_size']} / {info['test_size']}** "
        "(80/20, санаттар бойынша стратификация)\n"
        f"- Ең жақсы модельді оқыту уақыты: **{info['best_model_train_seconds']} с**\n"
        f"- Барлық эксперимент (9 нұсқа × 5 қатпар): **{info['full_experiment_seconds']} с**\n"
        f"- Оқытылған күні: {info['trained_at'][:10]}, scikit-learn {info['sklearn_version']}"
    )
    tf_path = REPORTS / "top_features.csv"
    if tf_path.exists():
        st.markdown("## Әр санаттың ең маңызды белгілері")
        st.caption("«сөз» — сөз белгісі, ‹әріп› — символдық n-грамма (сөз бөлігі). "
                   "Модель осы белгілер бойынша санатты анықтайды.")
        tf = pd.read_csv(tf_path, encoding="utf-8")

        def fmt(name: str) -> str:
            kind, _, value = name.partition("__")
            if not value:  # тек бір белгі түрі қолданылған
                return f"«{name}»"
            return f"«{value}»" if kind == "word" else f"‹{value.strip()}›"

        top = tf[tf["rank"] <= 10].groupby("category")["feature"].apply(
            lambda s: ", ".join(dict.fromkeys(fmt(x) for x in s)))
        st.dataframe(top.rename("Белгілер").rename_axis("Санат").reset_index(),
                     hide_index=True, width="stretch")


def page_results() -> None:
    kicker("Нәтижелер")
    st.markdown("# Модельдің сапасы")
    metrics = read_json(REPORTS / "metrics.json")
    if not metrics:
        st.error("metrics.json табылмады. `python src/evaluate_model.py` іске қосыңыз.")
        return
    st.caption(f"Барлық көрсеткіштер тест жиынында ({metrics['test_size']} мақала) "
               "автоматты түрде есептелді.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", pct(metrics["accuracy"]))
    c2.metric("Precision", pct(metrics["precision_macro"]))
    c3.metric("Recall", pct(metrics["recall_macro"]))
    c4.metric("F1 (macro)", pct(metrics["f1_macro"]))

    st.markdown("## Алгоритмдерді салыстыру")
    comp_path = REPORTS / "model_comparison.csv"
    if comp_path.exists():
        comp = pd.read_csv(comp_path, encoding="utf-8")
        table = pd.DataFrame({
            "Алгоритм": comp["model_name"],
            "Белгілер": comp["features_name"],
            "CV macro-F1": comp["cv_f1_macro_mean"].round(4),
            "Тест accuracy": comp["test_accuracy"].round(4),
            "Тест macro-F1": comp["test_f1_macro"].round(4),
            "Уақыт, с": comp["train_seconds"].round(1),
        })
        st.dataframe(table, hide_index=True, width="stretch")
    show_image("model_comparison.png", "Алгоритмдер мен белгілерді салыстыру (macro-F1)")

    st.markdown("## Қате матрицасы")
    tab1, tab2 = st.tabs(["Үлес бойынша", "Саны бойынша"])
    with tab1:
        show_image("confusion_matrix_normalized.png", "Әр жол — нақты санат, баған — болжам")
    with tab2:
        show_image("confusion_matrix.png", "Әр жол — нақты санат, баған — болжам")

    st.markdown("## Санаттар бойынша есеп")
    rep_path = REPORTS / "classification_report.csv"
    if rep_path.exists():
        rep = pd.read_csv(rep_path, index_col=0, encoding="utf-8").round(3)
        st.dataframe(rep, width="stretch")
    show_image("per_class_f1.png", "Precision, Recall, F1 әр санат үшін")

    st.markdown("## Қателерді талдау")
    pairs_path = REPORTS / "confused_pairs.csv"
    if pairs_path.exists():
        pairs = pd.read_csv(pairs_path, encoding="utf-8").head(8)
        pairs.columns = ["Нақты санат", "Болжанған санат", "Саны", "Үлесі"]
        pairs["Үлесі"] = pairs["Үлесі"].map(pct)
        st.markdown("Модель жиі шатастыратын санаттар жұптары:")
        st.dataframe(pairs, hide_index=True, width="stretch")
    err_path = REPORTS / "misclassified_examples.csv"
    if err_path.exists():
        err = pd.read_csv(err_path, encoding="utf-8").head(15)
        with st.expander("Қате жіктелген мысалдар"):
            st.dataframe(err[["title", "category", "predicted", "confidence"]].rename(columns={
                "title": "Тақырып", "category": "Нақты", "predicted": "Болжам",
                "confidence": "Сенімділік"}), hide_index=True, width="stretch")


def page_about() -> None:
    kicker("Жоба туралы")
    st.markdown("# Жаңалықтар мәтіндерін тақырыптық санаттар бойынша жіктеу")
    st.markdown(
        """
**Пән:** Жасанды интеллект және нейрожелілер · **Нұсқа:** №7

**Жобаны орындаған:** Ғалым Нұрали, КИКО-301 тобының 3-курс студенті

## Мақсаты
Қазақ тіліндегі жаңалық мәтіндерін машиналық оқыту әдістері арқылы тақырыптық
санаттарға автоматты түрде жіктейтін жүйе әзірлеу.

## Міндеттері
1. Санаттары бар қазақша жаңалықтар датасетін табу және дайындау.
2. Қазақ тіліне сәйкес мәтінді алдын ала өңдеуді жүзеге асыру.
3. Мәтінді TF-IDF арқылы сандық белгілерге айналдыру (сөздер, символдар, екеуі бірге).
4. Naive Bayes, Logistic Regression және SVM модельдерін оқытып, салыстыру.
5. Ең жақсы модельді метрикалар мен қате матрицасы арқылы бағалау.
6. Қазақ тіліндегі пайдаланушы қосымшасын жасау.

## Жұмыс істеу принципі
1. Пайдаланушы жаңалық мәтінін енгізеді.
2. Мәтін оқыту кезіндегідей тазаланады.
3. TF-IDF векторизаторы мәтінді сандық векторға айналдырады.
4. Оқытылған классификатор әр санаттың ықтималдығын есептейді.
5. Ең жоғары ықтималдығы бар санат нәтиже ретінде көрсетіледі.

## Технологиялар
Python 3 · Pandas · NumPy · Scikit-learn (TF-IDF, Naive Bayes, Logistic Regression,
Linear SVM, Pipeline) · Matplotlib · Seaborn · Joblib · Streamlit

## Шектеулер
- Санаттар сайт рубрикаларынан алынды, сондықтан кейбір мақалалардың белгісі нақты емес болуы мүмкін.
- «Саясат» санаты жоқ: датасетте саясатқа арналған жеткілікті тақырыптық бөлім болмады.
- Барлық деректер бір дереккөзден (Tengri News), басқа сайттардың стилінде сапа төмендеуі мүмкін.
- Санаттар саны тең емес (414-тен 1500-ге дейін).
"""
    )


# ----------------------------------------------------------------------------
# Навигация (жоғарғы мәзір)
# ----------------------------------------------------------------------------
PAGE_HOME = st.Page(page_home, title="Басты бет", url_path="home", default=True)
PAGE_CLASSIFY = st.Page(page_classify, title="Жаңалықты жіктеу", url_path="classify")
PAGE_MODEL = st.Page(page_model, title="Модель туралы", url_path="model")
PAGE_RESULTS = st.Page(page_results, title="Нәтижелер", url_path="results")
PAGE_ABOUT = st.Page(page_about, title="Жоба туралы", url_path="about")

nav = st.navigation([PAGE_HOME, PAGE_CLASSIFY, PAGE_MODEL, PAGE_RESULTS, PAGE_ABOUT],
                   position="top")
st.markdown(CSS, unsafe_allow_html=True)
masthead()
nav.run()
st.markdown(f'<div class="footer">Жобаны орындаған: <b>{AUTHOR}</b><br>'
            "Қазақша жаңалықтарды жіктеу жүйесі · №7 нұсқа · "
            "Дереккөз: Tengri News (Kaggle, MIT)</div>", unsafe_allow_html=True)
