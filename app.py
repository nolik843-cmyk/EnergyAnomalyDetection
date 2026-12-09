from pathlib import Path
from secrets import randbits

import plotly.graph_objects as go
import streamlit as st

from energy import METHODS, Config, analyze
from energy.core import AVAILABLE_METHODS
from energy.csvio import csv_bytes, read_csv
from energy.demo import generate_readings, synthetic_demo

ROOT = Path(__file__).resolve().parent
REAL_CSV = ROOT / "data" / "uci235_excerpt.csv"
SYNTHETIC = "Синтетический пример с размеченными аномалиями"
REAL = "Реальные измерения UCI"
UPLOAD = "Загрузить CSV"
GENERATED = "Сгенерировать показания"

st.set_page_config(page_title="Аномалии энергопотребления", layout="wide")
st.title("Выявление аномалий потребления электроэнергии")

sources = [SYNTHETIC, GENERATED, UPLOAD]
if REAL_CSV.exists():
    sources.insert(0, REAL)
source = st.radio("Источник данных", sources, horizontal=True)
decimal = "."
try:
    if source == UPLOAD:
        uploaded = st.file_uploader("Файл CSV", type=["csv"])
        if uploaded is None:
            st.stop()
        separators = {"Автоматически": None, "Запятая": ",", "Точка с запятой": ";", "Табуляция": "\t"}
        delimiter = st.selectbox("Разделитель", list(separators))
        decimal = st.selectbox("Десятичный знак", [".", ","])
        frame = read_csv(uploaded.getvalue(), separators[delimiter])
    elif source == REAL:
        frame = read_csv(REAL_CSV.read_bytes(), ",")
        st.caption("UCI №235, активная мощность в кВт, минутные измерения, без разметки.")
    elif source == GENERATED:
        with st.form("generate_readings"):
            period_column, count_column, seed_column = st.columns(3)
            days = period_column.number_input("Дни", 1, 90, 14)
            anomalies = count_column.number_input("Число аномалий", 0, 100, 8,
                                                  help="Число аномалий должно быть меньше числа показаний.")
            seed = seed_column.number_input("Номер набора (seed)", 0, 2**32 - 1, 42)
            generate = st.form_submit_button("Создать по номеру")
            randomize = st.form_submit_button("Создать случайный набор")
        if generate or randomize:
            actual_seed = randbits(32) if randomize else seed
            st.session_state.generated_readings = (
                actual_seed, generate_readings(days, anomalies, actual_seed)
            )
            st.session_state.pop("analysis_result", None)
        if "generated_readings" not in st.session_state:
            st.stop()
        actual_seed, frame = st.session_state.generated_readings
        st.caption(f"Номер набора {actual_seed} · {len(frame)} показаний · "
                   f"{int(frame['label'].sum())} внесённых аномалий.")
        st.download_button("Скачать показания CSV", csv_bytes(frame),
                           file_name=f"readings-{actual_seed}.csv", mime="text/csv")
    else:
        frame = synthetic_demo()
        st.caption("Искусственный ряд для демонстрации и проверки метрик.")
except ValueError as exc:
    st.error(str(exc))
    st.stop()

with st.expander(f"Исходные данные · {len(frame):,} строк · {len(frame.columns)} столбцов"):
    st.dataframe(frame.head(30), hide_index=True)
columns = list(frame.columns)
with st.form("analysis"):
    left, right = st.columns(2)
    timestamp = left.selectbox("Столбец даты и времени", columns)
    value = right.selectbox("Столбец потребления", columns, index=1)
    date_format = left.text_input("Формат даты (если требуется)", placeholder="%d.%m.%Y %H:%M")
    labels = [None, *columns]
    label = right.selectbox("Столбец разметки", labels,
                            index=labels.index("label") if "label" in columns else 0,
                            format_func=lambda item: item or "Без разметки")
    meter = left.selectbox("Столбец прибора", labels, format_func=lambda item: item or "Один прибор")
    record = right.selectbox("Столбец ID записи", labels, format_func=lambda item: item or "Номер строки")
    missing = left.selectbox("Пропуски", ["Удалять", "Интерполировать одиночные пропуски"])
    temporal = right.checkbox("Временные признаки для Isolation Forest и LOF", value=True)
    methods = st.multiselect("Алгоритмы", AVAILABLE_METHODS, default=METHODS)
    a, b, c, d = st.columns(4)
    contamination = a.number_input("Доля аномалий", .001, .5, .02, step=.001, format="%.3f")
    neighbors = b.number_input("Соседи LOF", 2, 200, 20)
    trees = c.number_input("Деревья Isolation Forest", 10, 500, 100, step=10)
    z_threshold = d.number_input("Порог Z-score", .1, 20., 3., step=.1)
    submitted = st.form_submit_button("Запустить анализ", type="primary")

if submitted:
    st.session_state.pop("analysis_result", None)
    try:
        with st.spinner("Выполняется анализ"):
            # Нажатие кнопки запускает обучение и обнаружение в energy/core.py.
            result = analyze(frame, timestamp, value, methods=methods,
                             config=Config(contamination, neighbors, trees, z_threshold, temporal),
                             label=label, meter=meter, record=record, decimal=decimal,
                             date_format=date_format or None,
                             missing="drop" if missing == "Удалять" else "interpolate")
        st.session_state.analysis_result = (source, result)
    except ValueError as exc:
        st.error(str(exc))

if "analysis_result" in st.session_state:
    run_source, result = st.session_state.analysis_result
    st.header("Результаты анализа")
    st.caption(f"Источник последнего запуска — {run_source}. Время отображается в UTC.")
    chart, comparison, quality = st.tabs(["График и аномалии", "Сравнение", "Качество данных"])
    with chart:
        meter_id = st.selectbox("Прибор", result.quality["meter_id"])
        available = list(result.comparison["algorithm"].unique())
        method = st.selectbox("Алгоритм на графике", available)
        mask = result.results["meter_id"].eq(meter_id) & result.results["algorithm"].eq(method)
        rows = result.results[mask]
        series = result.cleaned[result.cleaned["meter_id"].eq(meter_id)]
        method_summary = result.comparison[
            result.comparison["meter_id"].eq(meter_id) & result.comparison["algorithm"].eq(method)]
        if method_summary.iloc[0]["status"] == "insufficient_data":
            st.warning("Для выбранного прибора требуется не менее пяти корректных измерений.")
        found = rows.loc[rows["is_anomaly"].fillna(False)]
        figure = go.Figure()
        figure.add_scatter(x=series["timestamp"], y=series["value"], mode="lines",
                           name="Потребление", line={"color": "#167977"})
        filled = series.loc[series["imputed"]]
        if not filled.empty:
            figure.add_scatter(x=filled["timestamp"], y=filled["value"], mode="markers",
                               name="Интерполяция", marker={"color": "#c98a20", "symbol": "diamond"})
        figure.add_scatter(x=found["timestamp"], y=found["value"], mode="markers", name="Аномалии",
                           marker={"color": "#c24134", "size": 8}, customdata=found["score"],
                           hovertemplate="%{x}<br>Значение %{y}<br>Оценка %{customdata:.3f}")
        figure.update_layout(xaxis_title="Дата и время (UTC)",
                             yaxis_title="Активная мощность, кВт" if run_source == REAL else "Значение",
                             legend={"orientation": "h"})
        st.plotly_chart(figure)
        st.subheader(f"Обнаруженные аномалии · {len(found)}")
        st.dataframe(found.sort_values("score", ascending=False), hide_index=True)
        st.download_button("Скачать все результаты CSV", csv_bytes(result.results),
                           file_name="anomaly_results.csv", mime="text/csv")
    with comparison:
        display = result.comparison.assign(parameters=result.comparison["parameters"].map(str))
        st.dataframe(display, hide_index=True)
        st.caption("Precision, Recall и F1 рассчитываются по известным меткам, когда присутствуют оба класса.")
        if not result.agreement.empty:
            st.subheader("Совпадение аномалий")
            st.dataframe(result.agreement, hide_index=True)
        st.download_button("Скачать сравнение CSV", csv_bytes(display),
                           file_name="comparison.csv", mime="text/csv")
    with quality:
        st.dataframe(result.quality, hide_index=True)
