from dataclasses import dataclass
from time import perf_counter
import math

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_recall_fscore_support
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

# МЕТОДЫ ВЫЯВЛЕНИЯ АНОМАЛИЙ
#
# Isolation Forest (изолирующий лес) — ищет точки, которые легче остальных
# отделить случайными разбиениями. Учитывает несколько признаков одновременно.
#
# LOF (локальный фактор выброса) — ищет измерения, расположенные в областях
# меньшей плотности по сравнению с их ближайшими соседями.
#
# Z-score (стандартизованное отклонение) — выявляет слишком большие и слишком
# маленькие значения потребления относительно среднего значения ряда.
#
# Isolation Forest (EnergoCheck) — изолирующий лес с признаками основного
# проекта: изменениями потребления, скользящим средним и календарными признаками.
# В отличие от базового леса, применяет автоматический порог аномальности.
#
# Алгоритмы обучаются на истории каждого прибора; известные метки аномалий
# нужны только для оценки качества. Одна и та же история используется
# для обучения и обнаружения, поэтому метрики характеризуют этот набор данных.
METHODS = ("Isolation Forest", "LOF", "Z-score")
ENERGOCHECK_METHOD = "Isolation Forest (EnergoCheck)"
AVAILABLE_METHODS = (*METHODS, ENERGOCHECK_METHOD)


@dataclass(frozen=True)
class Config:
    # Настройки методов:
    # contamination — ожидаемая доля аномалий для базового леса и LOF.
    # neighbors — число соседей, по которым LOF оценивает локальную плотность.
    # trees — количество деревьев в базовом изолирующем лесу.
    # z_threshold — допустимое отклонение от среднего в стандартных отклонениях.
    # temporal — учитывать ли признаки времени в базовом лесу и LOF.
    contamination: float = 0.02
    neighbors: int = 20
    trees: int = 100
    z_threshold: float = 3.0
    temporal: bool = True

    def __post_init__(self):
        if not 0 < self.contamination <= 0.5:
            raise ValueError("Доля аномалий должна быть больше 0 и не выше 0,5.")
        if type(self.neighbors) is not int or not 2 <= self.neighbors <= 200:
            raise ValueError("Допустимо от 2 до 200 соседей.")
        if type(self.trees) is not int or not 10 <= self.trees <= 500:
            raise ValueError("Допустимо от 10 до 500 деревьев.")
        if not math.isfinite(self.z_threshold) or self.z_threshold <= 0:
            raise ValueError("Порог Z-score должен быть положительным конечным числом.")


@dataclass
class Analysis:
    results: pd.DataFrame
    comparison: pd.DataFrame
    quality: pd.DataFrame
    cleaned: pd.DataFrame
    agreement: pd.DataFrame


def prepare(frame, timestamp, value, *, label=None, meter=None, record=None,
            missing="drop", date_format=None, decimal="."):
    # Предобработка: проверяем входные столбцы, приводим дату и потребление
    # к нужным типам, устраняем некорректные значения и дубликаты по прибору.
    columns = [column for column in (timestamp, value, label, meter, record)
               if column is not None]
    if len(set(columns)) != len(columns) or not set(columns).issubset(frame.columns):
        raise ValueError("Выберите разные существующие столбцы.")
    if missing not in ("drop", "interpolate") or decimal not in (".", ","):
        raise ValueError("Неизвестный способ обработки пропусков или десятичный знак.")
    if frame.empty or len(frame) > 100_000:
        raise ValueError("На один запуск требуется от 1 до 100 000 записей.")
    source = frame.reset_index(drop=True)
    data = pd.DataFrame({
        "timestamp": pd.to_datetime(source[timestamp], format=date_format or "mixed",
                                    utc=True, errors="coerce"),
        "value": pd.to_numeric(source[value].astype("string").str.strip()
                               .str.replace(decimal, ".", regex=False), errors="coerce"),
        "meter_id": source[meter].astype("string").str.strip() if meter else "single",
        "record_id": source[record].astype("string").str.strip() if record else
        pd.Series(range(1, len(source) + 1), dtype="string"),
    })
    for key in ("meter_id", "record_id"):
        if data[key].isna().any() or data[key].eq("").any():
            raise ValueError(f"Столбец {key} содержит пустой идентификатор.")
    if data.duplicated(["meter_id", "record_id"]).any():
        raise ValueError("Идентификатор записи должен быть уникален внутри прибора.")
    if label is not None:
        marks = source[label].astype("string").str.strip().str.lower()
        data["label"] = marks.map({"0": 0, "0.0": 0, "false": 0,
                                   "1": 1, "1.0": 1, "true": 1})
        if (marks.notna() & marks.ne("") & data["label"].isna()).any():
            raise ValueError("Разметка должна содержать 0/1, true/false или пустые ячейки.")
    data["value"] = data["value"].astype(float)
    data.loc[~np.isfinite(data["value"]) | data["value"].lt(0), "value"] = np.nan
    data["imputed"] = False

    cleaned, quality = [], []
    for meter_id, group in data.groupby("meter_id", sort=False):
        valid = group.dropna(subset=["timestamp"]).sort_values("timestamp", kind="stable")
        # При совпадении времени отдаём предпочтение измеренному значению
        # вместо записи с пропущенным показанием.
        valid = valid.assign(_missing=valid["value"].isna()).sort_values(
            ["timestamp", "_missing"], kind="stable")
        series = valid.drop_duplicates("timestamp").drop(columns="_missing").copy()
        original_missing = series["value"].isna()
        if missing == "interpolate":
            # Заполняем только одиночные пропуски между измерениями,
            # сделанными через одинаковые интервалы времени.
            intervals = series["timestamp"].diff()
            step = intervals.median()
            isolated = (original_missing & intervals.eq(step) & intervals.shift(-1).eq(step)
                        & ~original_missing.shift(1, fill_value=True)
                        & ~original_missing.shift(-1, fill_value=True))
            midpoint = series["value"].shift(1) / 2 + series["value"].shift(-1) / 2
            series.loc[isolated, "value"] = midpoint[isolated]
            series.loc[isolated, "imputed"] = True
        series = series.dropna(subset=["value"])
        measured = series.loc[~series["imputed"], "value"]
        quality.append({
            "meter_id": meter_id, "input_rows": len(group),
            "invalid_timestamp": int(group["timestamp"].isna().sum()),
            "invalid_value": int(group["value"].isna().sum()),
            "duplicate_timestamp": len(valid) - len(valid.drop_duplicates("timestamp")),
            "imputed": int(series["imputed"].sum()), "retained": len(series),
            "min": measured.min(), "median": measured.median(), "max": measured.max(),
            "median_interval_seconds": series["timestamp"].diff().dt.total_seconds().median()
            if len(series) >= 2 else np.nan,
        })
        cleaned.append(series)
    return pd.concat(cleaned, ignore_index=True), pd.DataFrame(quality)


def _features(group, temporal):
    # Формирование признаков для Isolation Forest и LOF.
    # Без временных признаков модель получает только величину потребления.
    values = group["value"].to_numpy()
    if not temporal:
        return values.reshape(-1, 1)
    spacing = group["timestamp"].diff()
    regular = spacing.eq(spacing.median())
    delta = group["value"].diff().where(regular, 0).to_numpy()
    # Кодируем время суток и день недели через sin/cos, чтобы соседние
    # значения оставались близкими на границе суток и недели.
    time = group["timestamp"].dt
    daily = 2 * np.pi * (time.hour + time.minute / 60 + time.second / 3600) / 24
    weekly = 2 * np.pi * time.dayofweek / 7
    return np.column_stack((values, delta, np.sin(daily), np.cos(daily),
                            np.sin(weekly), np.cos(weekly)))


def _energocheck_features(group):
    # Признаки варианта Isolation Forest из EnergoCheck.
    # На вход здесь уже поступает интервальное потребление.
    # Используем абсолютное и относительное изменения, среднее текущего
    # и трёх предыдущих значений, месяц и день месяца.
    values = group["value"]
    previous = values.shift()
    absolute_change = values.diff().abs().fillna(0)
    relative_change = absolute_change.div(previous.where(previous.ne(0))).fillna(0)
    dates = group["timestamp"].dt
    return np.column_stack((values, absolute_change, relative_change,
                            values.rolling(4, min_periods=1).mean(), dates.month, dates.day))


def analyze(frame, timestamp="timestamp", value="value", *, methods=METHODS,
            config=Config(), **options):
    # Основная функция системы: подготовка данных, обучение и применение
    # выбранных алгоритмов, расчёт метрик и формирование результатов.
    methods = tuple(methods)
    if not methods or len(set(methods)) != len(methods) or not set(methods) <= set(AVAILABLE_METHODS):
        raise ValueError("Выберите один или несколько разных известных алгоритмов.")
    cleaned, quality = prepare(frame, timestamp, value, **options)
    # Восстановленные значения сохраняем для графика. В обучении и оценке
    # участвуют только измеренные значения без интерполяции.
    observed = cleaned.loc[~cleaned["imputed"]]
    groups = {key: group for key, group in observed.groupby("meter_id", sort=False)}
    date = pd.Timestamp.now(tz="UTC")
    outputs, reports = [], []
    for meter_id in quality["meter_id"]:
        # Для каждого счётчика обучаем модели отдельно и требуем минимум
        # пять наблюдений. Это учитывает индивидуальный профиль потребления.
        group = groups.get(meter_id, observed.iloc[:0])
        size = len(group)
        features = None
        if size >= 5 and ("Isolation Forest" in methods or "LOF" in methods):
            # Стандартизация признаков: вычисляем среднее и масштаб каждого
            # признака, затем приводим его к сопоставимому масштабу.
            features = StandardScaler().fit_transform(_features(group, config.temporal))
        for method in methods:
            start = perf_counter()
            params = {"z_threshold": config.z_threshold}
            if method == "Isolation Forest":
                params = {"contamination": config.contamination, "trees": config.trees,
                          "random_state": 42, "temporal": config.temporal}
            if method == "LOF":
                params = {"contamination": config.contamination, "neighbors": config.neighbors,
                          "effective_neighbors": min(config.neighbors, size - 1) if size >= 5 else None,
                          "temporal": config.temporal}
            if method == ENERGOCHECK_METHOD:
                params = {"contamination": "auto", "trees": 100, "random_state": 42}
            report = {"meter_id": meter_id, "algorithm": method, "observations": size,
                      "parameters": params, "status": "ok" if size >= 5 else "insufficient_data",
                      "anomalies": None, "anomaly_rate": None, "seconds": None,
                      "labeled": 0, "positives": 0, "precision": None, "recall": None, "f1": None}
            out = group.copy()
            out["algorithm"] = method
            out["analyzed_at"] = date
            out["status"] = report["status"]
            out["is_anomaly"] = pd.Series(pd.NA, index=group.index, dtype="boolean")
            out["score"] = np.nan
            if size >= 5:
                # Здесь реализованы четыре варианта анализа аномалий.
                # Модели обучаются без меток на текущей истории ряда.
                values = group["value"].to_numpy()
                if method == "Z-score":
                    # 1. Z-score — метод стандартизованного отклонения.
                    # Пример: если среднее потребление равно 2 кВт, а стандартное
                    # отклонение 0,5 кВт, то для 4 кВт оценка равна |4 - 2| / 0,5 = 4.
                    # При пороге 3 такое измерение будет признано аномальным.
                    # fit_transform вычисляет среднее и стандартное отклонение
                    # ряда и преобразует значения по формуле z = (x - mean) / std.
                    # Абсолютное значение z измеряет отклонение в обе стороны.
                    # Метод прост и быстр, но не учитывает время и соседние значения.
                    scaled = StandardScaler().fit_transform(values.reshape(-1, 1))
                    score = np.abs(scaled.ravel())
                    # Аномалия, если |z| строго больше выбранного порога.
                    flags = score > config.z_threshold
                elif method == "Isolation Forest":
                    # 2. Isolation Forest — метод изолирующего леса.
                    # В каждом дереве случайно выбираются признак и точка разбиения.
                    # Так измерения делятся на группы до отделения отдельных точек.
                    # Выбросы обычно изолируются меньшим числом разбиений.
                    # Например, необычный скачок ночью может выделяться сразу по
                    # нескольким признакам: потреблению, изменению и времени суток.
                    # ОБУЧЕНИЕ МОДЕЛИ: fit строит деревья на матрице признаков.
                    model = IsolationForest(n_estimators=config.trees, contamination=config.contamination,
                                            random_state=42, n_jobs=1).fit(features)
                    # ПРИМЕНЕНИЕ МОДЕЛИ: score_samples даёт оценку каждой точки.
                    # Меняем знак, чтобы большее число означало большую аномальность.
                    score = -model.score_samples(features)
                    # offset_ задаёт порог с учётом contamination (ожидаемой доли выбросов).
                    flags = score > -model.offset_
                elif method == ENERGOCHECK_METHOD:
                    # 3. Isolation Forest (EnergoCheck) — вариант того же алгоритма
                    # с другим набором признаков и автоматическим порогом.
                    # Учитывает типичный уровень последних четырёх наблюдений,
                    # величину и относительный размер изменения потребления.
                    # Это позволяет учитывать, насколько показание отличается
                    # от недавней истории конкретного прибора.
                    profile = _energocheck_features(group)
                    # ОБУЧЕНИЕ МОДЕЛИ: 100 деревьев и contamination="auto".
                    model = IsolationForest(n_estimators=params["trees"],
                                            contamination=params["contamination"],
                                            random_state=params["random_state"], n_jobs=1).fit(profile)
                    # ПРИМЕНЕНИЕ МОДЕЛИ: оценка подозрительности и сравнение с порогом.
                    score = -model.score_samples(profile)
                    flags = score > -model.offset_
                else:
                    # 4. LOF — метод локального фактора выброса.
                    # Local Outlier Factor сравнивает локальную плотность
                    # наблюдения с плотностью его ближайших соседей.
                    # Точка в менее плотной области может быть выбросом.
                    # Оценка примерно равна 1 у точек с плотностью как у соседей.
                    # Чем меньше плотность точки относительно соседей, тем выше LOF.
                    # Например, метод может выделить нетипичное измерение среди
                    # похожих по величине потребления и времени суток наблюдений.
                    model = LocalOutlierFactor(n_neighbors=params["effective_neighbors"],
                                               contamination=config.contamination, n_jobs=1)
                    # ОБУЧЕНИЕ И ПРИМЕНЕНИЕ: fit_predict строит модель соседей
                    # и возвращает -1 для выбросов, 1 для обычных наблюдений.
                    flags = model.fit_predict(features) == -1
                    # Положительная оценка LOF: большее значение означает меньшую
                    # локальную плотность относительно соседей.
                    score = -model.negative_outlier_factor_
                # Сохраняем флаги, оценки и время выполнения в отчёты.
                out["is_anomaly"] = pd.array(flags, dtype="boolean")
                out["score"] = score
                report.update(anomalies=int(flags.sum()), anomaly_rate=float(flags.mean()),
                              seconds=perf_counter() - start)
                if "label" in group:
                    # Известные метки используются после работы алгоритма только
                    # для проверки качества: точность (Precision), полнота (Recall)
                    # и гармоническое среднее этих показателей (F1).
                    known = group["label"].notna().to_numpy()
                    truth = group.loc[known, "label"].to_numpy(dtype=int)
                    report.update(labeled=len(truth), positives=int(truth.sum()))
                    if len(truth) and truth.min() != truth.max():
                        p, r, f, _ = precision_recall_fscore_support(
                            truth, flags[known], average="binary", zero_division=0)
                        report.update(precision=p, recall=r, f1=f)
            outputs.append(out)
            reports.append(report)
    results = pd.concat(outputs, ignore_index=True)
    agreement = []
    # Сравниваем наборы найденных аномалий попарно через коэффициент Жаккара:
    # размер пересечения наборов делим на размер их объединения.
    for meter_id, group in results.loc[results["status"].eq("ok")].groupby("meter_id"):
        positives = {method: set(rows.loc[rows["is_anomaly"], "record_id"])
                     for method, rows in group.groupby("algorithm")}
        for pos, first in enumerate(methods):
            for second in methods[pos + 1:]:
                a, b = positives[first], positives[second]
                agreement.append(dict(meter_id=meter_id, first=first, second=second,
                                      shared=len(a & b), union=len(a | b),
                                      jaccard=len(a & b) / len(a | b) if a | b else None))
    return Analysis(results, pd.DataFrame(reports), quality, cleaned, pd.DataFrame(agreement))
