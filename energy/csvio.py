from io import StringIO

import pandas as pd


# Читаем загруженный CSV-файл и проверяем его структуру.
def read_csv(raw, separator=None):
    # Пробуем две поддерживаемые кодировки файла.
    for encoding in ("utf-8-sig", "cp1251"):
        try:
            contents = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError("Поддерживаются кодировки UTF-8 и Windows-1251.")
    # Отбрасываем бинарные и неподдерживаемые файлы.
    if "\x00" in contents:
        raise ValueError("Файл содержит бинарные данные или неподдерживаемую кодировку.")
    try:
        # Преобразуем текст CSV в таблицу Pandas.
        frame = pd.read_csv(StringIO(contents), sep=separator, engine="python",
                            dtype="string", keep_default_na=False, nrows=100_001)
    except (pd.errors.ParserError, ValueError, TypeError) as exc:
        raise ValueError("Не удалось прочитать CSV. Проверьте разделитель и структуру файла.") from exc
    # Проверяем количество полей, строк и столбцов.
    if not isinstance(frame.index, pd.RangeIndex):
        raise ValueError("В строках CSV больше полей, чем в заголовке.")
    if frame.empty or len(frame.columns) < 2 or len(frame) > 100_000:
        raise ValueError("CSV должен содержать от 1 до 100 000 строк и не менее двух столбцов.")
    return frame


# Преобразуем таблицу результатов в CSV для скачивания.
def csv_bytes(frame):
    return frame.to_csv(index=False).encode("utf-8-sig")
