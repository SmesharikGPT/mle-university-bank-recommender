import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

import pandas as pd

from bank_reco.features import (
    PRODUCTS, PROFILE_CATEGORICAL, PROFILE_NUMERIC, clean_category, clean_numeric,
)


DATA_DEFAULT = Path("data/train_ver2.csv")
CACHE_DEFAULT = Path("work/snapshots")
CACHE_VERSION = 2
CUSTOMER = "ncodpers"
DATE = "fecha_dato"
PRODUCT_COLUMNS = list(PRODUCTS)


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _read_month_shards(shards):
    snapshot = pd.concat([pd.read_pickle(shard) for shard in shards], ignore_index=True)
    if snapshot[CUSTOMER].duplicated().any():
        raise ValueError("В исходных данных повторяется ключ «месяц, клиент»")
    for column in PROFILE_CATEGORICAL:
        snapshot[column] = snapshot[column].astype("category")
    return snapshot.set_index(CUSTOMER).sort_index()


def parse_product_flags(values):
    """Преобразовать 0 и 1, сохранив пропуски отдельно от статусов продукта."""
    normalized = values.astype("string").str.strip()
    normalized = normalized.mask(normalized.eq(""))
    numeric = pd.to_numeric(normalized, errors="coerce")
    invalid = normalized.notna() & ~numeric.isin((0, 1))
    if invalid.any():
        raise ValueError(f"{values.name}: недопустимых статусов продукта — {invalid.sum()}. Ожидаются 0, 1 или пропуск.")
    return numeric.fillna(-1).astype("int8")


def _write_snapshots(path, output, digest):
    columns = pd.read_csv(path, nrows=0).columns
    expected = {DATE, CUSTOMER, *PRODUCTS, *PROFILE_NUMERIC, *PROFILE_CATEGORICAL}
    if missing := expected.difference(columns):
        raise ValueError(f"В CSV отсутствуют поля: {', '.join(sorted(missing))}")

    missing_counts = dict.fromkeys(columns, 0)
    dates = {}
    shards = {}
    for chunk_number, frame in enumerate(pd.read_csv(
        path, dtype="str", chunksize=200_000, skipinitialspace=True,
    )):
        for column, count in frame.isna().sum().items():
            missing_counts[column] += int(count)
        if not frame[DATE].str.fullmatch(r"\d{4}-\d{2}-\d{2}", na=False).all():
            raise ValueError("Некорректная дата среза")
        for date in frame[DATE].unique():
            month = str(pd.Period(date, freq="M"))
            if dates.setdefault(month, date) != date:
                raise ValueError(f"Найдено несколько дат среза за месяц {month}")

        snapshot = pd.DataFrame({
            CUSTOMER: pd.to_numeric(frame[CUSTOMER], errors="raise").astype("int64")
        })
        for column in PROFILE_NUMERIC:
            snapshot[column] = clean_numeric(frame[column], column)
        for column in PROFILE_CATEGORICAL:
            snapshot[column] = clean_category(frame[column])
        for column in PRODUCTS:
            snapshot[column] = parse_product_flags(frame[column])

        for date, part in snapshot.groupby(frame[DATE], sort=False):
            month = date[:7]
            shard = output / f"{month}.{chunk_number}.pkl"
            part.to_pickle(shard)
            shards.setdefault(month, []).append(shard)

    if not shards:
        raise ValueError("В CSV нет строк")
    for month, parts in sorted(shards.items()):
        _read_month_shards(parts).to_pickle(output / f"{month}.pkl")
        for part in parts:
            part.unlink()

    write_json(output / "metadata.json", {
        "sha256": digest,
        "dates": {month: dates[month] for month in sorted(dates)},
        "fields": [
            {"field": column, "missing_count": count}
            for column, count in missing_counts.items()
        ],
    })


def prepare_snapshots(data_path=DATA_DEFAULT, cache_dir=CACHE_DEFAULT):
    """Разбить исходный CSV на срезы и переиспользовать кеш того же файла."""
    data_path = Path(data_path)
    with data_path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    destination = cache_dir / f"v{CACHE_VERSION}-{digest}"
    if (destination / "metadata.json").is_file():
        return destination

    temporary = Path(tempfile.mkdtemp(prefix="build-", dir=cache_dir))
    try:
        _write_snapshots(data_path, temporary, digest)
        try:
            os.rename(temporary, destination)
        except OSError:
            if not (destination / "metadata.json").is_file():
                raise
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return destination


def metadata(snapshots):
    return json.loads((Path(snapshots) / "metadata.json").read_text(encoding="utf-8"))


def read_month(snapshots, month):
    if re.fullmatch(r"\d{4}-\d{2}", month) is None:
        raise ValueError("Месяц должен быть в формате ГГГГ-ММ")
    return pd.read_pickle(Path(snapshots) / f"{month}.pkl")


def previous_month(month):
    return str(pd.Period(month, freq="M") - 1)


def adjacent_targets(months):
    return [month for month in sorted(months) if previous_month(month) in months]


def link_months(previous, current):
    """Сопоставить клиентов с полными продуктовыми статусами в двух срезах."""
    shared = previous.index.intersection(current.index, sort=False)
    before = previous.loc[shared, PRODUCT_COLUMNS].to_numpy(dtype="int8")
    after = current.loc[shared, PRODUCT_COLUMNS].to_numpy(dtype="int8")
    complete = (before >= 0).all(axis=1) & (after >= 0).all(axis=1)
    eligible = before[complete] == 0
    return shared[complete], eligible, eligible & (after[complete] == 1), len(shared)
