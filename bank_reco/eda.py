import argparse

import numpy as np

from bank_reco.data import (
    CACHE_DEFAULT, DATA_DEFAULT, PRODUCT_COLUMNS, link_months, metadata,
    prepare_snapshots, previous_month, read_month, write_json,
)


def describe(snapshots):
    source = metadata(snapshots)
    months = []
    seen = set()
    owned = np.zeros(len(PRODUCT_COLUMNS), dtype="int64")
    known = np.zeros_like(owned)
    acquired = np.zeros_like(owned)
    activity = {
        group: {"group": group, "pairs": 0, "acquiring_clients": 0}
        for group in ("active", "inactive", "unknown")
    }

    previous = None
    for month, date in source["dates"].items():
        frame = read_month(snapshots, month)
        products = frame[PRODUCT_COLUMNS].to_numpy(dtype="int8")
        owned += (products == 1).sum(axis=0)
        known += (products >= 0).sum(axis=0)
        clients = set(frame.index)
        info = {
            "month": month,
            "date": date,
            "rows": len(frame),
            "clients": len(clients),
            "first_seen_clients": len(clients - seen),
            "active_clients": int(frame["ind_actividad_cliente"].eq(1).sum()),
            "known_activity_clients": int(frame["ind_actividad_cliente"].notna().sum()),
            "adjacent_clients": None,
            "complete_pairs": None,
            "acquiring_clients": None,
            "acquisitions": None,
        }
        seen.update(clients)

        if months and months[-1]["month"] == previous_month(month):
            ids, _, labels, adjacent_count = link_months(previous, frame)
            buyers = labels.any(axis=1)
            acquired += labels.sum(axis=0)
            origin_activity = previous.loc[ids, "ind_actividad_cliente"]
            for group, mask in (
                ("active", origin_activity.eq(1)),
                ("inactive", origin_activity.eq(0)),
                ("unknown", origin_activity.isna()),
            ):
                activity[group]["pairs"] += int(mask.sum())
                activity[group]["acquiring_clients"] += int(buyers[mask.to_numpy()].sum())
            info.update(
                adjacent_clients=adjacent_count,
                complete_pairs=len(ids),
                acquiring_clients=int(buyers.sum()),
                acquisitions=int(labels.sum()),
            )

        months.append(info)
        previous = frame

    return {
        "sha256": source["sha256"],
        "rows": sum(month["rows"] for month in months),
        "clients": len(seen),
        "months": months,
        "fields": source["fields"],
        "products": [
            {"product": product, "owned": int(count), "known": int(valid), "acquired": int(new)}
            for product, count, valid, new in zip(PRODUCT_COLUMNS, owned, known, acquired)
        ],
        "activity": list(activity.values()),
    }


def main():
    parser = argparse.ArgumentParser(description="Собрать агрегаты для анализа данных")
    parser.add_argument("--data", default=DATA_DEFAULT, help="Путь к исходному CSV")
    parser.add_argument("--cache-dir", default=CACHE_DEFAULT, help="Каталог кеша срезов")
    parser.add_argument("--output", default="reports/eda.json", help="Путь к отчёту")
    args = parser.parse_args()
    snapshots = prepare_snapshots(args.data, args.cache_dir)
    write_json(args.output, describe(snapshots))
    print(f"Агрегаты сохранены в {args.output}")


if __name__ == "__main__":
    main()
