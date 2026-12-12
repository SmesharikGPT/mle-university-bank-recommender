import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from bank_reco.data import (
    CACHE_DEFAULT, DATA_DEFAULT, adjacent_targets, link_months, metadata,
    prepare_snapshots, previous_month, read_month, write_json,
)
from bank_reco.features import (
    MISSING_CATEGORY, PRODUCTS, PROFILE_CATEGORICAL, clean_category, prepare_features,
)
from bank_reco.model import ProductModel, rank_products


SEED = 42
TOP_K = 7
MONTHLY_LIMIT = 8_000
SEGMENT_PRIOR = 50
BATCH_SIZE = 25_000
MODEL_PARAMS = {
    "iterations": 70,
    "depth": 5,
    "learning_rate": 0.18,
    "border_count": 32,
    "one_hot_max_size": 255,
    "loss_function": "MultiClass",
    "random_seed": SEED,
    "thread_count": 6,
    "allow_writing_files": False,
    "verbose": 20,
}


class Popularity:
    def __init__(self, global_counts, segment_counts=None):
        self.global_prob = global_counts / global_counts.sum()
        self.by_segment = {
            segment: (counts + SEGMENT_PRIOR * self.global_prob) / (counts.sum() + SEGMENT_PRIOR)
            for segment, counts in (segment_counts or {}).items()
            if segment != MISSING_CATEGORY
        }

    def score(self, frame):
        scores = np.broadcast_to(self.global_prob, (len(frame), len(PRODUCTS))).copy()
        if self.by_segment:
            segments = clean_category(frame["segmento"]).to_numpy()
            for segment, probabilities in self.by_segment.items():
                scores[segments == segment] = probabilities
        return scores


def collect_training(snapshots, months):
    frames = []
    classes = []
    global_counts = np.zeros(len(PRODUCTS), dtype="int64")
    segment_counts = {}
    rng = np.random.default_rng(SEED)
    last_month = None
    for month in months:
        if last_month != previous_month(month):
            previous = read_month(snapshots, previous_month(month))
        current = read_month(snapshots, month)
        ids, _, labels, _ = link_months(previous, current)
        global_counts += labels.sum(axis=0)

        buyers = labels.any(axis=1)
        profile = previous.loc[ids[buyers]]
        buyer_labels = labels[buyers]
        segments = clean_category(profile["segmento"]).to_numpy()
        for segment in np.unique(segments):
            counts = buyer_labels[segments == segment].sum(axis=0)
            segment_counts[segment] = segment_counts.get(segment, 0) + counts

        positions, products = np.nonzero(buyer_labels)
        if len(positions) > MONTHLY_LIMIT:
            sample = np.sort(rng.choice(len(positions), size=MONTHLY_LIMIT, replace=False))
            positions, products = positions[sample], products[sample]
        frames.append(prepare_features(profile.iloc[positions]))
        classes.append(products)
        print(f"{month}: {labels.sum():,} покупок, {len(products):,} примеров для CatBoost", flush=True)
        previous = current
        last_month = month

    if not frames or global_counts.sum() == 0:
        raise ValueError("Для обучения нужны месяцы с покупками")
    return pd.concat(frames, ignore_index=True), np.concatenate(classes), global_counts, segment_counts


def _fit_estimators(snapshots, months, source_hash):
    features, classes, global_counts, segment_counts = collect_training(snapshots, months)
    version = f"catboost-{months[-1]}-{source_hash[:12]}-v2"
    print(f"Обучение CatBoost: {len(classes):,} строк по {months[-1]}", flush=True)
    estimator = CatBoostClassifier(
        **MODEL_PARAMS,
        metadata={"version": version, "fit_end": months[-1]},
    )
    estimator.fit(features, classes, cat_features=list(PROFILE_CATEGORICAL))
    return {
        "global": Popularity(global_counts),
        "segment": Popularity(global_counts, segment_counts),
        "model": ProductModel(estimator),
    }, len(classes)


class RankingMetrics:
    def __init__(self):
        self.ap_sum = 0.0
        self.recall_sum = 0.0
        self.hits = 0
        self.recommended = set()
        self.product_hits = np.zeros(len(PRODUCTS), dtype="int64")

    def add(self, ranked, labels):
        safe_ranked = np.maximum(ranked, 0)
        matches = np.take_along_axis(labels, safe_ranked, axis=1) & (ranked >= 0)
        cumulative = np.cumsum(matches, axis=1)
        positive_count = labels.sum(axis=1)
        denominators = np.maximum(positive_count, 1)
        precision = cumulative / np.arange(1, TOP_K + 1)
        average_precision = np.sum(precision * matches, axis=1) / np.minimum(denominators, TOP_K)
        self.ap_sum += float(average_precision.sum())
        self.recall_sum += float((matches.sum(axis=1) / denominators).sum())
        self.hits += int(matches.any(axis=1).sum())
        self.recommended.update(np.unique(ranked[ranked >= 0]).tolist())
        self.product_hits += np.bincount(ranked[matches], minlength=len(PRODUCTS))

    def finish(self, labels, adjacent_count):
        clients = len(labels)
        buyers = int(labels.any(axis=1).sum())
        totals = labels.sum(axis=0)
        return {
            "map7": self.ap_sum / buyers if buyers else 0.0,
            "map7_all": self.ap_sum / clients if clients else 0.0,
            "recall7": self.recall_sum / buyers if buyers else 0.0,
            "hit_rate7": self.hits / buyers if buyers else 0.0,
            "coverage7": len(self.recommended) / len(PRODUCTS),
            "clients": clients,
            "adjacent_clients": adjacent_count,
            "buyers": buyers,
            "buy_rate": buyers / clients if clients else 0.0,
            "per_product": [
                {
                    "product": product,
                    "acquired": int(count),
                    "hits": int(hits),
                    "recall7": float(hits / count) if count else None,
                }
                for product, count, hits in zip(PRODUCTS, totals, self.product_hits)
            ],
        }


def _evaluate(estimators, snapshots, target_month):
    previous = read_month(snapshots, previous_month(target_month))
    current = read_month(snapshots, target_month)
    ids, eligible, labels, adjacent_count = link_months(previous, current)
    if not labels.any():
        raise ValueError(f"В месяце {target_month} нет покупок на полных парах")
    print(f"Оценка {target_month}: {len(ids):,} клиентов", flush=True)

    metrics = {name: RankingMetrics() for name in estimators}
    for start in range(0, len(ids), BATCH_SIZE):
        batch = slice(start, start + BATCH_SIZE)
        frame = previous.loc[ids[batch]]
        for name, model in estimators.items():
            ranked = rank_products(model.score(frame), eligible[batch], TOP_K)
            metrics[name].add(ranked, labels[batch])

    return {name: metric.finish(labels, adjacent_count) for name, metric in metrics.items()}


def evaluate_model(model, snapshots, target_month):
    return _evaluate({"model": model}, snapshots, target_month)["model"]


def _log_mlflow(tracking_uri, report, output_path, report_path, eda_path=None):
    import mlflow

    if eda_path is not None:
        eda_report = json.loads(Path(eda_path).read_text(encoding="utf-8"))
        if eda_report["sha256"] != report["sha256"]:
            raise ValueError("EDA и обучение выполнены по разным CSV")

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("bank-product-recommender")
    with mlflow.start_run(run_name=report["version"]) as run:
        mlflow.log_params({
            **MODEL_PARAMS,
            "monthly_limit": MONTHLY_LIMIT,
            "segment_prior": SEGMENT_PRIOR,
            "top_k": TOP_K,
            "fit_end": report["fit_end"],
            "validation_month": report["validation_month"],
            "test_month": report["test_month"],
            "validation_train_rows": report["parameters"]["validation_train_rows"],
            "final_train_rows": report["parameters"]["final_train_rows"],
            "data_sha256": report["sha256"],
        })
        for split in ("validation", "test"):
            for method, metrics in report[split].items():
                mlflow.log_metrics({
                    f"{split}.{method}.{name}": value
                    for name, value in metrics.items()
                    if isinstance(value, (int, float))
                })
        mlflow.log_artifact(str(output_path), artifact_path="model")
        mlflow.log_artifact(str(report_path), artifact_path="reports")
        if eda_path is not None:
            mlflow.log_artifact(str(eda_path), artifact_path="reports")
    print(f"Эксперимент записан в MLflow: {run.info.run_id}")


def run(snapshots, validation_month, test_month, output_path, report_path, tracking_uri=None, *, eda_path=None):
    source = metadata(snapshots)
    months = adjacent_targets(source["dates"])
    if validation_month not in months or test_month not in months or validation_month >= test_month:
        raise ValueError("Укажите валидационный и более поздний тестовый месяц с предыдущими срезами")

    validation_train = [month for month in months if month < validation_month]
    test_train = [month for month in months if month < test_month]
    estimators, validation_rows = _fit_estimators(snapshots, validation_train, source["sha256"])
    validation = _evaluate(estimators, snapshots, validation_month)

    estimators, final_rows = _fit_estimators(snapshots, test_train, source["sha256"])
    test = _evaluate(estimators, snapshots, test_month)
    final_model = estimators["model"]

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    final_model.estimator.save_model(str(output_path), format="cbm")
    report = {
        "sha256": source["sha256"],
        "version": final_model.version,
        "fit_end": final_model.fit_end,
        "validation_month": validation_month,
        "test_month": test_month,
        "parameters": {
            "seed": SEED,
            "top_k": TOP_K,
            "monthly_limit": MONTHLY_LIMIT,
            "segment_prior": SEGMENT_PRIOR,
            "validation_train_months": validation_train,
            "final_train_months": test_train,
            "validation_train_rows": validation_rows,
            "final_train_rows": final_rows,
            "catboost": MODEL_PARAMS,
        },
        "validation": validation,
        "test": test,
    }
    write_json(report_path, report)
    if tracking_uri:
        _log_mlflow(tracking_uri, report, output_path, report_path, eda_path)
    return report


def main():
    parser = argparse.ArgumentParser(description="Сравнить методы и сохранить модель рекомендаций")
    parser.add_argument("--data", default=DATA_DEFAULT, help="Путь к исходному CSV")
    parser.add_argument("--cache-dir", default=CACHE_DEFAULT, help="Каталог кеша срезов")
    parser.add_argument("--validation-month", default="2016-04", help="Месяц валидации")
    parser.add_argument("--test-month", default="2016-05", help="Месяц итоговой оценки")
    parser.add_argument("--output", default="models/model.bin", help="Путь к модели")
    parser.add_argument("--report", default="reports/metrics.json", help="Путь к отчёту")
    parser.add_argument("--tracking-uri", help="Адрес сервера MLflow")
    parser.add_argument("--eda-report", type=Path, help="Сохранить отчёт EDA в MLflow")
    args = parser.parse_args()
    if args.eda_report and not args.tracking_uri:
        parser.error("--eda-report используется вместе с --tracking-uri")
    snapshots = prepare_snapshots(args.data, args.cache_dir)
    result = run(
        snapshots, args.validation_month, args.test_month, args.output, args.report, args.tracking_uri,
        eda_path=args.eda_report,
    )
    print(f"Модель {result['version']} сохранена в {args.output}")
    for split in ("validation", "test"):
        for name, values in result[split].items():
            print(f"{split} {name}: MAP@7 = {values['map7']:.5f}")


if __name__ == "__main__":
    main()
