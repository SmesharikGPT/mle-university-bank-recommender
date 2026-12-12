import json
import os
import platform
import shutil
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.measure_quality import save_report

from pipeline.prepare import fingerprint, prepared_inputs, sha256
from pipeline.validate import validate_report

EXPERIMENT = "bank-reco-university-eval"
REGISTRY = "bank-reco-university-catboost"


def read_evaluation(work_dir: Path) -> tuple[dict, dict, dict[str, Path]]:
    manifest, inputs = prepared_inputs(work_dir)
    report = json.loads((work_dir / "evaluation.json").read_text(encoding="utf-8"))
    hashes = {
        "cases": report["eval_sha256"],
        "baseline": report["baseline_sha256"],
        "model": report["model_sha256"],
    }
    if report["prepared_id"] != manifest["prepared_id"] or hashes != manifest["inputs_sha256"]:
        raise ValueError("Отчёт оценки не соответствует подготовленным входам.")
    if report["negative_control"] != manifest["negative_control"]:
        raise ValueError("Сценарий оценки не совпадает с подготовленным.")
    return report, manifest, inputs


def record_evaluation(uri: str, report: dict, manifest: dict, inputs: dict[str, Path]) -> dict:
    import mlflow
    import mlflow.catboost
    from mlflow.tracking import MlflowClient

    from bank_reco.model import load_model

    mlflow.set_tracking_uri(uri)
    experiment = mlflow.set_experiment(EXPERIMENT)
    client = MlflowClient()
    tags = {
        "prepared_id": manifest["prepared_id"],
        "git_commit": manifest["git_commit"] or "unknown",
        "source_sha256": manifest["source_sha256"],
        "preprocessing_version": manifest["preprocessing_version"],
        "eval_version": report["eval_version"],
        "eval_sha256": report["eval_sha256"],
        "negative_control": str(report["negative_control"]).lower(),
    }
    model_versions = {"baseline": report["baseline_version"], "candidate": report["model_version"]}
    tracked = {"experiment": EXPERIMENT}
    for role, model_version in model_versions.items():
        metrics = report["metrics"][role]
        query = f"tags.prepared_id = '{manifest['prepared_id']}' and tags.role = '{role}'"
        found = client.search_runs([experiment.experiment_id], filter_string=query, max_results=20)
        previous = next((run for run in found if run.info.status == "FINISHED"), None)
        if previous is not None:
            if previous.data.metrics != metrics:
                raise ValueError(f"В MLflow найден прогон {role} с другими метриками тех же входов.")
            tracked[f"{role}_run_id"] = previous.info.run_id
            continue

        model = load_model(inputs["model"]) if role == "candidate" else None
        environment = {name: version(name) for name in ("catboost", "numpy", "pandas", "mlflow")}
        with mlflow.start_run(
            run_name=f"{role}-{model_version}",
            tags={**tags, "role": role, "model_version": model_version},
        ) as run:
            mlflow.log_params({
                "model_version": model_version,
                "python": platform.python_version(),
                "command": "python -m pipeline evaluate",
                "algorithm": "CatBoost" if model else "общая популярность",
                "artifact_sha256": report["model_sha256" if model else "baseline_sha256"],
                **environment,
            })
            if model:
                mlflow.log_params({
                    "fit_end": model.fit_end,
                    **{f"catboost.{key}": val for key, val in model.estimator.get_all_params().items()},
                })
            else:
                baseline = json.loads(inputs["baseline"].read_text(encoding="utf-8"))
                mlflow.log_params({
                    key: baseline[key] for key in ("data_sha256", "target_from", "target_through")
                })
            mlflow.log_metrics(metrics)
            mlflow.log_dict(report, "eval/evaluation.json")
            mlflow.log_dict(manifest, "eval/prepared.json")
            mlflow.log_artifact(str(inputs["cases"]), "eval")
            mlflow.log_artifact(str(inputs["model" if model else "baseline"]), "input")
            if model and not report["negative_control"]:
                info = mlflow.catboost.log_model(
                    model.estimator,
                    name="catboost",
                    pip_requirements=[f"{name}=={environment[name]}" for name in ("catboost", "numpy", "pandas")],
                    metadata={"model_version": model_version, "artifact_sha256": report["model_sha256"]},
                )
                mlflow.set_tag("model_uri", info.model_uri)
            tracked[f"{role}_run_id"] = run.info.run_id
    return tracked


def register_candidate(uri: str, tracking: dict, release_id: str, report: dict):
    import mlflow
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(uri)
    client = MlflowClient()
    candidate = client.get_run(tracking["candidate_run_id"])
    if (
        candidate.info.status != "FINISHED"
        or candidate.data.tags.get("prepared_id") != report["prepared_id"]
        or candidate.data.tags.get("role") != "candidate"
        or candidate.data.params.get("artifact_sha256") != report["model_sha256"]
        or candidate.data.metrics != report["metrics"]["candidate"]
        or not candidate.data.tags.get("model_uri")
    ):
        raise ValueError("Прогон кандидата в MLflow не совпадает с проверенным отчётом.")

    versions = client.search_model_versions(f"name = '{REGISTRY}'")
    existing = next((item for item in versions if item.tags.get("release_id") == release_id), None)
    if existing is not None:
        if existing.run_id != candidate.info.run_id or existing.status != "READY":
            raise ValueError("Версия Registry не совпала с проверенным прогоном.")
        return existing
    return mlflow.register_model(
        candidate.data.tags["model_uri"], REGISTRY, await_registration_for=30,
        tags={"release_id": release_id, "eval_sha256": report["eval_sha256"], "quality_gate": "passed"},
    )


def publish(work_dir: Path, releases: Path, uri: str) -> dict:
    report, manifest, inputs = read_evaluation(work_dir)
    gate = json.loads((work_dir / "gate.json").read_text(encoding="utf-8"))
    evaluation_sha = sha256(work_dir / "evaluation.json")
    expected_gate = validate_report(report)
    if (
        not expected_gate["passed"] or report["negative_control"]
        or gate != {**expected_gate, "evaluation_sha256": evaluation_sha}
    ):
        raise ValueError("Выпуск заблокирован решением проверки качества.")
    tracking = report.get("tracking")
    if not tracking:
        raise ValueError("Для выпуска выполните этап evaluate с адресом MLflow.")

    release_id = fingerprint({
        "prepared_id": manifest["prepared_id"],
        "threshold": gate["threshold"],
    })[:20]
    target = releases / release_id
    release = {
        "release_id": release_id,
        "model_version": report["model_version"],
        "model_sha256": report["model_sha256"],
        "eval_sha256": report["eval_sha256"],
        "git_commit": manifest["git_commit"],
        "source_sha256": manifest["source_sha256"],
        "preprocessing_version": manifest["preprocessing_version"],
        "map7": report["metrics"]["candidate"]["map7"],
        "threshold": gate["threshold"],
        **tracking,
    }
    registry = register_candidate(uri, tracking, release_id, report)
    if registry.status != "READY" or registry.run_id != tracking["candidate_run_id"]:
        raise ValueError("Registry не подтвердил готовность версии для прогона кандидата.")
    release["registry_uri"] = f"models:/{REGISTRY}/{registry.version}"

    releases.mkdir(parents=True, exist_ok=True)
    if target.exists():
        previous = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
        if previous != release or sha256(target / "model.bin") != report["model_sha256"]:
            raise ValueError("У существующего выпуска другой манифест или бинарный файл.")
    else:
        with TemporaryDirectory(prefix="release-", dir=releases) as directory:
            staging = Path(directory) / "new"
            staging.mkdir()
            model_path = staging / "model.bin"
            shutil.copyfile(inputs["model"], model_path)
            model_path.chmod(0o644)
            save_report(release, staging / "manifest.json")
            os.rename(staging, target)
    save_report(release, work_dir / "release.json")
    return release
