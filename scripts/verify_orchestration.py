import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path
from urllib.request import urlopen

import mlflow
from mlflow.tracking import MlflowClient

PROJECT = Path(__file__).resolve().parents[1]
COMPOSE = ["docker", "compose", "-f", "compose.airflow.yaml"]
DAG = "bank_reco_release"
DATES = (
    ("normal", "2026-01-02T00:00:00Z"),
    ("blocked", "2026-01-03T00:00:00Z"),
    ("repeat", "2026-01-04T00:00:00Z"),
)
ENV = os.environ | {"MLFLOW_DISABLE_AGENT_HINT": "1", "PYTHONUTF8": "1"}
if hasattr(os, "getuid"):
    ENV.setdefault("AIRFLOW_UID", str(os.getuid()))
CHILD = ["run", "--rm", "-T", "airflow"]
EXPERIMENT = "bank-reco-university-eval"
REGISTRY = "bank-reco-university-catboost"


def cmd(arguments, log, output, *, check=True):
    log_path = output / f"{log}.log"
    print(f"Проверка {log}.", flush=True)
    with log_path.open("wb") as stream:
        result = subprocess.run(
            COMPOSE + arguments, cwd=PROJECT, env=ENV, stdout=stream, stderr=subprocess.STDOUT,
        )
    if check and result.returncode:
        raise subprocess.CalledProcessError(result.returncode, result.args)
    return result.returncode, log_path.read_text(encoding="utf-8", errors="replace")


def json_output(output):
    for line_index, line in enumerate(output.splitlines()):
        if line.startswith("[") or line.startswith("{"):
            try:
                return json.JSONDecoder().raw_decode("\n".join(output.splitlines()[line_index:]))[0]
            except json.JSONDecodeError:
                continue
    raise ValueError(f"В ответе Airflow нет JSON. {output[-1800:]}")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(output, name, value):
    (output / name).write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8",
    )


def run_dag(name, logical_date, output):
    arguments = CHILD + ["dags", "test", DAG, logical_date]
    if name == "blocked":
        arguments += ["-c", '{"scenario":"blocked"}']
    status, _ = cmd(arguments, name, output, check=False)
    _, raw = cmd(CHILD + ["tasks", "states-for-dag-run", DAG, logical_date, "-o", "json"], name + "-states", output)
    metadata = json_output(raw)
    states = {task["task_id"]: task["state"] for task in metadata}
    expected = {
        "prepare": "success",
        "evaluate": "success",
        "validate": "failed" if name == "blocked" else "success",
        "publish": "upstream_failed" if name == "blocked" else "success",
    }
    assert states == expected, states
    _, raw = cmd(CHILD + ["dags", "list-runs", DAG, "-o", "json"], name + "-runs", output)
    current, = [
        item for item in json_output(raw)
        if item["logical_date"] and datetime.fromisoformat(item["logical_date"]) == datetime.fromisoformat(logical_date)
    ]
    assert current["state"] == ("failed" if name == "blocked" else "success"), current
    run_id = current["run_id"]
    key = hashlib.sha256(run_id.encode("utf-8")).hexdigest()[:16]
    directory = PROJECT / "runtime/airflow" / key
    gate = read(directory / "gate.json")
    evaluation = read(directory / "evaluation.json")
    expected_pass = name != "blocked"
    assert gate["passed"] == expected_pass
    assert gate["evaluation_sha256"] == digest(directory / "evaluation.json")
    assert gate["checks"]["minimum_map7"] == expected_pass
    assert (directory / "release.json").is_file() == expected_pass
    return {
        "scenario": name,
        "logical_date": logical_date,
        "run_id": run_id,
        "dag_test_exit_code": status,
        "state": current["state"],
        "tasks": states,
        "task_times": {
            task["task_id"]: [task["start_date"], task["end_date"]]
            for task in metadata
        },
        "gate": gate,
        "tracking": evaluation["tracking"],
    }, directory


def tracked_evidence(client, normal_dir, blocked_dir, release, output):
    experiment = client.get_experiment_by_name(EXPERIMENT)
    runs = []
    with tempfile.TemporaryDirectory(dir=output) as destination:
        for directory in (normal_dir, blocked_dir):
            report = read(directory / "evaluation.json")
            for role in ("baseline", "candidate"):
                identity = report["tracking"][role + "_run_id"]
                run = client.get_run(identity)
                assert run.info.status == "FINISHED"
                keys = ["role", "model_version", "git_commit", "source_sha256", "preprocessing_version",
                        "eval_version", "eval_sha256", "negative_control"]
                tags = {key: run.data.tags[key] for key in keys}
                assert tags["git_commit"] == release["git_commit"]
                assert tags["source_sha256"] == release["source_sha256"]
                assert tags["eval_sha256"] == report["eval_sha256"]
                assert run.data.metrics == report["metrics"][role]
                names = ["eval/cases.jsonl", "eval/evaluation.json", "eval/prepared.json",
                         "input/baseline.json" if role == "baseline" else "input/model.bin"]
                checksums = {}
                for artifact in names:
                    local = Path(client.download_artifacts(identity, artifact, destination))
                    checksums[artifact] = digest(local)
                    if artifact.endswith("/cases.jsonl"):
                        assert checksums[artifact] == report["eval_sha256"]
                    if artifact.endswith("/model.bin"):
                        assert checksums[artifact] == report["model_sha256"]
                    if artifact.endswith("/baseline.json"):
                        assert checksums[artifact] == report["baseline_sha256"]
                    if artifact.endswith("/evaluation.json"):
                        assert read(local) == {key: value for key, value in report.items() if key != "tracking"}
                runs.append({
                    "run_id": identity,
                    "run_name": run.info.run_name,
                    "status": run.info.status,
                    "tags": tags,
                    "parameters": run.data.params,
                    "metrics": run.data.metrics,
                    "artifact_sha256": checksums,
                })

    version_id = release["registry_uri"].rsplit("/", 1)[-1]
    registered = client.get_model_version(REGISTRY, version_id)
    assert registered.status == "READY" and registered.run_id == release["candidate_run_id"]
    model = mlflow.catboost.load_model(release["registry_uri"])
    assert model.get_metadata()["version"] == release["model_version"]
    service_path = PROJECT / "reports" / "api_smoke.json"
    service_report = read(service_path)
    service_log = next(
        row["log"] for row in service_report["requests"]
        if row["log"]["route"] == "/predict" and row["log"]["status"] == 200
    )
    assert service_log["model_version"] == release["model_version"]
    client.log_artifact(registered.run_id, str(service_path), "service")
    with tempfile.TemporaryDirectory(dir=output) as destination:
        filename = "service/api_smoke.json"
        downloaded = Path(client.download_artifacts(registered.run_id, filename, destination))
        assert downloaded.read_bytes() == service_path.read_bytes()
        service_log_reference = {
            "artifact_path": filename,
            "sha256": digest(downloaded),
            "request_id": service_log["request_id"],
            "model_version": service_log["model_version"],
        }
    return {
        "experiment": experiment.name,
        "mlflow_version": mlflow.__version__,
        "runs": runs,
        "registry": {
            "uri": release["registry_uri"],
            "name": REGISTRY,
            "version": version_id,
            "status": registered.status,
            "run_id": registered.run_id,
            "loaded_model_version": model.get_metadata()["version"],
        },
        "service_log": service_log_reference,
    }


def main():
    parser = argparse.ArgumentParser(description="Сохранить проверяемые результаты Airflow и MLflow.")
    parser.add_argument("--output", type=Path, default=PROJECT / "runtime/evidence")
    parser.add_argument("--code-commit", default="HEAD")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    git = ["git", "-C", str(PROJECT)]
    commit = subprocess.check_output(git + ["rev-parse", "--verify", f"{args.code_commit}^{{commit}}"], text=True).strip()
    sources = ["bank_reco", "pipeline", "dags", "eval", "models", "requirements-pipeline.txt",
               "requirements-checks.txt", "requirements-api.txt"]
    subprocess.run(git + ["diff", "--exit-code", commit, "--", *sources], check=True)
    if subprocess.check_output(git + ["ls-files", "--others", "--exclude-standard", "--", *sources], text=True):
        raise ValueError("Сначала сохраните в Git исходники и входы проверяемого эксперимента.")
    ENV["BANK_RECO_CODE_COMMIT"] = commit
    cmd(["up", "-d", "--build", "--wait", "mlflow"], "start", output)
    _, binding = cmd(["port", "mlflow", "5000"], "binding", output)
    host, = re.findall(r"^127\.0\.0\.1:\d+$", binding, flags=re.MULTILINE)
    uri = f"http://{host}"
    with urlopen(uri + "/health", timeout=5) as response:
        assert response.status == 200
    cmd(CHILD + ["db", "migrate"], "migration", output)
    _, version_info = cmd(CHILD + ["version"], "version", output)
    version_text, = re.findall(r"^\d+\.\d+\.\d+\s*$", version_info, flags=re.MULTILINE)

    normal, normal_dir = run_dag(*DATES[0], output)
    release = read(normal_dir / "release.json")
    release_dir = PROJECT / "runtime/releases" / release["release_id"]
    released_model = digest(release_dir / "model.bin")
    manifest_hash = digest(release_dir / "manifest.json")
    assert released_model == release["model_sha256"]
    assert release["git_commit"] == ENV["BANK_RECO_CODE_COMMIT"]
    save(output, "university_release.json", release)
    print(f"Первый выпуск {release['release_id']} проверен. Продолжаю проверку блокировки и повтора.", flush=True)
    released_ids = {item.name for item in release_dir.parent.iterdir() if item.is_dir()}
    mlflow.set_tracking_uri(uri)
    client = MlflowClient()
    version_count = len(client.search_model_versions(f"name = '{REGISTRY}'"))
    assert version_count >= 1

    blocked, blocked_dir = run_dag(*DATES[1], output)
    assert blocked["gate"]["eval_sha256"] == normal["gate"]["eval_sha256"]
    assert {item.name for item in release_dir.parent.iterdir() if item.is_dir()} == released_ids
    assert len(client.search_model_versions(f"name = '{REGISTRY}'")) == version_count

    repeat, repeat_dir = run_dag(*DATES[2], output)
    assert read(repeat_dir / "release.json") == release
    assert repeat["tracking"] == normal["tracking"]
    assert digest(release_dir / "model.bin") == released_model
    assert digest(release_dir / "manifest.json") == manifest_hash
    assert len(client.search_model_versions(f"name = '{REGISTRY}'")) == version_count
    tracking = tracked_evidence(client, normal_dir, blocked_dir, release, output)
    save(output, "university_airflow.json", {
        "airflow_version": version_text.strip(),
        "dag_id": DAG,
        "git_commit": release["git_commit"],
        "dependencies": [["prepare", "evaluate"], ["evaluate", "validate"], ["validate", "publish"]],
        "runs": [normal, blocked, repeat],
        "release_id": release["release_id"],
        "release_model_sha256": released_model,
        "release_manifest_sha256": manifest_hash,
        "registry_versions_after_first_publish": version_count,
        "registry_versions_after_block_and_repeat": version_count,
        "same_release_on_repeat": True,
    })
    save(output, "university_mlflow.json", tracking)
    save(output, "university_release.json", release)
    print(f"Доказательства готовы. Выпуск {release['release_id']} ({release['registry_uri']}).", flush=True)


if __name__ == "__main__":
    main()
