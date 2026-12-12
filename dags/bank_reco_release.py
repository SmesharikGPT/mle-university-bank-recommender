import hashlib
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from airflow.sdk import dag, get_current_context, task

PROJECT = Path(__file__).resolve().parents[1]
PIPELINE_PYTHON = "/home/airflow/pipeline-venv/bin/python"


def run_stage(stage: str) -> None:
    context = get_current_context()
    run = context["dag_run"]
    scenario = (run.conf or {}).get("scenario", "normal")
    if scenario not in ("normal", "blocked"):
        raise ValueError("Укажите сценарий normal или blocked.")

    run_key = hashlib.sha256(context["run_id"].encode("utf-8")).hexdigest()[:16]
    work_dir = PROJECT / "runtime" / "airflow" / run_key
    command = [PIPELINE_PYTHON, "-m", "pipeline", stage, "--work-dir", str(work_dir)]
    if stage == "prepare" and scenario == "blocked":
        command.append("--negative-control")
    if stage in ("evaluate", "publish"):
        command.extend(["--tracking-uri", os.environ["MLFLOW_TRACKING_URI"]])
    subprocess.run(command, cwd=PROJECT, check=True)


@dag(
    dag_id="bank_reco_release",
    description="Проверка и выпуск версии банковских рекомендаций",
    schedule=None,
    start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
    catchup=False,
    max_active_runs=1,
)
def release_workflow():
    @task
    def prepare():
        run_stage("prepare")

    @task
    def evaluate():
        run_stage("evaluate")

    @task
    def validate():
        run_stage("validate")

    @task
    def publish():
        run_stage("publish")

    prepare() >> evaluate() >> validate() >> publish()


release_workflow()
