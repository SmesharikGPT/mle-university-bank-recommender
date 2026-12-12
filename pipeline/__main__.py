import argparse
from pathlib import Path

from filelock import FileLock, Timeout

from pipeline.evaluate import evaluate_file
from pipeline.prepare import (
    DEFAULT_BASELINE, DEFAULT_CASES, DEFAULT_MODEL, ROOT, prepare, prepared_inputs, sha256,
)
from pipeline.publish import publish, read_evaluation, record_evaluation
from pipeline.validate import validate_report
from scripts.measure_quality import save_report


def evaluate(work_dir: Path, uri: str | None) -> None:
    manifest, inputs = prepared_inputs(work_dir)
    report = evaluate_file(
        inputs["cases"], inputs["model"], baseline_path=inputs["baseline"],
        negative_control=manifest["negative_control"],
    )
    report["prepared_id"] = manifest["prepared_id"]
    if uri:
        lock_path = ROOT / "runtime/.evaluation.lock"
        with FileLock(lock_path, timeout=120):
            report["tracking"] = record_evaluation(uri, report, manifest, inputs)
    save_report(report, work_dir / "evaluation.json")
    print(f"MAP@7 кандидата {report['metrics']['candidate']['map7']:.4f}.")


def validate(work_dir: Path) -> bool:
    report, _, _ = read_evaluation(work_dir)
    decision = validate_report(report)
    decision["evaluation_sha256"] = sha256(work_dir / "evaluation.json")
    save_report(decision, work_dir / "gate.json")
    print("Проверка качества пройдена." if decision["passed"] else "Проверка качества заблокировала выпуск.")
    return decision["passed"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Подготовка, оценка, проверка и выпуск модели.")
    parser.add_argument("stage", choices=("prepare", "evaluate", "validate", "publish", "run"))
    parser.add_argument("--work-dir", type=Path, default=ROOT / "runtime/university")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--negative-control", action="store_true", help="Проверить намеренно ухудшённое ранжирование.")
    parser.add_argument("--tracking-uri", help="Адрес MLflow для оценки и регистрации.")
    parser.add_argument("--releases-dir", type=Path, default=ROOT / "runtime/releases")
    parser.add_argument("--publish", action="store_true", help="Выпустить модель после всех проверок в режиме run.")
    args = parser.parse_args()
    stages = ("prepare", "evaluate", "validate") if args.stage == "run" else (args.stage,)
    if args.publish:
        if args.stage != "run":
            parser.error("--publish применяется к полной команде run.")
        stages += ("publish",)
    if "publish" in stages and not args.tracking_uri:
        parser.error("Для выпуска укажите --tracking-uri.")
    if args.negative_control and "prepare" not in stages:
        parser.error("--negative-control задаётся на этапе prepare.")

    try:
        args.work_dir.mkdir(parents=True, exist_ok=True)
        with FileLock(args.work_dir / ".pipeline.lock", timeout=120):
            for stage in stages:
                if stage == "prepare":
                    prepare(
                        args.work_dir, args.cases, args.baseline, args.model,
                        negative_control=args.negative_control,
                    )
                elif stage == "evaluate":
                    evaluate(args.work_dir, args.tracking_uri)
                elif stage == "validate":
                    if not validate(args.work_dir):
                        parser.exit(2)
                else:
                    args.releases_dir.mkdir(parents=True, exist_ok=True)
                    with FileLock(args.releases_dir / ".publish.lock", timeout=120):
                        release = publish(args.work_dir, args.releases_dir, args.tracking_uri)
                    print(f"Выпущена модель {release['release_id']} ({release['registry_uri']}).")
    except (OSError, ValueError, Timeout) as exc:
        parser.exit(1, f"Ошибка пайплайна. {exc}\n")


if __name__ == "__main__":
    main()
