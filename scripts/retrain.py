import argparse
import json
import math
import shutil
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from tempfile import NamedTemporaryFile, mkdtemp

from filelock import FileLock, Timeout

from bank_reco.data import CACHE_DEFAULT, metadata, prepare_snapshots
from bank_reco.model import load_model
from bank_reco.train import evaluate_model
from scripts.measure_quality import parse_month, save_report


def metric_value(value: str) -> float:
    try:
        metric = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Укажите число от 0 до 1.") from exc
    if not math.isfinite(metric) or not 0 <= metric <= 1:
        raise argparse.ArgumentTypeError("Укажите число от 0 до 1.")
    return metric


def check_quality(args: argparse.Namespace, version: str, fit_end: str) -> bool:
    report = json.loads(args.quality_report.read_text(encoding="utf-8"))
    if report["model_version"] != version:
        raise ValueError(f"Отчёт качества должен относиться к текущей версии {version}.")
    month = parse_month(report["month"])
    if not fit_end < month <= args.test_month:
        raise ValueError("Месяц отчёта должен быть после обучения и не позже тестового месяца.")

    buyers, rows = report["buyers"], report["rows"]
    if type(buyers) is not int or type(rows) is not int or not 0 <= buyers <= rows or not rows:
        raise ValueError("В отчёте качества указано неверное число наблюдений.")
    if buyers < args.min_buyers:
        print(f"Дообучение пропущено. В отчёте {buyers} покупателей, требуется {args.min_buyers}.")
        return False

    score = metric_value(str(report["map7"]))
    if score >= args.threshold:
        print(f"Дообучение пропущено. MAP@7 {score:.4f} выше порога или равен ему.")
        return False
    return True


def run_training(args: argparse.Namespace, run_dir: Path) -> Path:
    challenger_path = run_dir / "candidate.bin"
    command = [
        sys.executable,
        "-m", "bank_reco.train",
        "--data", str(args.data),
        "--cache-dir", str(args.cache_dir),
        "--validation-month", args.validation_month,
        "--test-month", args.test_month,
        "--output", str(challenger_path),
        "--report", str(run_dir / "training.json"),
    ]
    if args.tracking_uri:
        command.extend(["--tracking-uri", args.tracking_uri])
    subprocess.run(command, check=True)
    return challenger_path


def promote_model(candidate: Path, active_path: Path) -> None:
    # Временный файл лежит рядом с моделью, поэтому замена атомарна.
    with NamedTemporaryFile(dir=active_path.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        shutil.copy2(candidate, temporary_path)
        temporary_path.replace(active_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def retrain(args: argparse.Namespace) -> None:
    incumbent_path = args.production_model
    if not incumbent_path.exists():
        incumbent_path = args.baseline_model
    incumbent = load_model(incumbent_path)
    if args.test_month <= incumbent.fit_end:
        raise ValueError("Тестовый месяц должен быть позже месяца обучения текущей модели.")
    if args.quality_report and not check_quality(args, incumbent.version, incumbent.fit_end):
        return

    args.runs_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix=f"{args.test_month}-", dir=args.runs_dir))
    print(f"Результаты дообучения будут сохранены в {run_dir}.", flush=True)
    challenger_path = run_training(args, run_dir)
    challenger = load_model(challenger_path)
    if args.test_month <= challenger.fit_end:
        raise ValueError("Модель-кандидат обучена с использованием тестового месяца.")

    training = json.loads((run_dir / "training.json").read_text(encoding="utf-8"))
    if (
        training["version"] != challenger.version
        or training["fit_end"] != challenger.fit_end
        or training["test_month"] != args.test_month
    ):
        raise ValueError("Отчёт обучения не соответствует сохранённому кандидату или тестовому месяцу.")
    snapshots = prepare_snapshots(args.data, args.cache_dir)
    if metadata(snapshots)["sha256"] != training["sha256"]:
        raise ValueError("Исходные данные изменились во время обучения. Повторите запуск.")

    incumbent_map7 = metric_value(str(evaluate_model(incumbent, snapshots, args.test_month)["map7"]))
    challenger_map7 = metric_value(str(evaluate_model(challenger, snapshots, args.test_month)["map7"]))
    reported_map7 = metric_value(str(training["test"]["model"]["map7"]))
    if not math.isclose(challenger_map7, reported_map7, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("Значение MAP@7 сохранённого кандидата расходится с отчётом обучения.")

    gain = challenger_map7 - incumbent_map7
    passed = gain > 0 and gain >= args.min_gain

    promoted = passed and args.promote
    if promoted:
        shutil.copyfile(incumbent_path, run_dir / "previous-model.bin")
        promote_model(challenger_path, args.production_model)

    save_report(
        {
            "test_month": args.test_month,
            "current_version": incumbent.version,
            "candidate_version": challenger.version,
            "current_map7": incumbent_map7,
            "candidate_map7": challenger_map7,
            "gain": gain,
            "min_gain": args.min_gain,
            "passed": passed,
            "promoted": promoted,
        },
        run_dir / "decision.json",
    )
    print(f"MAP@7 за {args.test_month}. Текущая модель {incumbent_map7:.4f}, кандидат {challenger_map7:.4f}.")
    if promoted:
        print(f"Новая модель сохранена в {args.production_model}.")
        print(f"Перезапустите API и проверьте версию {challenger.version} в /health/ready.")
    elif passed:
        print("Кандидат прошёл проверку качества. Флаг --promote требуется для замены модели.")
    else:
        print("Кандидат не достиг требуемого улучшения MAP@7.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Дообучить модель и сравнить её с текущей версией.")
    parser.add_argument("--data", type=Path, required=True, help="CSV с обновлёнными месячными срезами.")
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DEFAULT, help="Кэш срезов.")
    parser.add_argument("--validation-month", type=parse_month, required=True, help="Месяц валидации.")
    parser.add_argument("--test-month", type=parse_month, required=True, help="Свежий тестовый месяц.")
    parser.add_argument("--tracking-uri", help="Адрес MLflow для записи экспериментов.")
    parser.add_argument("--baseline-model", type=Path, default=Path("models/model.bin"), help="Начальная модель.")
    parser.add_argument("--production-model", type=Path, default=Path("runtime/model.bin"), help="Рабочая модель.")
    parser.add_argument("--runs-dir", type=Path, default=Path("runtime/retraining"), help="Результаты запусков.")
    parser.add_argument("--quality-report", type=Path, help="Отчёт с фактическими покупками.")
    parser.add_argument("--threshold", type=metric_value, help="Запустить при MAP@7 ниже порога.")
    parser.add_argument("--min-buyers", type=int, default=100, help="Минимум покупателей в отчёте качества.")
    parser.add_argument("--min-gain", type=metric_value, default=0.001, help="Минимальный прирост MAP@7.")
    parser.add_argument("--promote", action="store_true", help="Заменить рабочую модель при улучшении.")
    args = parser.parse_args()

    if args.validation_month >= args.test_month:
        parser.error("Месяц валидации должен быть раньше тестового.")
    if (args.quality_report is None) != (args.threshold is None):
        parser.error("Укажите --quality-report и --threshold вместе.")
    if args.min_buyers < 1:
        parser.error("Минимум покупателей должен быть положительным числом.")

    try:
        lock = nullcontext()
        if args.promote:
            args.production_model.parent.mkdir(parents=True, exist_ok=True)
            lock = FileLock(f"{args.production_model}.lock", timeout=1)
        with lock:
            retrain(args)
    except Timeout:
        parser.exit(1, "Для этой рабочей модели уже выполняется дообучение.\n")
    except subprocess.CalledProcessError:
        parser.exit(1, "Обучение кандидата завершилось с ошибкой.\n")
    except (OSError, TypeError, KeyError, ValueError, argparse.ArgumentTypeError) as exc:
        parser.exit(1, f"Ошибка дообучения. {exc}\n")


if __name__ == "__main__":
    main()
