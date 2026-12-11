import argparse
import json
from datetime import date
from pathlib import Path
from tempfile import NamedTemporaryFile

from bank_reco.features import PRODUCTS

K = 7
PRODUCT_CODES = frozenset(PRODUCTS)


def parse_month(value: str) -> str:
    try:
        month = date.fromisoformat(f"{value}-01")
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Укажите месяц в формате ГГГГ-ММ.") from exc
    if month.strftime("%Y-%m") != value:
        raise argparse.ArgumentTypeError("Укажите месяц в формате ГГГГ-ММ.")
    return value


def product_list(value: object, field: str, line: int) -> list[str]:
    if not isinstance(value, list) or any(
        not isinstance(code, str) or code not in PRODUCT_CODES for code in value
    ):
        raise ValueError(f"Строка {line}. Поле {field} должно содержать список кодов продуктов.")
    if len(set(value)) != len(value):
        raise ValueError(f"Строка {line}. В поле {field} есть повторяющиеся продукты.")
    return value


def save_report(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            json.dump(report, temporary, ensure_ascii=False, indent=2, allow_nan=False)
            temporary.write("\n")
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def evaluate_feedback(path: Path, month: str, model_version: str) -> dict:
    rows = buyers = 0
    total_ap = 0.0
    with path.open(encoding="utf-8-sig") as source:
        for line, text in enumerate(source, start=1):
            if not text.strip():
                continue
            try:
                record = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Строка {line}. Ожидается объект JSON.") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Строка {line}. Ожидается объект JSON.")
            ranked = product_list(record.get("recommended"), "recommended", line)
            acquired = set(product_list(record.get("acquired"), "acquired", line))
            if len(ranked) > K:
                raise ValueError(f"Строка {line}. Список рекомендаций длиннее {K}.")

            rows += 1
            if not acquired:
                continue
            buyers += 1
            hits = 0
            precision_sum = 0.0
            for rank, code in enumerate(ranked, start=1):
                if code in acquired:
                    hits += 1
                    precision_sum += hits / rank
            total_ap += precision_sum / min(K, len(acquired))

    if not rows:
        raise ValueError("Файл не содержит размеченных наблюдений.")

    return {
        "month": month,
        "model_version": model_version,
        "rows": rows,
        "buyers": buyers,
        "map7": total_ap / buyers if buyers else None,
        "map7_all": total_ap / rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Рассчитать MAP@7 по фактическим покупкам.")
    parser.add_argument("--input", type=Path, required=True, help="Путь к файлу JSONL.")
    parser.add_argument("--month", type=parse_month, required=True, help="Месяц фактических покупок.")
    parser.add_argument("--model-version", required=True, help="Версия модели, выдавшей рекомендации.")
    parser.add_argument("--output", type=Path, required=True, help="Путь к сводному отчёту JSON.")
    args = parser.parse_args()

    if args.input.resolve() == args.output.resolve():
        parser.error("Входной файл и отчёт должны находиться по разным путям.")
    try:
        report = evaluate_feedback(args.input, args.month, args.model_version)
        save_report(report, args.output)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Отчёт сохранён в {args.output}.")


if __name__ == "__main__":
    main()
