import argparse
import json
import math
from pathlib import Path

from bank_reco.data import write_json


DEFAULT_THRESHOLD = 1 / 3


def _fraction(value, label):
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f'{label} должен быть числом от 0 до 1')
    return value


def validate_report(report, threshold=DEFAULT_THRESHOLD):
    """Допустить обычный прогон при достаточном MAP@7 и соблюдении контракта."""
    threshold = _fraction(threshold, 'Порог MAP@7')
    candidate = report['metrics']['candidate']
    score = _fraction(candidate['map7'], 'MAP@7 кандидата')
    total = candidate['contract_cases']
    accepted = candidate['contract_passed']
    rankings = candidate['ranking_cases']
    if any(type(value) is not int for value in (total, accepted, rankings)) or not (
        0 <= accepted <= total and 0 < rankings <= total
    ):
        raise ValueError('Некорректное число проверок в отчёте')
    if type(report['negative_control']) is not bool:
        raise ValueError('Некорректный признак отрицательного контроля')
    checks = {
        'minimum_map7': score >= threshold,
        'contracts': accepted == total,
        'regular_run': not report['negative_control'],
    }
    passed = all(checks.values())
    return {
        'passed': passed,
        'status': 'passed' if passed else 'blocked',
        'metric': 'map7',
        'map7': score,
        'threshold': threshold,
        'checks': checks,
        'eval_version': report['eval_version'],
        'eval_sha256': report['eval_sha256'],
        'model_version': report['model_version'],
        'model_sha256': report['model_sha256'],
        'negative_control': report['negative_control'],
    }


def main():
    parser = argparse.ArgumentParser(description='Проверить допуск версии по учебному eval-набору')
    parser.add_argument('--report', type=Path, default=Path('runtime/evaluation.json'), help='Файл оценки')
    parser.add_argument('--output', type=Path, default=Path('runtime/gate.json'), help='Файл решения')
    parser.add_argument('--threshold', type=float, default=DEFAULT_THRESHOLD, help='Нижняя граница MAP@7')
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding='utf-8'))
    gate = validate_report(report, args.threshold)
    write_json(args.output, gate)
    print(f"{'Допуск' if gate['passed'] else 'Блокировка'}. Решение сохранено в {args.output}")
    return 0 if gate['passed'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
