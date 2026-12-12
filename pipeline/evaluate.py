import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import ValidationError

from bank_reco.api import RecommendRequest
from bank_reco.data import write_json
from bank_reco.features import PRODUCTS
from bank_reco.model import load_model, rank_products
from bank_reco.train import TOP_K, Popularity


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CASES = PROJECT_ROOT / 'eval/cases.v1.jsonl'
DEFAULT_BASELINE = PROJECT_ROOT / 'eval/baseline.v1.json'
DEFAULT_MODEL = PROJECT_ROOT / 'models/model.bin'
EVAL_VERSION = 'v1'
METHODS = ('baseline', 'candidate')
CATEGORIES = ('ranking', 'boundary', 'invalid')


def load_cases(path):
    raw = Path(path).read_bytes()
    cases = [json.loads(line) for line in raw.decode('utf-8').splitlines() if line.strip()]
    ids = set()
    for case in cases:
        case_id = case['id']
        category = case['category']
        expected = case['expected']
        if not isinstance(case_id, str) or not case_id or case_id in ids or category not in CATEGORIES:
            raise ValueError('Некорректный id, категория или повтор записи в eval-наборе')
        ids.add(case_id)
        if expected['status'] != (422 if category == 'invalid' else 200):
            raise ValueError(f'{case_id}: статус не соответствует категории записи')
        if category == 'ranking':
            products = expected['relevant_products']
            if (not isinstance(products, list) or not products or len(products) != len(set(products))
                    or not set(products).issubset(PRODUCTS)):
                raise ValueError(f'{case_id}: ожидается непустой список уникальных продуктов из каталога')
        if category == 'invalid' and not expected.get('error_field'):
            raise ValueError(f'{case_id}: укажите ожидаемое поле ошибки')
    if {case['category'] for case in cases} != set(CATEGORIES):
        raise ValueError('Eval-набор должен включать ранжирование, границы выдачи и ошибочные запросы')
    return cases, hashlib.sha256(raw).hexdigest()


def load_baseline(path):
    raw = Path(path).read_bytes()
    artifact = json.loads(raw)
    counts = artifact['product_counts']
    if set(counts) != set(PRODUCTS) or any(type(count) is not int or count < 0 for count in counts.values()):
        raise ValueError('В baseline ожидается целое число приобретений для каждого продукта')
    if not sum(counts.values()):
        raise ValueError('В baseline нет приобретений')
    popularity = Popularity(np.array([counts[product] for product in PRODUCTS]))
    return popularity, artifact['version'], hashlib.sha256(raw).hexdigest()


def ranking_metrics(recommendations, relevant_products):
    relevant = set(relevant_products)
    relevant_count = len(relevant)
    hits = 0
    precision_sum = 0.0
    for position, product in enumerate(recommendations[:TOP_K], start=1):
        if product in relevant:
            relevant.remove(product)
            hits += 1
            precision_sum += hits / position
    return {
        'ap7': precision_sum / min(TOP_K, relevant_count),
        'recall7': hits / relevant_count,
        'hit7': bool(hits),
    }


def _evaluate_case(case, baseline, model, negative_control):
    expected = case['expected']
    outcome = {
        'id': case['id'], 'category': case['category'], 'scenario': case['scenario'],
        'expected': expected,
    }
    try:
        payload = RecommendRequest.model_validate(case['input'])
    except ValidationError as error:
        locations = [list(item['loc']) for item in error.errors()]
        result = {
            'status': 422,
            'contract_ok': expected['status'] == 422 and any(expected.get('error_field') in loc for loc in locations),
            'error_locations': locations,
            'recommendations': [],
        }
        if case['category'] == 'ranking':
            result.update(ranking_metrics([], expected['relevant_products']))
        outcome.update({name: result for name in METHODS})
        return outcome

    if expected['status'] == 422:
        result = {'status': 200, 'contract_ok': False, 'recommendations': []}
        outcome.update({name: result for name in METHODS})
        return outcome
    if len(payload.clients) != 1:
        raise ValueError(f"{case['id']}: в корректной записи eval ожидается один клиент")

    client = payload.clients[0]
    frame = pd.DataFrame([client.profile.model_dump() | client.owned_products])
    eligible = frame.loc[:, list(PRODUCTS)].to_numpy() == 0
    relevant = expected.get('relevant_products', [])
    if any(client.owned_products[product] for product in relevant) or (relevant and payload.top_k != TOP_K):
        raise ValueError(f"{case['id']}: эталон содержит уже имеющийся продукт или используется top_k != 7")

    baseline_scores = baseline.score(frame)
    candidate_scores = model.score(frame)
    # В отрицательном контроле сохраняется контракт, меняется направление ранжирования.
    if negative_control:
        candidate_scores = 1 - candidate_scores
    for name, scores in zip(METHODS, (baseline_scores, candidate_scores)):
        if scores.shape != eligible.shape or not np.isfinite(scores[eligible]).all():
            raise ValueError(f"{case['id']}: некорректные оценки метода {name}")
        ranked = rank_products(scores, eligible, k=payload.top_k)[0]
        products = [PRODUCTS[index] for index in ranked if index >= 0]
        contract_ok = (
            len(products) == len(set(products)) == min(payload.top_k, int(eligible.sum()))
            and all(client.owned_products[product] == 0 for product in products)
            and products == expected.get('exact_products', products)
            and len(products) == expected.get('recommendation_count', len(products))
        )
        result = {'status': 200, 'contract_ok': contract_ok, 'recommendations': products}
        if relevant:
            result.update(ranking_metrics(products, relevant))
        outcome[name] = result
    return outcome


def _summarize(outcomes, method):
    ranked = [case[method] for case in outcomes if case['category'] == 'ranking']
    return {
        'map7': sum(case['ap7'] for case in ranked) / len(ranked),
        'recall7': sum(case['recall7'] for case in ranked) / len(ranked),
        'hit_rate7': sum(case['hit7'] for case in ranked) / len(ranked),
        'ranking_cases': len(ranked),
        'boundary_cases': sum(case['category'] == 'boundary' for case in outcomes),
        'invalid_cases': sum(case['category'] == 'invalid' for case in outcomes),
        'contract_cases': len(outcomes),
        'contract_passed': sum(case[method]['contract_ok'] for case in outcomes),
    }


def evaluate_file(eval_path, model_path, *, baseline_path=None, negative_control=False):
    """Оценить выбранный бинарный артефакт и baseline на одном неизменяемом наборе."""
    cases, eval_sha = load_cases(eval_path)
    baseline, baseline_version, baseline_sha = load_baseline(baseline_path or DEFAULT_BASELINE)
    model_path = Path(model_path)
    with model_path.open('rb') as binary:
        model_sha = hashlib.file_digest(binary, 'sha256').hexdigest()
    model = load_model(model_path)
    outcomes = [_evaluate_case(case, baseline, model, negative_control) for case in cases]
    return {
        'eval_version': EVAL_VERSION,
        'eval_sha256': eval_sha,
        'model_version': model.version,
        'model_sha256': model_sha,
        'baseline_version': baseline_version,
        'baseline_sha256': baseline_sha,
        'negative_control': negative_control,
        'metrics': {method: _summarize(outcomes, method) for method in METHODS},
        'cases': outcomes,
    }


def main():
    parser = argparse.ArgumentParser(description='Оценить CatBoost и популярность на учебном наборе')
    parser.add_argument('--cases', type=Path, default=DEFAULT_CASES, help='JSONL с версией eval-набора')
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL, help='Путь к бинарному файлу CatBoost')
    parser.add_argument('--baseline', type=Path, default=DEFAULT_BASELINE, help='JSON агрегатов популярности')
    parser.add_argument('--output', type=Path, default=Path('runtime/evaluation.json'), help='Файл отчёта')
    parser.add_argument('--negative-control', action='store_true', help='Проверить порог при обратном ранжировании')
    args = parser.parse_args()
    report = evaluate_file(args.cases, args.model, baseline_path=args.baseline, negative_control=args.negative_control)
    write_json(args.output, report)
    print(f"MAP@7 CatBoost {report['metrics']['candidate']['map7']:.4f}. Отчёт сохранён в {args.output}")


if __name__ == '__main__':
    main()
