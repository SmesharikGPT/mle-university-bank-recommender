import argparse
import json
import math
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from time import perf_counter
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import UUID

from bank_reco.features import PRODUCTS

PRIVATE_MARKER = "synthetic-private-log-test"


def encoded(payload):
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def call(base_url, name, path, expected, data=None, media_type="application/json"):
    headers = {"Content-Type": media_type, "X-Request-ID": PRIVATE_MARKER} if data is not None else {}
    request = Request(f"{base_url.rstrip('/')}{path}", data=data, headers=headers)
    start = perf_counter()
    try:
        response = urlopen(request, timeout=10)
    except HTTPError as error:
        response = error
    with response:
        payload = json.load(response)
        request_id = response.headers["X-Request-ID"]
        if response.status != expected:
            raise RuntimeError(f"{name}: ожидался HTTP {expected}, получен {response.status}")
    if UUID(hex=request_id).version != 4 or payload["request_id"] != request_id:
        raise RuntimeError(f"{name}: заголовок и идентификатор ответа не совпали")
    if PRIVATE_MARKER in json.dumps(payload, ensure_ascii=False):
        raise RuntimeError(f"{name}: пользовательское значение попало в ответ")
    record = {
        "case": name,
        "request_id": request_id,
        "http_status": expected,
        "input_bytes": len(data) if data is not None else 0,
        "client_duration_ms": round((perf_counter() - start) * 1000, 3),
    }
    return record, payload


def docker_output(*args):
    output = subprocess.check_output(("docker", *args), stderr=subprocess.STDOUT)
    return output.decode("utf-8")


def docker_evidence(records):
    container = docker_output("compose", "ps", "--quiet", "api").strip()
    if not container:
        raise RuntimeError("Контейнер API не запущен через Docker Compose")
    image, reference, cpu_limit, memory_limit = docker_output(
        "inspect", "--format", "{{.Image}} {{.Config.Image}} {{.HostConfig.NanoCpus}} {{.HostConfig.Memory}}", container
    ).split()
    stats = json.loads(docker_output("stats", "--no-stream", "--format", "{{json .}}", container))
    request_ids = {record["request_id"] for record in records}
    logs = {}
    for line in docker_output("logs", "--tail", "1000", container).splitlines():
        if not line.startswith("{"):
            continue
        event = json.loads(line)
        request_id = event.get("request_id")
        if request_id in request_ids:
            if PRIVATE_MARKER in line:
                raise RuntimeError("Пользовательское значение попало в журнал")
            logs[request_id] = event
    if request_ids != logs.keys():
        raise RuntimeError("В журнале отсутствуют идентификаторы некоторых проверенных вызовов")
    return {
        "image_reference": reference,
        "image_id": image,
        "cpu_limit_cores": int(cpu_limit) / 10**9,
        "memory_limit_bytes": int(memory_limit),
        "post_smoke_snapshot": {"cpu_percent": stats["CPUPerc"], "memory": stats["MemUsage"]},
    }, logs


def duration_summary(values):
    ordered = sorted(values)
    if not ordered:
        return None
    return {"count": len(ordered), "p50": round(median(ordered), 3), "p95": ordered[math.ceil(0.95 * len(ordered)) - 1]}


def run(base_url, samples, use_docker):
    cases = []

    def run_case(*args, **kwargs):
        record, payload = call(base_url, *args, **kwargs)
        cases.append(record)
        return payload

    health = run_case("готовность", "/health", 200)
    version = run_case("версия", "/version", 200)
    if not version["model_version"] or version["model_version"] != health["model_version"]:
        raise RuntimeError("Версии модели в ответах /health и /version должны совпадать")

    owned = dict.fromkeys(PRODUCTS, 0) | {"ind_cco_fin_ult1": 1}
    client = {"profile": {"antiguedad": 25.5}, "owned_products": owned}
    data = encoded({"top_k": 3, "clients": [client]})
    for _ in range(samples):
        prediction = run_case("один клиент", "/predict", 200, data)
        products = prediction["predictions"][0]["recommendations"]
        if len(products) != 3 or "ind_cco_fin_ult1" in {item["product"] for item in products}:
            raise RuntimeError("Уже подключённый продукт вернулся в рекомендациях или нарушен top_k")
        if prediction["model_version"] != version["model_version"]:
            raise RuntimeError("Версия модели изменилась во время последовательной проверки")

    batch = run_case("100 клиентов", "/predict", 200, encoded({"top_k": 3, "clients": [client] * 100}))
    if len(batch["predictions"]) != 100:
        raise RuntimeError("Размер ответа не совпал с размером входного батча")
    alias = run_case("совместимый маршрут", "/recommend", 200, data)
    if alias["predictions"] != prediction["predictions"] or alias["model_version"] != version["model_version"]:
        raise RuntimeError("Маршруты /predict и /recommend вернули разные рекомендации")

    bad_client = client | {"profile": {PRIVATE_MARKER: PRIVATE_MARKER}}
    run_case("неизвестное поле и поддельный request_id", "/predict", 422, encoded({"clients": [bad_client]}))
    run_case("пустой объект", "/predict", 422, b"{}")
    run_case("некорректный JSON", "/predict", 422, b'{"clients":')
    run_case("слишком большое тело", "/predict", 413, b" " * (256 * 1024 + 1))
    run_case("другой Content-Type", "/predict", 415, data, media_type="text/plain")

    resources, logs = docker_evidence(cases) if use_docker else (None, {})
    for record in cases:
        log = logs.get(record["request_id"])
        if log:
            if log["status"] != record["http_status"] or log["model_version"] != version["model_version"]:
                raise RuntimeError("Статус или версия в журнале не совпали с ответом")
            if record["http_status"] >= 400 and log["inference_ms"] is not None:
                raise RuntimeError("Некорректный запрос запустил модель")
            record["log"] = log

    return {
        "measured_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "api_version": version["api_version"],
        "model_version": version["model_version"],
        "resources": resources,
        "summary": {
            "http_status_counts": dict(sorted(Counter(record["http_status"] for record in cases).items())),
            "successful_single_client_http_ms": duration_summary(
                [record["client_duration_ms"] for record in cases if record["case"] == "один клиент"]
            ),
            "successful_single_client_inference_ms": duration_summary(
                [record["log"]["inference_ms"] for record in cases if record["case"] == "один клиент" and "log" in record]
            ),
        },
        "requests": cases,
    }


def main():
    parser = argparse.ArgumentParser(description="Проверить API синтетическими запросами и сохранить агрегаты")
    parser.add_argument("--url", default="http://127.0.0.1:8188")
    parser.add_argument("--samples", default=10, type=int)
    parser.add_argument("--docker", action="store_true", help="Добавить ресурсы Docker и записи журнала по request_id")
    parser.add_argument("--output", type=Path, help="Сохранить JSON-отчёт по указанному пути")
    args = parser.parse_args()
    if not 1 <= args.samples <= 100:
        parser.error("--samples должен быть от 1 до 100")
    report = run(args.url, args.samples, args.docker)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
