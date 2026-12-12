# API рекомендаций

Запустите сервис из корня репозитория после установки зависимостей из `requirements-api.txt`.

```bash
python -m uvicorn bank_reco.api:app --no-access-log
```

Локальный Uvicorn использует порт `8000`. Для запуска через Docker выполните `docker compose up -d --build`. Compose публикует API на порту `8088`, Swagger доступен по адресу `http://127.0.0.1:8088/docs`. Порт на хосте можно задать переменной `BANK_RECO_API_PORT`.

При старте API загружает `runtime/model.bin`, если файл существует, или стартовую модель из `models/model.bin`. Чтобы явно выбрать файл, установите переменную `MODEL_PATH` в окружении процесса. После продвижения кандидата выполните `docker compose restart api`.

| Метод | Путь | Назначение |
| --- | --- | --- |
| `GET` | `/health/live` | Проверка, что процесс отвечает |
| `GET` | `/health/ready` | Готовность модели. В ответе есть версия загруженного артефакта |
| `POST` | `/recommend` | Подбор банковских продуктов для одного или нескольких клиентов |
| `GET` | `/metrics` | Метрики для Prometheus |

## Запрос

Передайте от 1 до 100 записей в `clients` и, при необходимости, `top_k` от 1 до 7. По умолчанию `top_k` равно 7. Каждый объект содержит `owned_products` со всеми 24 кодами из `bank_reco.features.PRODUCTS`. Передавайте целое `1`, если клиент уже пользуется продуктом, и `0`, если продукта у него нет. Анкета `profile` необязательна.

| Поле анкеты | Тип | Значение |
| --- | --- | --- |
| `antiguedad` | Неотрицательное целое или дробное число | Стаж обслуживания в месяцах |
| `ind_actividad_cliente` | Целое `0` или `1` | Признак активности клиента |
| `ind_nuevo` | Целое `0` или `1` | Признак недавней регистрации |
| `tiprel_1mes` | Строка | Тип отношений с банком в начале месяца |
| `segmento` | Строка | Сегмент клиента согласно справочнику источника |
| `canal_entrada` | Строка | Код канала привлечения из источника |

Указывайте известные на дату формирования рекомендаций значения. Для отсутствующего значения пропустите поле или передайте `null`.

В примере используется порт Docker Compose. При локальном запуске замените `8088` на `8000`.

```python
import json
from urllib.request import Request, urlopen

from bank_reco.features import PRODUCTS

products = dict.fromkeys(PRODUCTS, 0)
products["ind_cco_fin_ult1"] = 1
example = {
    "top_k": 3,
    "clients": [{
        "profile": {"antiguedad": 25, "ind_actividad_cliente": 1},
        "owned_products": products,
    }],
}
request = Request(
    "http://127.0.0.1:8088/recommend",
    data=json.dumps(example).encode("utf-8"),
    headers={"Content-Type": "application/json"},
)
with urlopen(request, timeout=10) as response:
    print(json.load(response))
```

## Ответ

В `predictions` сохраняется порядок из `clients`. Внутри каждой записи `recommendations` отсортированы по убыванию `score`. При равных оценках сохраняется порядок кодов из `PRODUCTS`. Если неиспользуемых продуктов меньше `top_k`, список будет короче. `model_version` связывает ответ с артефактом расчета.

```json
{
  "model_version": "пример",
  "predictions": [
    {
      "recommendations": [
        {"product": "ind_recibo_ult1", "score": 0.083}
      ]
    }
  ]
}
```

API возвращает `422` при ошибке в запросе, `503`, когда модель не загружена, и `500` при сбое расчета. Балл используется для порядка предложений. Для запуска акции или выдачи продукта банк применяет свои критерии допуска.
