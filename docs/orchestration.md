# Проверка и выпуск модели

Конвейер использует 15 учебных кейсов, агрегаты базовой линии и готовый файл CatBoost. Повторный запуск оценки и выпуск работают без исходного банковского CSV. Основная метрика MAP@7 должна быть не ниже `1/3`, все проверки контракта должны пройти.

| Этап | Вход | Результат |
|---|---|---|
| `prepare` | Размеченный набор, агрегаты базовой линии и модель | Проверенные копии входов, их SHA-256 и сведения о коде в `prepared.json` |
| `evaluate` | Манифест и подготовленные входы | Результаты всех кейсов в `evaluation.json`. При указанном адресе MLflow этап записывает baseline и кандидата отдельными запусками |
| `validate` | Отчёт оценки | Решение и порог в `gate.json`. Код возврата 2 означает блокировку |
| `publish` | Допущенный отчёт и проверенный прогон кандидата | Версия в MLflow Registry, бинарный файл и манифест в `runtime/releases/<release_id>/` |

Повтор с теми же входами, кодом и настройками использует завершённые прогоны и ранее выпущенную версию. Путь рабочего каталога можно задать отдельно для каждого прогона. Выпуск привязан к вычисленным контрольным суммам входов и результату проверки.

## Запуск из терминала

Из корня проекта в окружении с `requirements-checks.txt` выполните обычную проверку и отрицательный контроль. Отрицательный контроль обращает порядок выдачи CatBoost на том же наборе.

```bash
python -m pipeline run --work-dir runtime/manual
python -m pipeline run --work-dir runtime/manual-blocked --negative-control
```

Для записи экспериментов и выпуска установите `requirements-pipeline.txt`, запустите `bash scripts/start_mlflow.sh` в отдельном терминале и выполните обычный сценарий с публикацией.

```bash
python -m pipeline run --work-dir runtime/manual --tracking-uri http://127.0.0.1:5000 --publish
```

Манифест выпуска содержит идентификатор версии, хеш модели, коммит кода, отпечаток подготовки признаков, два MLflow run ID и URI версии Registry. Сервис переключается отдельно через `BANK_RECO_MODEL_PATH`. Команды переключения, проверки и отката приведены в [описании API](api.md).

## Airflow и MLflow в Docker

Используйте Docker Compose из корня проекта. В Linux в Bash задайте `AIRFLOW_UID` равным идентификатору пользователя, чтобы Airflow мог записывать файлы в `runtime/`.

```bash
export AIRFLOW_UID="$(id -u)"
```

В Windows оставьте UID по умолчанию. MLflow из конфигурации оркестрации доступен на локальном порту 5505. Airflow запускает DAG по команде. Состояние запусков и артефакты хранятся в именованных томах.

```bash
docker compose -f compose.airflow.yaml up -d --build --wait mlflow
docker compose -f compose.airflow.yaml run --rm airflow db migrate
docker compose -f compose.airflow.yaml run --rm airflow dags test bank_reco_release 2026-01-02T00:00:00Z
docker compose -f compose.airflow.yaml run --rm airflow dags test bank_reco_release 2026-01-03T00:00:00Z -c '{"scenario":"blocked"}'
docker compose -f compose.airflow.yaml run --rm airflow dags test bank_reco_release 2026-01-04T00:00:00Z
```

В обычном сценарии проходят четыре задачи. В отрицательном контроле `validate` завершается ошибкой, поэтому `publish` остаётся заблокированным. Третий запуск повторяет обычную проверку и использует тот же выпуск. Для просмотра состояний укажите логическую дату нужного запуска.

```bash
docker compose -f compose.airflow.yaml run --rm airflow tasks states-for-dag-run bank_reco_release 2026-01-03T00:00:00Z -o json
```

Три сценария можно выполнить одной командой из окружения с `requirements-pipeline.txt`.

```bash
python -m scripts.verify_orchestration --output runtime/orchestration-proof
```

Сценарий считывает итоговые состояния задач из базы Airflow, проверяет повторное использование версии и скачивает артефакты кандидата из MLflow для сверки. Команда берёт версию кода из текущего Git-коммита. На GitHub этот же сценарий запускает ручной процесс [«Проверка Airflow и Registry»](https://github.com/SmesharikGPT/mle-university-bank-recommender/actions/workflows/orchestration.yml).

В университетской проверке зарегистрирована версия `models:/bank-reco-university-catboost/1`. Прошедший и повторный запуски создали один общий выпуск `59762399a60f9063696c`. Проверка отрицательного контроля дошла до `validate` и остановила публикацию. [Запуск в GitHub Actions](https://github.com/SmesharikGPT/mle-university-bank-recommender/actions/runs/49005680365) · [Статусы Airflow](../reports/university_airflow.json) · [Данные MLflow](../reports/university_mlflow.json) · [Манифест](../reports/university_release.json)

Если Docker сообщает об ошибке доступа к `runtime/`, сначала проверьте `AIRFLOW_UID` и владельца каталога. При проблеме соединения с MLflow посмотрите журнал и состояние сервиса. При недоступном порте 5505 поменяйте `BANK_RECO_ORCHESTRATION_MLFLOW_PORT` в своём окружении.

```bash
docker compose -f compose.airflow.yaml logs mlflow
docker compose -f compose.airflow.yaml stop mlflow
```
