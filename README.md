> Mirror of the `ml/` folder of the Izde monorepo: https://github.com/diasqazaqbro/izde. Development happens there; this repository only carries the history of that folder.

# Izde ML

Сервис векторов для поиска по смыслу. Python, FastAPI, sentence-transformers. Работает локально на CPU, без GPU и платных API.

## Запуск

Нужен [uv](https://docs.astral.sh/uv/getting-started/installation/). Python 3.13 и зависимости uv поставит сам, версии зафиксированы в `pyproject.toml` и `uv.lock`.

```bash
cd ml
uv run --env-file ../.env app.py     # http://127.0.0.1:8000
```

При первом запуске скачивается модель (около 470 МБ, кеш `~/.cache/huggingface`). Модель загружается один раз при старте.

Переменные в `.env` в корне репозитория:

- `EMBED_MODEL` — модель, по умолчанию `intfloat/multilingual-e5-small` (вектор 384 числа). Модель с другой длиной вектора требует миграции: колонка в базе `vector(384)`.
- `ML_URL` — адрес сервиса, по умолчанию `http://127.0.0.1:8000`. Бэкенд ходит сюда, сервис слушает этот же адрес.

## API

- `GET /health` → `{ "model": "...", "dim": 384 }`
- `POST /embed` `{ "texts": ["..."], "type": "query" | "passage" }` → `{ "model": "...", "vectors": [[...]] }`. До 512 текстов по 20 000 символов. Векторы нормализованы, косинусная близость равна скалярному произведению.

Префиксы `query: ` и `passage: ` сервис добавляет сам: так обучена модель e5, это написано в её карточке. Другие модели получают текст без префикса.

## Тесты

```bash
uv run pytest
```

## Оценка качества

`eval/` — вопросы с ответами по документам IITU и скрипт метрик, см. `docs/ML.md`.
