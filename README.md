# 🧠 Toxicity Detection API  
**FastAPI-сервис для классификации токсичности текстовых комментариев**

Проект создан в рамках курса по MLOps / DataOps.  
Включает в себя
* обучение модели
* логирование экспериментов через MLflow
*  REST API для инференса
*   автотесты
*  Docker-обёртку.

---

# 📌 User Story

**Как** модератор или разработчик платформы с пользовательскими комментариями  
**я хочу** отправлять текст комментария в REST API  
**чтобы** автоматически получать признак токсичности и вероятность  
и использовать это в фильтрации или подсветке комментариев.

### Сценарий:
1. Пользователь оставляет комментарий.
2. Бэкэнд отправляет текст в API `/predict`.
3. API возвращает:
   - `is_toxic` — токсичен ли комментарий,
   - `toxicity_score` — вероятность в диапазоне [0;1].
4. Платформа принимает решение: скрыть комментарий, отправить на модерацию или показать с предупреждением.

---

# 📂 Структура проекта
```bash
toxicity-detector/
│
├── app/
│   ├── main.py             # FastAPI-приложение
│   ├── model.py            # Класс ToxicityModel + работа с joblib
│   ├── schemas.py          # Pydantic-модели для запросов/ответов
│   └── init.py
│
├── src/
│   ├── train.py            # Обучение модели + MLflow логирование
│   └── …
│
├── models/
│   └── baseline.joblib     # Обученная модель (TF-IDF + Logistic Regression)
│
├── data/                   # Датасеты
│
├── tests/
│   ├── test_main.py        # 3 автотеста для API
│   └── conftest.py
│
├── configs/
│   └── train_config.yaml   # Конфигурация обучения
│
├── Dockerfile              # Docker-образ для развёртывания
├── requirements.txt        # Python зависимости
├── README.md               # этот файл
└── CHANGELOG.md            # история релизов
```

```python
---

# 🚀 Модель и обучение

Модель представляет собой:

- **TF-IDF** векторизацию текста
- **Logistic Regression**
- Сохранение артефакта с помощью `joblib`
- Логирование параметров, метрик и артефактов через **MLflow**
```

### Запуск обучения:

```bash
python -m src.train
```

После обучения артефакт сохраняется в:
```bash
models/baseline.joblib
```
MLflow создаёт каталог mlruns/ с экспериментами.

### Старт MLflow UI:
```bash
mlflow ui
```
Откроется на:
👉 http://127.0.0.1:5000

## 🌐 API
Запуск API:
```bash
uvicorn app.main:app --reload
```
Документация Swagger UI:
👉 http://127.0.0.1:8000/docs

## 🔍 /health — проверка доступности

GET /health

Ответ:
```json
{
  "status": "ok"
}
```

## 🤖 /predict — предсказание токсичности

POST /predict

Request Body:
```json
{
  "text": "I hate you, you are stupid"
}
```
Response:
```json
{
  "is_toxic": true,
  "toxicity_score": 0.9999
}
```

Ошибочный запрос:
```json
{
  "wrong_field": "abc"
}
```

Ответ:
```json
422 Unprocessable Entity
```

## 🧪 Тестирование

Автотесты написаны с использованием pytest и встроенного TestClient FastAPI.

Запуск тестов:

```bash
pytest
```

Тесты включают:
* health-check
* happy-path предсказание
* обработку некорректных входных данных

## 🐳 Docker

Сборка Docker-образа:
```bash
docker build -t toxicity-api:0.3.0 .
```
Запуск контейнера:
```bash
docker run --rm -p 8000:8000 toxicity-api:0.3.0
```
API станет доступен по адресу:

👉 http://127.0.0.1:8000
👉 http://127.0.0.1:8000/docs

## 🧾 CHANGELOG
Релизы (полный список — в файле CHANGELOG.md):
* v0.1.0 — Baseline модель
* v0.2.0 — MLflow-трекинг
* v0.3.0 — FastAPI + автотесты + Docker
