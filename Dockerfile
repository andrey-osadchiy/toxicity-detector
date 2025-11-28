FROM python:3.11-slim

# Чтобы Python не писал .pyc и логировал сразу
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Сначала зависимости
COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# Потом весь остальной код + модель
COPY . .

# Порт, на котором будет крутиться uvicorn
EXPOSE 8000

# Команда запуска приложения
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
