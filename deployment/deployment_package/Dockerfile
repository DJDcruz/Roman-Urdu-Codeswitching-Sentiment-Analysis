FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    BASE_MODEL_NAME=xlm-roberta-base \
    ADAPTER_PATH=./model/checkpoint-14645 \
    NUM_LABELS=3 \
    LABEL_MAP_JSON='{"0":"negative","1":"neutral","2":"positive"}' \
    MAX_LENGTH=256

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
