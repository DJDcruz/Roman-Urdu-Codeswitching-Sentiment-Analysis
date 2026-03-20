# Sentiment Analysis Deployment Package

This package deploys your **LoRA fine-tuned sentiment model** as a **FastAPI** service.

## What this deployment is using
- **Base model:** `xlm-roberta-base`
- **Fine-tuning method:** LoRA / PEFT
- **Task:** 3-class sentiment analysis
- **Default label mapping:**
  - `0 = negative`
  - `1 = neutral`
  - `2 = positive`

> Important: the uploaded checkpoint only shows that the model has **3 output classes**. The negative/neutral/positive order is the most likely mapping for sentiment, but you should verify it once with your teammate or test examples. If your class order is different, edit `LABEL_MAP_JSON` in the Dockerfile or set it as an environment variable.

## Folder structure

```text
deployment_package/
├── app.py
├── Dockerfile
├── requirements.txt
├── README.md
└── model/
    └── checkpoint-14645/
        ├── adapter_config.json
        ├── adapter_model.safetensors
        └── ...
```

## How to run locally

### 1) Open terminal in this folder

```bash
cd deployment_package
```

### 2) Create and activate a virtual environment

**Windows**
```bash
python -m venv venv
venv\Scripts\activate
```

**Mac/Linux**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3) Install packages

```bash
pip install -r requirements.txt
```

### 4) Start the API

```bash
uvicorn app:app --reload
```

### 5) Test in browser
Open:
- `http://127.0.0.1:8000/`
- `http://127.0.0.1:8000/health`
- `http://127.0.0.1:8000/docs`

Use `/docs` for the easiest test.

## Example test in Swagger UI
In `/docs`, open **POST /predict** and click **Try it out**.

Example body:

```json
{
  "text": "I really loved this product, it was excellent."
}
```

Another example:

```json
{
  "text": "The service was okay, nothing special."
}
```

Another example:

```json
{
  "text": "This was terrible and I hate it."
}
```

## Example curl test

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d "{\"text\":\"I really loved this product\"}"
```

## Batch prediction
You can also test multiple texts at once using **POST /predict_batch**.

Example body:

```json
{
  "texts": [
    "I loved it",
    "It was okay",
    "I hated it"
  ]
}
```

## How to run with Docker

### 1) Build the image

```bash
docker build -t sentiment-api .
```

### 2) Run the container

```bash
docker run -p 8000:8000 sentiment-api
```

### 3) Open the API
- `http://127.0.0.1:8000/`
- `http://127.0.0.1:8000/health`
- `http://127.0.0.1:8000/docs`

## Changing the label mapping
If your teammate used a different class order, run Docker like this:

```bash
docker run -p 8000:8000 \
  -e LABEL_MAP_JSON='{"0":"neutral","1":"negative","2":"positive"}' \
  sentiment-api
```

Or change the mapping directly in the Dockerfile / app environment.

## Important deployment note
This deployment uses the adapter checkpoint you uploaded, but it still needs access to the **base model** `xlm-roberta-base` from Hugging Face the first time it runs. That means:
- if your machine has internet, it will download automatically
- after download, it can use the cached model

If your environment is fully offline, you must manually place the base model files locally and change `BASE_MODEL_NAME` to that local folder.

## What to say in your project/report
You can describe your deployment like this:

> The fine-tuned sentiment model was deployed as a REST API using FastAPI. The deployment loads the base XLM-RoBERTa model and applies the LoRA adapter checkpoint to reconstruct the final task-specific classifier. The API exposes inference endpoints for single-text and batch sentiment prediction. The entire service is containerized using Docker to ensure portability and reproducibility across environments.

## Demo flow for presentation
1. Show the project folder.
2. Run `uvicorn app:app --reload` or `docker run -p 8000:8000 sentiment-api`.
3. Open `/docs`.
4. Send one positive, one neutral, and one negative sentence.
5. Show the returned sentiment label and confidence score.
