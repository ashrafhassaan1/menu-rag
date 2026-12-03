FROM python:3.11-slim
WORKDIR /app
COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt huggingface_hub
COPY src ./src
COPY static ./static
COPY scripts ./scripts
# the dataset is NOT in the image or the repo: it is fetched at startup from a private store
# (Hugging Face private dataset + HF_TOKEN secret), or mount data/recipes.parquet yourself.
ENV PYTHONPATH=/app/src PORT=7860
CMD ["sh", "-c", "python scripts/fetch_data.py && uvicorn menurag.api:app --host 0.0.0.0 --port ${PORT}"]
