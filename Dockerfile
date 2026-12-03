FROM python:3.11-slim
WORKDIR /app
COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt
COPY src ./src
COPY static ./static
COPY scripts ./scripts
# the dataset is NOT in the image; mount/copy data/raw and run scripts/ingest.py at build or startup
ENV PYTHONPATH=/app/src PORT=8000
CMD ["sh", "-c", "uvicorn menurag.api:app --host 0.0.0.0 --port ${PORT}"]
