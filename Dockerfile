# Optional: run the FastAPI app inside Docker (DB still via docker-compose).
# Build: docker build -t rag-app .
# Run:   docker run --rm -p 8000:8000 --env-file .env rag-app

FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
