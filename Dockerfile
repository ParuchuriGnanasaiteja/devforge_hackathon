FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=4 \
    TORCH_NUM_THREADS=4

RUN pip install --no-cache-dir \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    torch==2.6.0+cpu \
    numpy>=1.26 \
    fastapi>=0.115 \
    uvicorn>=0.30 \
    pydantic>=2.0

COPY serve.py ./serve.py
COPY ml ./ml
COPY artifacts ./artifacts

EXPOSE 8000

CMD ["sh", "-c", "uvicorn serve:app --host 0.0.0.0 --port ${PORT:-8000}"]
