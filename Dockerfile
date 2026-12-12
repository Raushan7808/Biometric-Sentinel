FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080 \
    HOME=/app

WORKDIR /app

# OpenCV & ONNX Runtime system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY . .

# Pre-download SCRFD, ArcFace, and Dual MiniFASNet ONNX weights into /app/.uniface
# so Cloud Run cold starts do not need to download models at runtime.
RUN python -c "from anti_spoofing import AntiSpoofingEngine; from face_recognizer import FaceRecognizerEngine; AntiSpoofingEngine(use_cpu=True); FaceRecognizerEngine(db_dir='/tmp/warmup_db', use_cpu=True)" && \
    rm -rf /tmp/warmup_db

EXPOSE 8080

# Single worker + 8 threads keeps in-memory face trackers, DB, and email queue shared
CMD ["sh", "-c", "exec gunicorn --bind 0.0.0.0:${PORT:-8080} --workers 1 --threads 8 --timeout 120 server:app"]
