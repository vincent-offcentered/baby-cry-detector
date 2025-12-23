FROM python:3.12-slim

# Install ffmpeg (for RTSP audio ingest) + CA certs
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps first (better caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the script
COPY baby_cry_detector.py .

# Recommended: run unprivileged
RUN useradd -m appuser
USER appuser

# Env vars expected by the script:
# RTSP_URL (required), MQTT_HOST, MQTT_PORT, MQTT_USERNAME, MQTT_PASSWORD, etc.
CMD ["python", "baby_cry_detector.py"]

