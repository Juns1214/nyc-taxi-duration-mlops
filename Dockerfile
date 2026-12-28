# Reproducible runtime for the NYC taxi MLOps pipeline (same pinned packages as requirements.txt).
FROM python:3.13-slim

# libgomp1 is required by LightGBM / XGBoost on Linux
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 MLFLOW_DISABLE_AGENT_HINT=1
WORKDIR /work/nyc-taxi-mlops

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Data is NOT baked into the image: mount the project folder (with data/) at /work/nyc-taxi-mlops.
CMD ["python", "code/check_env.py"]
