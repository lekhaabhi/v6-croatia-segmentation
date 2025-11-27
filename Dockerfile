# -------------------------------------------------------------
# Base image: plain Python (CPU)
# -------------------------------------------------------------
FROM python:3.10-slim

# -------------------------------------------------------------
# OS dependencies for OpenCV and utilities
# -------------------------------------------------------------
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    git \
 && rm -rf /var/lib/apt/lists/*

# -------------------------------------------------------------
# Python dependencies
#   -> Make sure requirements.txt INCLUDES:
#      numpy, pandas, scikit-learn, torch, torchvision, opencv-python, etc.
# -------------------------------------------------------------
WORKDIR /app/croatia

COPY requirements.txt /app/requirements.txt

# Increase timeout a bit to avoid big-wheel timeout for torch
RUN pip install --default-timeout=1000 --no-cache-dir -r /app/requirements.txt

# -------------------------------------------------------------
# Copy project code
# -------------------------------------------------------------
COPY croatia/ /app/croatia/

# -------------------------------------------------------------
# Entrypoint
# -------------------------------------------------------------
ENTRYPOINT ["python", "train.py"]

