# Use a slim version of Python
FROM python:3.10-slim

# Set the working directory
WORKDIR /app

# Install system dependencies (minimal)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt
RUN pip install catboost

# Copy all project files
COPY . .

# Smoke test ensures the model loads and predicts correctly during build[cite: 9]
RUN python tests/smoke.py

# Entry point for the grader
CMD ["python", "grade.py"]