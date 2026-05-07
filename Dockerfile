FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir --timeout 1000 --retries 10 -r requirements.txt

# Copy only inference files
COPY grade.py predict.py dataset.py model.py ./
COPY tests/ tests/
COPY weights/ weights/

# Smoke test
RUN python tests/smoke.py

CMD ["python", "grade.py"]