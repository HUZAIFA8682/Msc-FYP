# Layered IoT/IIoT Anomaly Detection Framework
# Satisfies proposal Phase 3 tooling requirement: Python, Scikit-Learn, Docker, Pandas, NumPy

FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY data/README.md ./data/README.md

WORKDIR /app/src

# Mount your own data/train_test_network.csv at runtime (see docker-compose.yml),
# since the ~30MB dataset is not baked into the image.
ENTRYPOINT ["python", "pipeline.py"]
CMD ["--data", "../data/train_test_network.csv"]
