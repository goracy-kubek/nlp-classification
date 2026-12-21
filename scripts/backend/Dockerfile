FROM python:3.13-slim
ENV PYTHONUNBUFFERED=1
WORKDIR /app
# g++ is needed to build fasttext
RUN apt-get update && apt-get install -y --no-install-recommends g++ && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt