FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements.txt
COPY . .
RUN python -m mdd.train --demo --rounds 5
EXPOSE 8000
CMD ["sh","-c","uvicorn mdd.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
