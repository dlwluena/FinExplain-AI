FROM python:3.13-slim
WORKDIR /app
ENV PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1
RUN apt-get update && apt-get install -y --no-install-recommends curl libgomp1 ca-certificates && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN python -m venv .venv && .venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu && .venv/bin/pip install -r requirements.txt
COPY setup.sh .
RUN bash setup.sh
COPY . .
RUN useradd --create-home demo
USER demo
ENV UI_HOST=0.0.0.0 OLLAMA_URL=http://host.docker.internal:11434
EXPOSE 8501
HEALTHCHECK --start-period=90s CMD curl -fsS http://127.0.0.1:8501/_stcore/health && curl -fsS http://127.0.0.1:8000/metrics
CMD ["bash","run.sh"]
