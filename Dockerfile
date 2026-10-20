# Interlinking web app - deploys the engine + the before/after screens.
FROM python:3.12-slim
WORKDIR /app
COPY webapp/requirements.txt webapp/requirements.txt
RUN pip install --no-cache-dir -r webapp/requirements.txt
COPY . .
ENV PYTHONUNBUFFERED=1 JEV_QUIET=0
# API keys come from the host's environment settings, never from the repo
# APP_MODULE picks the app: webapp.server:app (link refresh, default) or webapp.map_server:app (topic maps)
CMD ["sh", "-c", "uvicorn ${APP_MODULE:-webapp.server:app} --host 0.0.0.0 --port ${PORT:-8000}"]
