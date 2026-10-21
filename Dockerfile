# One image for both apps. APP_DIR picks which one a Render service runs:
#   map_app           the topical-map app on its own
#   interlinking_app  the topical map + interlinking app (the default)
# (Older services that set APP_MODULE=webapp.map_server:app still get the map app.)
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV PYTHONUNBUFFERED=1 JEV_QUIET=0
# API keys come from the host's environment settings, never from the repo
CMD ["sh", "-c", "D=${APP_DIR:-}; if [ -z \"$D\" ]; then case \"${APP_MODULE:-}\" in *map_server*) D=map_app ;; *) D=interlinking_app ;; esac; fi; cd \"$D\" && exec uvicorn server:app --host 0.0.0.0 --port ${PORT:-8000}"]
