FROM python:3.13-slim
WORKDIR /srv
ENV PYTHONUNBUFFERED=1 PYTHONPATH=/srv:/srv/common
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# The same calculations as in the experiments.
COPY *.py ./
COPY platform/common/ common/
COPY platform/hospital/app/ app/
COPY platform/common/ui/ app/static/common/
ENV PORT=8000
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
