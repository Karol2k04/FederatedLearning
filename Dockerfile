# One image for all containers. 
FROM python:3.13-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Only the code. Patient data is never copied into the image.
COPY *.py ./

ENV PYTHONUNBUFFERED=1
