# Small official Python image. "slim" = Debian without compilers/docs (~150 MB instead of ~1 GB).
FROM python:3.12-slim

WORKDIR /app

# Copy requirements first and install them in their own layer: Docker caches this layer,
# so changing app code does not reinstall every package on each rebuild.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY *.py schema.sql eval_set.json ./
COPY static/ ./static/

EXPOSE 8000

# 0.0.0.0 = listen on all interfaces, otherwise the API is unreachable from outside the container.
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
