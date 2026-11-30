FROM python:3.12-slim

# poppler-utils provides pdftotext (PDF text extraction)
RUN apt-get update \
    && apt-get install -y --no-install-recommends poppler-utils ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Optional extra root certificates (antivirus / company HTTPS inspection), see certs/README.md
COPY certs/ /tmp/certs/
RUN find /tmp/certs -name '*.crt' -exec cp {} /usr/local/share/ca-certificates/ \; \
    && update-ca-certificates && rm -rf /tmp/certs
ENV PIP_CERT=/etc/ssl/certs/ca-certificates.crt \
    SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt

WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY index.html config.example.json ./

# Offers, extracted text and index live in a volume; config.json is mounted at runtime.
ENV DATA_DIR=/srv/data \
    CONFIG_PATH=/srv/config.json \
    PYTHONUNBUFFERED=1
VOLUME ["/srv/data"]
EXPOSE 3210

RUN useradd --create-home appuser && mkdir -p /srv/data && chown appuser /srv/data
USER appuser

HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:3210/api/health')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "3210"]
