"""Offres RAG: question answering over internship offers shared on a Nextcloud (Box) folder."""

try:
    # Trust the operating system's certificate store (needed behind antivirus/corporate HTTPS inspection).
    import truststore

    truststore.inject_into_ssl()
except ImportError:  # pragma: no cover - optional
    pass
