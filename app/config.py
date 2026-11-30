"""Configuration: config.json + .env, overridable with environment variables (useful in Docker)."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("DATA_DIR", ROOT / "data"))
FILES_DIR = DATA_DIR / "files"


@dataclass
class Provider:
    provider: str  # "ollama" or "openai" (any OpenAI-compatible API)
    base_url: str
    model: str
    api_key: str = ""
    keep_alive: str = "30m"
    dimensions: int | None = None
    batch_size: int = 32
    delay_ms: int = 0

    @property
    def usable(self) -> bool:
        return self.provider == "ollama" or bool(self.api_key)

    @property
    def local(self) -> bool:
        return self.provider == "ollama" and "cloud" not in self.model


@dataclass
class Config:
    share_url: str
    include_archives: bool = False
    sync_every_hours: float = 6
    port: int = 3210
    chat: Provider | None = None
    embeddings: Provider | None = None
    fallback_chat: Provider | None = None
    extra: dict = field(default_factory=dict)


def _load_dotenv() -> None:
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def _provider(raw: dict | None) -> Provider | None:
    if not raw:
        return None
    base_url = raw.get("baseUrl", "http://127.0.0.1:11434")
    # In Docker, Ollama runs on the host: OLLAMA_BASE_URL=http://host.docker.internal:11434
    if raw.get("provider") == "ollama" and os.environ.get("OLLAMA_BASE_URL"):
        base_url = os.environ["OLLAMA_BASE_URL"]
    return Provider(
        provider=raw.get("provider", "ollama"),
        base_url=base_url.rstrip("/"),
        model=raw["model"],
        api_key=os.environ.get(raw.get("apiKeyEnv", ""), "") if raw.get("apiKeyEnv") else "",
        keep_alive=raw.get("keepAlive", "30m"),
        dimensions=raw.get("dimensions"),
        batch_size=raw.get("batchSize", 32),
        delay_ms=raw.get("delayMs", 0),
    )


def load_config() -> Config:
    _load_dotenv()
    path = Path(os.environ.get("CONFIG_PATH", ROOT / "config.json"))
    if not path.exists():
        raise FileNotFoundError("config.json is missing: copy config.example.json to config.json.")
    raw = json.loads(path.read_text(encoding="utf-8"))
    default_chat = {"provider": "ollama", "baseUrl": raw.get("ollamaUrl", "http://127.0.0.1:11434"), "model": raw.get("chatModel", "qwen2.5:3b")}
    share_url = os.environ.get("SHARE_URL") or raw.get("shareUrl", "")
    return Config(
        share_url=share_url,
        include_archives=bool(raw.get("includeArchives", False)),
        sync_every_hours=float(raw.get("syncEveryHours", 6)),
        port=int(raw.get("port", 3210)),
        chat=_provider(raw.get("chat") or default_chat),
        embeddings=_provider(raw.get("embeddings")),
        fallback_chat=_provider(raw.get("fallbackChat") or default_chat),
    )
