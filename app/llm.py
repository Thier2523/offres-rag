"""LLM calls: Ollama (local, streamed) or any OpenAI-compatible API (Gemini, Mistral, Groq…)."""
from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator

import httpx

from .config import Provider


async def chat_stream(p: Provider, messages: list[dict], max_tokens: int = 900, temperature: float = 0.1,
                      num_ctx: int = 4096) -> AsyncIterator[str]:
    """Yield the answer piece by piece."""
    async with httpx.AsyncClient(timeout=httpx.Timeout(300, connect=10)) as client:
        if p.provider == "ollama":
            body = {"model": p.model, "stream": True, "keep_alive": p.keep_alive, "messages": messages,
                    "options": {"temperature": temperature, "num_ctx": num_ctx, "num_predict": max_tokens}}
            async with client.stream("POST", f"{p.base_url}/api/chat", json=body) as r:
                if r.status_code != 200:
                    raise RuntimeError(f"Ollama answered HTTP {r.status_code}: {(await r.aread())[:300]!r}")
                async for line in r.aiter_lines():
                    if not line.strip():
                        continue
                    data = json.loads(line)
                    if data.get("error"):
                        raise RuntimeError(f"Ollama: {data['error']}")
                    if piece := data.get("message", {}).get("content"):
                        yield piece
            return
        body = {"model": p.model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
        r = await _post_with_retry(client, f"{p.base_url}/chat/completions", body, p.api_key)
        yield r["choices"][0]["message"]["content"] or ""


async def _post_with_retry(client: httpx.AsyncClient, url: str, body: dict, api_key: str, retries: int = 4) -> dict:
    for attempt in range(retries + 1):
        r = await client.post(url, json=body, headers={"Authorization": f"Bearer {api_key}"} if api_key else {})
        if r.status_code == 200:
            return r.json()
        # 429 = per-minute quota of free tiers: wait and retry.
        if (r.status_code == 429 or r.status_code >= 500) and attempt < retries:
            await asyncio.sleep(min(float(r.headers.get("retry-after", 2 * 2 ** attempt)), 60))
            continue
        raise RuntimeError(f"{url} answered HTTP {r.status_code}: {r.text[:300]}")
    raise RuntimeError("unreachable")


def embed(p: Provider, texts: list[str]) -> list[list[float]]:
    """Synchronous (used by the indexing pipeline and for the query vector)."""
    with httpx.Client(timeout=600) as client:
        if p.provider == "ollama":
            r = client.post(f"{p.base_url}/api/embed", json={"model": p.model, "input": texts, "truncate": True})
            r.raise_for_status()
            return r.json()["embeddings"]
        body = {"model": p.model, "input": texts}
        if p.dimensions:
            body["dimensions"] = p.dimensions
        for attempt in range(5):
            r = client.post(f"{p.base_url}/embeddings", json=body, headers={"Authorization": f"Bearer {p.api_key}"})
            if r.status_code == 200:
                return [d["embedding"] for d in sorted(r.json()["data"], key=lambda d: d["index"])]
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(min(2 * 2 ** attempt, 60))
                continue
            break
        raise RuntimeError(f"Embeddings API answered HTTP {r.status_code}: {r.text[:300]}")


async def warm_up(p: Provider) -> None:
    """Load the local model in memory at startup (saves ~10 s on the first question)."""
    if p.provider != "ollama":
        return
    async with httpx.AsyncClient(timeout=120) as client:
        await client.post(f"{p.base_url}/api/generate", json={"model": p.model, "keep_alive": p.keep_alive})
