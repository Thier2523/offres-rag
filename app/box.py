"""Read a public Nextcloud share (the school "Box") through its WebDAV API, without an account."""
from __future__ import annotations

import hashlib
import html
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urljoin, urlparse

import httpx

SUPPORTED = {".pdf", ".docx", ".txt", ".md", ".html", ".htm", ".url", ".jpg", ".jpeg", ".png"}

# PROPFIND = WebDAV method that lists a folder and returns the requested properties as XML.
PROPFIND_BODY = (
    '<?xml version="1.0"?><d:propfind xmlns:d="DAV:"><d:prop>'
    "<d:displayname/><d:getcontentlength/><d:getlastmodified/><d:getetag/><d:resourcetype/>"
    "</d:prop></d:propfind>"
)
# Without X-Requested-With, Nextcloud answers 401 (it expects a browser login).
HEADERS = {"Depth": "1", "Content-Type": "application/xml", "X-Requested-With": "XMLHttpRequest"}


@dataclass
class Share:
    origin: str
    token: str
    dav_root: str
    share_url: str


@dataclass
class RemoteFile:
    href: str
    url: str
    path: str
    name: str
    bytes: int
    modified: str
    etag: str
    folder: bool
    category: str = "dossier courant"


def parse_share(share_url: str) -> Share:
    u = urlparse(share_url.rstrip("?"))
    m = re.search(r"/(?:index\.php/)?s/([^/]+)", u.path)
    if not m:
        raise ValueError("The Box link does not look like a share link (…/index.php/s/XXXX).")
    origin = f"{u.scheme}://{u.netloc}"
    token = m.group(1)
    return Share(origin, token, f"{origin}/public.php/dav/files/{token}/", f"{origin}/index.php/s/{token}")


def _tag(block: str, name: str) -> str:
    m = re.search(rf"<d:{name}[^>]*>([\s\S]*?)</d:{name}>", block)
    return html.unescape(m.group(1)) if m else ""


def list_folder(client: httpx.Client, url: str, share: Share) -> list[RemoteFile]:
    r = client.request("PROPFIND", url, headers=HEADERS, content=PROPFIND_BODY)
    if r.status_code != 207:
        raise RuntimeError(f"The Box answered HTTP {r.status_code} (expired or password-protected link?).")
    items = []
    for block in r.text.split("<d:response>")[1:]:
        href = _tag(block, "href")
        full = urljoin(share.origin, href)
        if full.rstrip("/") == url.rstrip("/"):
            continue  # the folder itself
        rel = unquote(href.split(f"/files/{share.token}/", 1)[-1]).rstrip("/")
        items.append(RemoteFile(
            href=href, url=full, path=rel,
            name=_tag(block, "displayname") or rel.split("/")[-1],
            bytes=int(_tag(block, "getcontentlength") or 0),
            modified=_tag(block, "getlastmodified"),
            etag=_tag(block, "getetag").replace('"', ""),
            folder=bool(re.search(r"<d:collection\s*/>", block)),
        ))
    return items


def list_share(client: httpx.Client, share_url: str, include_archives: bool = False) -> tuple[Share, list[RemoteFile]]:
    share = parse_share(share_url)
    root_items = list_folder(client, share.dav_root, share)
    files = [f for f in root_items if not f.folder]
    if include_archives:
        for folder in (f for f in root_items if f.folder and f.name.upper().startswith("ARCHIVES")):
            for f in list_folder(client, folder.url, share):
                if not f.folder:
                    f.category = "archive"
                    files.append(f)
    return share, [f for f in files if extension(f.name) in SUPPORTED]


def extension(name: str) -> str:
    return Path(name).suffix.lower()


def file_id(href: str) -> str:
    """Stable id (same as the first Node/PowerShell versions, so downloaded files are reused)."""
    return hashlib.sha256(href.encode("utf-8")).hexdigest()[:12]


def download(client: httpx.Client, url: str, dest: Path) -> None:
    r = client.get(url, headers={"X-Requested-With": "XMLHttpRequest"})
    r.raise_for_status()
    dest.write_bytes(r.content)
