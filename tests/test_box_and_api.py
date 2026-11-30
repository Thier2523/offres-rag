import json

import httpx
from fastapi.testclient import TestClient

from app import box, main
from tests.test_search import make_index

PROPFIND_REPLY = """<?xml version="1.0"?>
<d:multistatus xmlns:d="DAV:">
 <d:response><d:href>/public.php/dav/files/TOKEN/</d:href>
  <d:propstat><d:prop><d:resourcetype><d:collection/></d:resourcetype></d:prop></d:propstat></d:response>
 <d:response><d:href>/public.php/dav/files/TOKEN/ACME_Stage%20IA.pdf</d:href>
  <d:propstat><d:prop><d:displayname>ACME_Stage IA.pdf</d:displayname><d:getcontentlength>1234</d:getcontentlength>
  <d:getlastmodified>Mon, 30 Nov 2026 10:00:00 GMT</d:getlastmodified><d:getetag>"abc"</d:getetag>
  <d:resourcetype/></d:prop></d:propstat></d:response>
 <d:response><d:href>/public.php/dav/files/TOKEN/ARCHIVES%202025/</d:href>
  <d:propstat><d:prop><d:displayname>ARCHIVES 2025</d:displayname><d:resourcetype><d:collection/></d:resourcetype></d:prop></d:propstat></d:response>
</d:multistatus>"""


def test_parse_share_link():
    s = box.parse_share("https://box.example.org/index.php/s/TOKEN")
    assert s.dav_root == "https://box.example.org/public.php/dav/files/TOKEN/"


def test_webdav_listing_sends_propfind_and_parses_xml():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "PROPFIND"
        assert request.headers["X-Requested-With"] == "XMLHttpRequest"  # otherwise Nextcloud answers 401
        return httpx.Response(207, text=PROPFIND_REPLY)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        _, files = box.list_share(client, "https://box.example.org/index.php/s/TOKEN")
    assert [(f.name, f.bytes, f.etag) for f in files] == [("ACME_Stage IA.pdf", 1234, "abc")]


def test_ask_streams_cards_then_answer(monkeypatch):
    main.State.index = make_index({"MAPLE_Stage IA_Montréal.pdf": "Stage en intelligence artificielle à Montréal, 6 mois."})

    async def fake_stream(*args, **kwargs):
        for piece in ["La meilleure offre ", "est [S1]."]:
            yield piece

    monkeypatch.setattr(main, "chat_stream", fake_stream)
    client = TestClient(main.app)  # no `with`: the startup Box sync is not triggered
    r = client.post("/api/ask", json={"question": "Stage IA au Canada ?"})
    assert r.status_code == 200
    events = [json.loads(line) for line in r.text.splitlines()]
    assert events[0]["type"] == "sources"
    assert events[0]["sources"][0]["fiche"]["places"] == ["Canada"]
    assert "".join(e["text"] for e in events if e["type"] == "token") == "La meilleure offre est [S1]."
    assert events[-1]["type"] == "done"


def test_ask_validates_input():
    r = TestClient(main.app).post("/api/ask", json={"question": "a"})
    assert r.status_code == 422
