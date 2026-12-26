import os
import sys
import threading

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import research
from research import CorpusWeb, Evidence, Fetcher, Page, parse_actions, segments

DOCS = {"https://a.example/x": {"title": "X", "text": "alpha beta gamma"},
        "https://b.example/x-mirror": {"title": "X", "text": "alpha  beta gamma"},
        "https://a.example/y": {"title": "Y", "text": "delta"}}


def test_single_flight_joins_concurrent_requests():
    web = CorpusWeb(DOCS, latency=0.2)
    f = Fetcher(web, dedupe=True)
    ts = [threading.Thread(target=f.fetch, args=("https://a.example/x",)) for _ in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert web.requests == 1 and f.stat["requested"] == 8
    assert f.stat["joined"] + f.stat["cache_hits"] == 7


def test_no_dedupe_means_every_request_goes_out():
    web = CorpusWeb(DOCS, latency=0.01)
    f = Fetcher(web, dedupe=False)
    for _ in range(3):
        f.fetch("https://a.example/x")
    assert web.requests == 3


def test_credentials_are_never_shared():
    web = CorpusWeb(DOCS, latency=0.01)
    f = Fetcher(web, dedupe=True)
    f.fetch("https://a.example/x", {"Cookie": "s=1"})
    f.fetch("https://a.example/x", {"Cookie": "s=1"})
    f.fetch("https://a.example/x")
    f.fetch("https://a.example/x")
    assert web.requests == 3          # two with the cookie, one shared for the anonymous pair


def test_same_content_other_url_is_detected():
    f = Fetcher(CorpusWeb(DOCS, latency=0.01))
    f.fetch("https://a.example/x")
    p = f.fetch("https://b.example/x-mirror")
    assert p.duplicate_of == "https://a.example/x" and f.stat["dup_content"] == 1


def test_evidence_requires_a_real_quote_from_a_fetched_page():
    ev = Evidence()
    p = Page("https://a.example/x", "X", "Orrery-3 was launched in 2040 by Helio.")
    assert not ev.add_fact(1, "Orrery-3", "year", "2040", p.url, "launched in 2040")[0]   # not fetched yet
    ev.add_source(p)
    assert ev.add_fact(1, "Orrery-3", "year", "2040", p.url, "launched in 2040")[0]
    assert not ev.add_fact(2, "Orrery-3", "year", "2041", p.url, "launched in 2041")[0]  # not on the page
    q = Page("https://c.example/z", "Z", "Orrery-3 launched in 2041.")
    ev.add_source(q)
    assert ev.add_fact(3, "Orrery-3", "year", "2041", q.url, "launched in 2041")[0]
    assert len(ev.conflicts()) == 1


def test_topic_claims_are_exclusive():
    ev = Evidence()
    assert ev.claim("Orrery-3", 1) and not ev.claim("orrery-3", 2)


def test_parse_actions_and_segments():
    assert parse_actions("FETCH: http://x\nblah\nNOTE: a | b | c | u | q") == [("FETCH", "http://x"), ("NOTE", "a | b | c | u | q")]
    r, c = segments(" to=self<|message|>thinking<|eom|><|start|>assistant to=user<|message|>FETCH: u<|eot|>")
    assert r == "thinking" and c == "FETCH: u"


def test_live_web_refuses_private_addresses():
    w = research.LiveWeb()
    for u in ("http://127.0.0.1:8000/", "http://192.168.1.1/", "file:///etc/passwd", "ftp://x.example/"):
        assert w.fetch(u).status == 403
