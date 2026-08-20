import pytest

from search_document import search_elastic


@pytest.fixture(autouse=True)
def reset_client():
    search_elastic._es_client = None
    yield
    search_elastic._es_client = None


class FakeES:
    def __init__(self, response=None, alive=True):
        self.response = response or {"hits": {"hits": []}}
        self.alive = alive
        self.calls = []

    def ping(self):
        return self.alive

    def search(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


def _hit(score, **source):
    return {"_score": score, "_source": source}


def test_preprocess_lowercases_and_tokenizes():
    assert search_elastic._preprocess("  Thủ Tục Đăng Ký  ") == "thủ tục đăng ký"


def test_get_client_is_cached(monkeypatch):
    created = []

    def fake_factory(host, request_timeout=None):
        created.append(host)
        return FakeES()

    monkeypatch.setattr(search_elastic, "Elasticsearch", fake_factory)
    first = search_elastic._get_client()
    second = search_elastic._get_client()
    assert first is second
    assert created == [search_elastic.ES_HOST]


def test_get_client_raises_when_ping_fails(monkeypatch):
    monkeypatch.setattr(
        search_elastic, "Elasticsearch",
        lambda host, request_timeout=None: FakeES(alive=False),
    )
    with pytest.raises(ConnectionError):
        search_elastic._get_client()
    assert search_elastic._es_client is None or not search_elastic._es_client.ping()


def test_search_bm25_maps_hits_to_results(monkeypatch):
    fake = FakeES({
        "hits": {
            "hits": [
                _hit(
                    9.5,
                    law_id="L1", chunk_id="c1", law_title="Nghị định 10",
                    path_string="Điều 5", content="Nội dung 1", url="https://a.vn",
                ),
                _hit(4.25, chunk_id="c2"),
            ]
        }
    })
    monkeypatch.setattr(search_elastic, "_get_client", lambda: fake)

    results = search_elastic.search_bm25("Thủ tục đăng ký", top_k=7)

    assert [r["rank"] for r in results] == [1, 2]
    assert results[0] == {
        "rank": 1, "score": 9.5, "law_id": "L1", "chunk_id": "c1",
        "law_title": "Nghị định 10", "path": "Điều 5",
        "content": "Nội dung 1", "url": "https://a.vn",
    }
    # Missing source fields default to empty strings instead of raising.
    assert results[1]["law_id"] == ""
    assert results[1]["law_title"] == ""
    assert results[1]["url"] == ""


def test_search_bm25_passes_index_size_and_processed_query(monkeypatch):
    fake = FakeES()
    monkeypatch.setattr(search_elastic, "_get_client", lambda: fake)

    search_elastic.search_bm25("Thủ Tục", top_k=13)

    call = fake.calls[0]
    assert call["index"] == search_elastic.ES_INDEX
    assert call["body"]["size"] == 13
    match = call["body"]["query"]["match"]["search_text"]
    assert match["query"] == "thủ tục"
    assert match["operator"] == "or"


def test_search_bm25_returns_empty_list_without_hits(monkeypatch):
    monkeypatch.setattr(search_elastic, "_get_client", lambda: FakeES())
    assert search_elastic.search_bm25("gì đó") == []
