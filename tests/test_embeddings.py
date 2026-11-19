import httpx
import numpy as np
import openai
import pytest

from agentic_rag import embeddings
from agentic_rag.config import EmbeddingSettings

OPENAI = EmbeddingSettings(provider="openai", model="fake-embed", dims=3, batch_size=2)
LOCAL = EmbeddingSettings(provider="local", model="fake-local", dims=3, batch_size=2)


def clear_caches():
    embeddings._openai_client.cache_clear()
    embeddings._local_model.cache_clear()
    embeddings._bm25_model.cache_clear()


@pytest.fixture(autouse=True)
def fresh_caches(monkeypatch):
    clear_caches()
    yield
    monkeypatch.undo()  # put the real cached functions back before clearing them
    clear_caches()


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(embeddings.time, "sleep", lambda seconds: None)


class FakeOpenAI:
    """Stands in for the SDK client: one 3-number vector per input, answers out of order."""

    def __init__(self, vector_length=3, failures=()):
        self.calls: list[list[str]] = []
        self.failures = list(failures)
        self.vector_length = vector_length
        self.embeddings = self

    def create(self, model, input):
        self.calls.append(list(input))
        if self.failures:
            raise self.failures.pop(0)
        items = [
            type("Item", (), {"index": i, "embedding": [float(len(text))] * self.vector_length})
            for i, text in enumerate(input)
        ]
        return type("Response", (), {"data": list(reversed(items))})


def use_fake_openai(monkeypatch, fake):
    monkeypatch.setattr(embeddings, "_openai_client", lambda: fake)


def test_openai_batches_by_batch_size_and_keeps_input_order(monkeypatch):
    fake = FakeOpenAI()
    use_fake_openai(monkeypatch, fake)
    vectors = embeddings.embed_passages_dense(["a", "bb", "ccc", "dddd", "eeeee"], OPENAI)
    assert fake.calls == [["a", "bb"], ["ccc", "dddd"], ["eeeee"]]
    assert [v[0] for v in vectors] == [1.0, 2.0, 3.0, 4.0, 5.0]


def test_openai_query_is_one_vector(monkeypatch):
    use_fake_openai(monkeypatch, FakeOpenAI())
    assert embeddings.embed_query_dense("four", OPENAI) == [4.0, 4.0, 4.0]


def test_wrong_vector_length_names_both_numbers(monkeypatch):
    use_fake_openai(monkeypatch, FakeOpenAI(vector_length=5))
    with pytest.raises(ValueError, match=r"5 numbers.*dims = 3"):
        embeddings.embed_passages_dense(["a"], OPENAI)
    with pytest.raises(ValueError, match=r"5 numbers.*dims = 3"):
        embeddings.embed_query_dense("a", OPENAI)


def test_transient_openai_errors_are_retried_with_backoff(monkeypatch):
    request = httpx.Request("POST", "https://example.invalid")
    fake = FakeOpenAI(failures=[openai.APIConnectionError(request=request),
                                openai.APITimeoutError(request=request)])  # fmt: skip
    use_fake_openai(monkeypatch, fake)
    waits = []
    monkeypatch.setattr(embeddings.time, "sleep", waits.append)
    assert embeddings.embed_passages_dense(["a"], OPENAI) == [[1.0, 1.0, 1.0]]
    assert len(fake.calls) == 3
    assert len(waits) == 2 and waits[1] > waits[0]  # exponential: ~1s then ~2s, plus jitter


def test_retries_run_out_and_the_error_is_raised(monkeypatch):
    request = httpx.Request("POST", "https://example.invalid")
    fake = FakeOpenAI(failures=[openai.APIConnectionError(request=request)] * 10)
    use_fake_openai(monkeypatch, fake)
    with pytest.raises(openai.APIConnectionError):
        embeddings.embed_passages_dense(["a"], OPENAI)
    assert len(fake.calls) == 4  # the first try plus three retries


def test_non_transient_openai_errors_are_not_retried(monkeypatch):
    fake = FakeOpenAI(failures=[ValueError("bad request")])
    use_fake_openai(monkeypatch, fake)
    with pytest.raises(ValueError, match="bad request"):
        embeddings.embed_passages_dense(["a"], OPENAI)
    assert len(fake.calls) == 1


def test_missing_openai_key_is_a_clear_error():
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        embeddings.embed_passages_dense(["a"], OPENAI)


def test_openai_client_is_built_lazily_from_the_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake-for-test")
    built = []
    monkeypatch.setattr(embeddings.openai, "OpenAI", lambda api_key: built.append(api_key) or "client")
    assert embeddings._openai_client() == "client"
    assert embeddings._openai_client() == "client"
    assert built == ["sk-fake-for-test"]  # cached: built once


class FakeLocalModel:
    """Passages and queries get different vectors, as for a model family with a query prefix.
    `.model` is the part of a fastembed model that holds the tokenizer: here a real
    `tokenizers` tokenizer (one word = one token) that truncates at 4 tokens, as the
    local model's own does at its limit, so the over-limit check runs on the real mechanism."""

    def __init__(self):
        from tokenizers import Tokenizer, models, pre_tokenizers

        vocab = {"[UNK]": 0, "a": 1, "b": 2}
        tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        tokenizer.enable_truncation(max_length=4)
        self.model = type("Inner", (), {"tokenizer": tokenizer, "tokenize": tokenizer.encode_batch})()

    def passage_embed(self, texts, batch_size):
        return (np.array([1.0, 0.0, float(len(t))]) for t in texts)

    def query_embed(self, query):
        return (np.array([0.0, 1.0, float(len(q))]) for q in query)


def test_local_dense_uses_the_passage_and_query_entry_points(monkeypatch):
    monkeypatch.setattr(embeddings, "_local_model", lambda name: FakeLocalModel())
    assert embeddings.embed_passages_dense(["ab", "c"], LOCAL) == [[1, 0, 2], [1, 0, 1]]
    assert embeddings.embed_query_dense("abc", LOCAL) == [0, 1, 3]


def test_local_dense_checks_dims_too(monkeypatch):
    monkeypatch.setattr(embeddings, "_local_model", lambda name: FakeLocalModel())
    with pytest.raises(ValueError, match=r"3 numbers.*dims = 8"):
        embeddings.embed_passages_dense(["a"], EmbeddingSettings("local", "fake-local", dims=8))


def test_local_text_longer_than_the_models_own_limit_is_refused_not_cut(monkeypatch):
    monkeypatch.setattr(embeddings, "_local_model", lambda name: FakeLocalModel())
    assert embeddings.embed_passages_dense(["a b a b"], LOCAL) == [[1, 0, 7]]  # exactly at the limit
    with pytest.raises(ValueError, match=r"13 characters.*about 7 tokens.*accepts 4.*max_tokens.*--rebuild"):
        embeddings.embed_passages_dense(["a b", "a b a b a b a"], LOCAL)


def test_local_check_is_skipped_loudly_when_the_limit_cannot_be_read(monkeypatch, caplog):
    model = FakeLocalModel()
    model.model = object()  # a fastembed version that exposes no tokenizer
    monkeypatch.setattr(embeddings, "_local_model", lambda name: model)
    assert embeddings._check_fits_local_model(["a b a b a b a"], LOCAL) is None
    assert "cannot read the input limit" in caplog.text


def test_openai_texts_are_not_checked_against_a_local_limit(monkeypatch):
    use_fake_openai(monkeypatch, FakeOpenAI())
    monkeypatch.setattr(embeddings, "_local_model", lambda name: pytest.fail("no local model for openai"))
    assert len(embeddings.embed_passages_dense(["a b a b a b a"], OPENAI)) == 1


def test_no_texts_means_no_embeddings():
    assert embeddings.embed_passages_dense([], OPENAI) == []


class FakeSparse:
    def __init__(self, indices, values):
        self.indices = np.array(indices)
        self.values = np.array(values)


class FakeBm25:
    def embed(self, texts):
        return (FakeSparse([1, 7], [float(len(t)), 1.0]) for t in texts)

    def query_embed(self, query):
        return iter([FakeSparse([7], [1.0])])


def test_sparse_passages_use_embed_and_queries_use_query_embed(monkeypatch):
    monkeypatch.setattr(embeddings, "_bm25_model", lambda: FakeBm25())
    assert embeddings.embed_passages_sparse(["abc"]) == [{"indices": [1, 7], "values": [3.0, 1.0]}]
    assert embeddings.embed_query_sparse("q") == {"indices": [7], "values": [1.0]}


def test_check_passages_fit_refuses_over_limit_local_text_and_ignores_openai(monkeypatch):
    monkeypatch.setattr(embeddings, "_local_model", lambda name: FakeLocalModel())
    embeddings.check_passages_fit(["a b a b"], LOCAL)
    with pytest.raises(ValueError, match="would be cut off silently"):
        embeddings.check_passages_fit(["a b", "a b a b a b a"], LOCAL)
    monkeypatch.setattr(embeddings, "_local_model", lambda name: pytest.fail("no local model for openai"))
    embeddings.check_passages_fit(["a b a b a b a"], OPENAI)
