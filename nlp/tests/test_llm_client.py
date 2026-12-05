"""The LLM client: disk cache, no sampling parameter, spend ledger, budget and JSON output. No key, no network.

Ported from the archived PF-A tests (tag pfa-archive, tests/test_llm_client.py); the namespace test reads
the settings key llm, and the JSON and request-building tests are new."""
import json

import pytest

from nlp.llm import client as C


def request(**changes):
    base = {"model": "model-a", "system": "system text", "user": "user text", "json_schema": {"type": "object"}}
    return C.LLMRequest(**{**base, **changes})


def fake(text='{"claims": []}', tokens=(100, 20)):
    return C.FakeBackend(lambda r: C.LLMResponse(text=text, stop_reason="end_turn",
                                                 input_tokens=tokens[0], output_tokens=tokens[1]))


def test_second_identical_request_is_served_from_disk(tmp_path):
    backend = fake()
    client = C.CachedClient(backend, tmp_path)
    first, second = client.complete(request()), client.complete(request())
    assert len(backend.requests) == 1
    assert (first.cached, second.cached) == (False, True)
    assert first.text == second.text


@pytest.mark.parametrize("change", [{"model": "model-b"}, {"system": "other"}, {"user": "other"},
                                    {"json_schema": {"type": "array"}}, {"effort": "low"}, {"max_tokens": 10}])
def test_any_change_in_the_request_is_a_new_key(tmp_path, change):
    backend = fake()
    client = C.CachedClient(backend, tmp_path)
    client.complete(request())
    client.complete(request(**change))
    assert len(backend.requests) == 2


def test_the_cache_holds_no_sampling_parameter_and_no_key(tmp_path):
    C.CachedClient(fake(), tmp_path).complete(request())
    [stored] = [p for p in tmp_path.glob("*.json")]
    text = stored.read_text(encoding="utf-8")
    for word in ("temperature", "top_p", "top_k", "api_key", "x-api-key", "ANTHROPIC_API_KEY"):
        assert word not in text


def test_the_anthropic_request_sends_no_sampling_parameter():
    backend = C.AnthropicBackend.__new__(C.AnthropicBackend)      # no client, no key: only the arguments are built
    arguments = backend._arguments(request())
    assert not {"temperature", "top_p", "top_k"} & set(arguments)
    assert arguments["output_config"]["format"] == {"type": "json_schema", "schema": {"type": "object"}}


def test_spend_is_recorded_and_the_budget_stops_a_call(tmp_path):
    prices = {"model-a": {"input": 1.0, "output": 10.0}}
    client = C.CachedClient(fake(tokens=(1000, 100)), tmp_path, prices=prices, budget_usd=1.0)
    answer = client.complete(request(max_tokens=100))
    assert answer.cost_usd == pytest.approx(0.002)                 # 1000 x 1 + 100 x 10, per million
    assert client.spent_usd() == pytest.approx(0.002)
    with open(tmp_path / C.LEDGER, encoding="utf-8") as handle:
        assert json.loads(handle.readline())["model"] == "model-a"
    tight = C.CachedClient(fake(), tmp_path, prices=prices, budget_usd=0.003)
    with pytest.raises(C.BudgetExceeded):
        tight.complete(request(user="another report", max_tokens=1000))
    assert tight.complete(request(max_tokens=100)).cached          # what is cached is still served


def test_a_model_without_a_price_cannot_spend_under_a_budget(tmp_path):
    with pytest.raises(C.BudgetExceeded):
        C.CachedClient(fake(), tmp_path, prices={}, budget_usd=1.0).complete(request())


def test_a_cached_run_needs_no_sdk(tmp_path, monkeypatch):
    import builtins
    real_import = builtins.__import__

    def no_sdk(name, *args, **kwargs):
        if name in ("anthropic", "dotenv"):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    stored = C.CachedClient(fake(), tmp_path)
    stored.complete(request())
    monkeypatch.setattr(builtins, "__import__", no_sdk)
    replay = C.CachedClient(C.AnthropicBackend(), tmp_path)
    replay.backend.provider = "fake"                       # same key as the stored answer
    assert replay.complete(request()).cached


def test_a_namespace_starts_from_an_empty_cache_and_shares_the_ledger(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(C, "settings", lambda: {"llm": {
        "provider": "anthropic", "prices": {"model-a": {"input": 1.0, "output": 10.0}}, "budget_usd": 1.0}})
    C.CachedClient(fake(tokens=(1000, 100)), tmp_path, prices={"model-a": {"input": 1.0, "output": 10.0}}) \
        .complete(request(max_tokens=100))                         # a response in the root cache, as a scored run leaves it

    monkeypatch.setenv(C.NAMESPACE_ENV, "stability-1")
    client = C.get_client()
    assert client.cache_dir == tmp_path / "stability-1"
    assert client.ledger_dir == tmp_path
    assert client.spent_usd() == pytest.approx(0.002)               # the budget still sees the root spend
    client.backend = fake(tokens=(1000, 100))
    assert not client.complete(request(max_tokens=100)).cached       # the root answer is not served in the namespace
    assert client.complete(request(max_tokens=100)).cached           # the namespace keeps its own answer
    assert len(list((tmp_path / "stability-1").glob("*.json"))) == 1
    assert not (tmp_path / "stability-1" / C.LEDGER).exists()
    with open(tmp_path / C.LEDGER, encoding="utf-8") as handle:
        lines = [json.loads(line) for line in handle]
    assert [line.get("namespace") for line in lines] == [None, "stability-1"]
    assert client.spent_usd() == pytest.approx(0.004)


def test_without_a_namespace_the_root_cache_is_used(monkeypatch):
    monkeypatch.delenv(C.NAMESPACE_ENV, raising=False)
    assert C.cache_namespace() is None
    monkeypatch.setenv(C.NAMESPACE_ENV, "  ")
    assert C.cache_namespace() is None


@pytest.mark.parametrize("bad", ["../outside", "a/b", ".hidden", "ledger.jsonl", "x" * 65])
def test_a_namespace_must_be_a_plain_folder_name(monkeypatch, bad):
    monkeypatch.setenv(C.NAMESPACE_ENV, bad)
    with pytest.raises(ValueError):
        C.cache_namespace()


def test_parse_json_returns_the_object_of_a_completed_answer():
    assert C.parse_json(C.LLMResponse(text='{"claims": []}', stop_reason="end_turn")) == {"claims": []}


@pytest.mark.parametrize("text, stop_reason", [('{"claims": [', "max_tokens"), ("", "refusal"),
                                               ("not json", "end_turn"), ("[1, 2]", "end_turn")])
def test_parse_json_reports_what_is_not_the_agreed_json(text, stop_reason):
    with pytest.raises(C.LLMOutputError):
        C.parse_json(C.LLMResponse(text=text, stop_reason=stop_reason))


def test_make_request_takes_model_and_effort_from_settings(monkeypatch):
    monkeypatch.setattr(C, "settings", lambda: {"llm": {"model": "model-a", "effort": "low", "max_tokens": 100}})
    made = C.make_request("system", "user", {"type": "object"})
    assert (made.model, made.effort, made.max_tokens) == ("model-a", "low", 100)


def test_the_cache_lives_under_nlp():
    from nlp.data import REPO_ROOT
    assert C.CACHE_DIR == REPO_ROOT / "nlp" / "cache" / "llm"
