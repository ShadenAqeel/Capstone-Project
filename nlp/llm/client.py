"""One interface to a language model, with every response cached on disk.

Ported from the archived PF-A repository (tag pfa-archive, src/pmo_nlp/llm/client.py), unchanged in
behaviour except for the paths, the settings key (llm instead of extraction.llm) and parse_json.

    client = get_client()
    response = client.complete(LLMRequest(model=..., system=..., user=..., json_schema=...))

A response is stored under nlp/cache/llm/<key>.json, where the key is a hash of the provider, the
model and the whole request. The same request is sent once; after that it is read from disk, so a
scored run can be repeated without a call and without a cost. No sampling parameter is sent: the
current Claude models accept none (nlp/config/settings.yaml, llm), so the cache is what
makes a run reproducible.

The API key is read from the environment, or from .env at the repository root, by the provider's
own SDK. This module never reads, prints, logs or stores it. Tests use FakeBackend and need no key.
Only synthetic and public text may be sent.

A cache namespace (the environment variable PMO_LLM_CACHE_NAMESPACE) keeps responses under
nlp/cache/llm/<namespace>/ instead, so a run can start from an empty cache without touching the cached
responses of the scored runs: used to check how far fresh answers differ. The spend
ledger stays at nlp/cache/llm/ledger.jsonl for every namespace, so the budget covers all of them.
"""
import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

from nlp.data import REPO_ROOT
from nlp.settings import NLP_ROOT, settings

CACHE_DIR = NLP_ROOT / "cache" / "llm"
LEDGER = "ledger.jsonl"
NAMESPACE_ENV = "PMO_LLM_CACHE_NAMESPACE"
_NAMESPACE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")


class LLMOutputError(RuntimeError):
    """A response that is not the agreed JSON: refused, cut off, or not parseable."""


class BudgetExceeded(RuntimeError):
    """The next call could take the recorded spend past llm.budget_usd."""


@dataclass(frozen=True)
class LLMRequest:
    model: str
    system: str
    user: str
    json_schema: dict                     # the response must be JSON of this shape
    max_tokens: int = 16000
    effort: str = "medium"


@dataclass(frozen=True)
class LLMResponse:
    text: str                             # the model's answer (JSON text when the call completed)
    stop_reason: str                      # end_turn, max_tokens, refusal, ...
    input_tokens: int = 0
    output_tokens: int = 0
    cached: bool = False                  # True when read from disk: nothing was sent, nothing was billed
    cost_usd: float = 0.0                 # what the call cost when it was made


class Backend(Protocol):
    provider: str

    def complete(self, request: LLMRequest) -> LLMResponse: ...


@dataclass
class FakeBackend:
    """A stand-in for tests. `responder` is called with each request and returns the answer text,
    or a full LLMResponse. Every request received is kept in `requests`."""
    responder: object
    provider: str = "fake"
    requests: list = field(default_factory=list)

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        answer = self.responder(request)
        return answer if isinstance(answer, LLMResponse) else LLMResponse(text=answer, stop_reason="end_turn")


class AnthropicBackend:
    """The Claude API through the official SDK, with JSON structured output (output_config.format)."""
    provider = "anthropic"

    def __init__(self):
        self._sdk = None                            # built on the first call, so a fully cached run needs no SDK and no key

    @property
    def _client(self):
        if self._sdk is None:
            import anthropic
            from dotenv import load_dotenv

            load_dotenv(REPO_ROOT / ".env")         # puts ANTHROPIC_API_KEY in the environment; the SDK reads it
            self._sdk = anthropic.Anthropic()
        return self._sdk

    def _arguments(self, request: LLMRequest) -> dict:
        return {
            "model": request.model,
            "system": request.system,
            "messages": [{"role": "user", "content": request.user}],
            "output_config": {"effort": request.effort,
                              "format": {"type": "json_schema", "schema": request.json_schema}},
        }

    def complete(self, request: LLMRequest) -> LLMResponse:
        message = self._client.messages.create(max_tokens=request.max_tokens, **self._arguments(request))
        text = "".join(block.text for block in message.content if block.type == "text")
        return LLMResponse(text=text, stop_reason=message.stop_reason or "",
                           input_tokens=message.usage.input_tokens, output_tokens=message.usage.output_tokens)

    def count_input_tokens(self, request: LLMRequest) -> int:
        """Input tokens of a request, from the token-counting endpoint: nothing is generated."""
        return self._client.messages.count_tokens(**self._arguments(request)).input_tokens


def request_key(provider: str, request: LLMRequest) -> str:
    payload = json.dumps({"provider": provider, **asdict(request)}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class CachedClient:
    """Answers from disk when it can, calls the backend when it must, and keeps a spend ledger.

    prices: {model: {"input": USD per million tokens, "output": USD per million tokens}}.
    budget_usd: a new call is refused when the recorded spend plus the most that call could cost
    would pass it. None means no limit (tests).
    ledger_dir: where the spend ledger is kept; the cache folder itself when not given.
    namespace: written into each ledger line, so the spend of a namespace can be told apart.
    """

    def __init__(self, backend: Backend, cache_dir: Path = CACHE_DIR, *,
                 prices: dict | None = None, budget_usd: float | None = None,
                 ledger_dir: Path | None = None, namespace: str | None = None):
        self.backend = backend
        self.cache_dir = Path(cache_dir)
        self.ledger_dir = Path(ledger_dir) if ledger_dir is not None else self.cache_dir
        self.namespace = namespace
        self.prices = prices or {}
        self.budget_usd = budget_usd

    def _cost(self, model: str, input_tokens: int, output_tokens: int) -> float:
        price = self.prices.get(model)
        if price is None:
            if self.budget_usd is None:
                return 0.0
            raise BudgetExceeded(f"no price for {model!r} in llm.prices: the budget cannot be enforced")
        return (input_tokens * price["input"] + output_tokens * price["output"]) / 1_000_000

    def spent_usd(self) -> float:
        ledger = self.ledger_dir / LEDGER
        if not ledger.exists():
            return 0.0
        with open(ledger, encoding="utf-8") as handle:
            return sum(json.loads(line)["cost_usd"] for line in handle if line.strip())

    def _check_budget(self, request: LLMRequest):
        if self.budget_usd is None:
            return
        # The most this call could cost: one token per character sent is above any real count,
        # and the answer cannot be longer than max_tokens.
        worst = self._cost(request.model, len(request.system) + len(request.user), request.max_tokens)
        spent = self.spent_usd()
        if spent + worst > self.budget_usd:
            raise BudgetExceeded(f"spent {spent:.4f} USD; the next call could cost up to {worst:.4f} USD, "
                                 f"which would pass the budget of {self.budget_usd} USD")

    def complete(self, request: LLMRequest) -> LLMResponse:
        key = request_key(self.backend.provider, request)
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            with open(path, encoding="utf-8") as handle:
                stored = json.load(handle)["response"]
            return LLMResponse(**{**stored, "cached": True})

        self._check_budget(request)
        answer = self.backend.complete(request)
        cost = self._cost(request.model, answer.input_tokens, answer.output_tokens)
        answer = LLMResponse(text=answer.text, stop_reason=answer.stop_reason, input_tokens=answer.input_tokens,
                             output_tokens=answer.output_tokens, cached=False, cost_usd=round(cost, 6))
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        record = {"key": key, "provider": self.backend.provider, "time_utc": now,
                  "request": asdict(request), "response": {**asdict(answer), "cached": False}}
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(record, handle, ensure_ascii=False, indent=2)
        line = {"time_utc": now, "key": key, "model": request.model,
                "input_tokens": answer.input_tokens, "output_tokens": answer.output_tokens, "cost_usd": answer.cost_usd}
        if self.namespace:
            line["namespace"] = self.namespace
        self.ledger_dir.mkdir(parents=True, exist_ok=True)
        with open(self.ledger_dir / LEDGER, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(line) + "\n")
        return answer


def cache_namespace() -> str | None:
    """The namespace set in PMO_LLM_CACHE_NAMESPACE, or None. Only a plain folder name is accepted."""
    value = os.environ.get(NAMESPACE_ENV, "").strip()
    if not value:
        return None
    if not _NAMESPACE.fullmatch(value) or value == LEDGER:
        raise ValueError(f"{NAMESPACE_ENV}={value!r}: use letters, digits, '.', '_' or '-' (at most 64)")
    return value


def get_client() -> CachedClient:
    """The client named by llm in nlp/config/settings.yaml, in the cache namespace if one is set."""
    config = settings().get("llm", {})
    provider = config.get("provider")
    namespace = cache_namespace()
    cache_dir = CACHE_DIR / namespace if namespace else CACHE_DIR
    if provider == "anthropic":
        return CachedClient(AnthropicBackend(), cache_dir, prices=config.get("prices"),
                            budget_usd=config.get("budget_usd"), ledger_dir=CACHE_DIR, namespace=namespace)
    raise NotImplementedError(f"llm.provider {provider!r} in nlp/config/settings.yaml is not implemented")


def parse_json(response: LLMResponse) -> dict:
    """The JSON object of a completed structured-output response; LLMOutputError otherwise.

    The API constrains the answer to the request's json_schema, so a completed answer parses. A refusal
    or a cut-off answer (stop_reason refusal, max_tokens) does not, and is reported rather than repaired.
    Checking the content against the schema's meaning (a sentence is in the text, ...) is the caller's job.
    """
    if response.stop_reason != "end_turn":
        raise LLMOutputError(f"stop_reason {response.stop_reason!r}: no complete answer")
    try:
        value = json.loads(response.text)
    except ValueError as error:
        raise LLMOutputError(f"not JSON: {error}") from error
    if not isinstance(value, dict):
        raise LLMOutputError(f"expected a JSON object, got {type(value).__name__}")
    return value


def make_request(system: str, user: str, json_schema: dict) -> LLMRequest:
    """An LLMRequest with the model, effort and max_tokens of nlp/config/settings.yaml (llm)."""
    config = settings().get("llm", {})
    return LLMRequest(model=config["model"], system=system, user=user, json_schema=json_schema,
                      max_tokens=config.get("max_tokens", 16000), effort=config.get("effort", "medium"))
