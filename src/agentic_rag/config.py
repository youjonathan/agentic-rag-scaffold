"""Setup-file loader: one `corpus.toml` names a document set and every setting it needs.

Nothing about a document set is hardcoded in `src/`; every piece reads a `CorpusConfig`
from here. Three rules keep the setup file honest:

- Paths in the file are relative to the file's own folder (`root`), whatever the working
  directory is. That includes the local Qdrant folder and the evaluation set.
- Keys never appear in the file. They are read from the environment (a `.env` file is
  loaded on first use), and a setup file with a key-looking field is refused.
- Every validation failure raises `ConfigError` with the file and the field in the message,
  so a stranger editing a copy of the demo file is told exactly what to fix.

Importing this module has no side effects: no `.env` is read until `api_key` is called.
"""

import os
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from agentic_rag.llm.registry import PROVIDERS

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORPUS_PATH = REPO_ROOT / "corpora" / "demo" / "corpus.toml"
CORPUS_CONFIG_ENV = "CORPUS_CONFIG"

EMBEDDING_PROVIDERS = ("openai", "local")
RERANK_PROVIDERS = ("cohere", "local", "none")
LLM_PROVIDERS = tuple(PROVIDERS)  # the model providers `src/agentic_rag/llm/registry.py` has a connector for

# Document ids become part of passage ids (`{document_id}_s{section}_c{chunk}`), whose
# separator is an underscore, so an id uses lowercase letters, digits and hyphens only.
_SLUG = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
# Field names that look like they hold a credential. (`key_env` does not: it ends in "env", and
# its value is the NAME of an environment variable, never a key.)
# The name is first put in one spelling (`apiKey`, `api-key`, `API_KEY` all become `api_key`; see
# `_looks_like_a_credential`), then matched: a name ending in key, token, secret or password, or
# a bare `apikey`, `authorization` or `bearer`.
_SECRET_NAME = re.compile(r"(?:^|_)(?:key|apikey|token|secret|password|passwd|authorization|bearer)$")
_CAMEL_JOIN = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
# What `key_env` may hold: an environment-variable name in the usual uppercase style. This
# refuses a pasted key (`sk-...`, `gsk_...` with its lowercase prefix, `AIza...`).
_ENV_NAME = re.compile(r"[A-Z_][A-Z0-9_]*")
# Request options the connectors set themselves; a `[<role>.request]` table may not repeat them.
# Headers and transport settings are not request options either: the key and the address come
# from `key_env` and `base_url`, and the connector owns the timeout.
_RESERVED_REQUEST_OPTIONS = (
    "model", "messages", "system", "max_tokens", "tools", "tool_choice", "stream",
    "extra_headers", "extra_query", "extra_body", "timeout", "api_key", "base_url",
)


class ConfigError(ValueError):
    """The setup file is missing, unreadable or wrong. The message names file and field."""


@dataclass(frozen=True)
class DocumentSpec:
    id: str  # slug, unique in the file
    file: Path  # absolute: documents_dir / the file named in the toml
    title: str | None
    authors: list[str]
    year: str | None
    url: str | None
    source_type: str  # free label; shown in the source headers and the document-list lookups
    license: str | None


@dataclass(frozen=True)
class QdrantSettings:
    url: str | None  # a server, e.g. http://localhost:6333 ...
    path: Path | None  # ... or an on-disk folder (qdrant-client local mode); exactly one is set
    collection: str
    timeout_s: float = 30
    timeout_retries: int = 1


# The OpenAI embedding models take 8191 tokens of the same `cl100k_base` encoding the splitter
# counts, so for them the cap is exact and has a safe default.
OPENAI_EMBEDDING_MAX_TOKENS = 8191


@dataclass(frozen=True)
class EmbeddingSettings:
    provider: str  # "openai" | "local"
    model: str
    dims: int
    batch_size: int = 100
    # Longest passage, in tiktoken `cl100k_base` tokens, before it is split. `load_corpus`
    # picks it per provider (see `_embedding`); this default only serves settings built by hand.
    max_tokens: int = OPENAI_EMBEDDING_MAX_TOKENS


@dataclass(frozen=True)
class RerankSettings:
    provider: str  # "cohere" | "local" | "none"
    model: str | None  # None only when provider is "none"
    top_n: int = 10


@dataclass(frozen=True)
class ModelSettings:
    """Which model a role (answering, question rewriting, judging) calls, and how to reach it."""

    model: str
    provider: str = "anthropic"  # one of LLM_PROVIDERS
    base_url: str | None = None  # None: the provider's own address
    # The NAME of the environment variable holding the key (never the key). None: the
    # provider's default name; "": no key is needed (a local server).
    key_env: str | None = None
    # Extra request options from the role's `[<role>.request]` table, sent to the provider as
    # they are (see `src/agentic_rag/llm/*_model.py` for how each connector sends them).
    request: dict[str, Any] = field(default_factory=dict)

    @property
    def key_name(self) -> str:
        """The environment variable holding this model's key, or "" if none is needed."""
        if self.key_env is not None:
            return self.key_env
        return PROVIDERS[self.provider].default_key_env


@dataclass(frozen=True)
class GenerationSettings(ModelSettings):
    temperature: float = 0.2
    max_tokens: int = 4096


@dataclass(frozen=True)
class CondenseSettings(ModelSettings):
    max_tokens: int = 200


@dataclass(frozen=True)
class JudgeSettings(ModelSettings):
    """The model that judges answers during evaluation."""

    max_tokens: int = 300


@dataclass(frozen=True)
class CorpusConfig:
    name: str
    description: str  # one line the answer prompt uses to say what the sources are
    assistant_name: str
    root: Path  # folder of the corpus.toml; every relative path was resolved against it
    documents_dir: Path
    documents: list[DocumentSpec]
    qdrant: QdrantSettings
    embedding: EmbeddingSettings
    rerank: RerankSettings
    search_top_k: int
    generation: GenerationSettings
    condense: CondenseSettings
    eval_set: Path | None  # resolved path only; the file may not exist yet
    judge: JudgeSettings


_REQUIRED = object()


class _Table:
    """One TOML table, read field by field. Every failure names the file and the field."""

    def __init__(self, data: dict[str, Any], prefix: str, source: Path):
        self.data = data
        self.prefix = prefix  # "" for the top level, "embedding." inside a section
        self.source = source
        self._read: set[str] = set()

    def fail(self, key: str, problem: str):
        raise ConfigError(f"{self.source}: field '{self.prefix}{key}' {problem}")

    def _get(self, key: str, default: Any) -> Any:
        self._read.add(key)
        if key in self.data:
            return self.data[key]
        if default is _REQUIRED:
            self.fail(key, "is required but missing")
        return default

    def text(self, key: str, default: Any = _REQUIRED, *, allow_empty: bool = False) -> str | None:
        value = self._get(key, default)
        if key not in self.data:
            return value
        if not isinstance(value, str) or not (value.strip() or allow_empty):
            self.fail(key, f"must be a non-empty string (got {value!r})")
        return value.strip()

    def integer(self, key: str, default: Any = _REQUIRED) -> int:
        value = self._get(key, default)
        if key not in self.data:
            return value
        # bool is an int subclass in Python; `dims = true` is a mistake, not 1.
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            self.fail(key, f"must be a positive integer (got {value!r})")
        return value

    def number(self, key: str, default: Any, *, minimum: float) -> float:
        value = self._get(key, default)
        if key not in self.data:
            return value
        if isinstance(value, bool) or not isinstance(value, int | float) or value < minimum:
            self.fail(key, f"must be a number >= {minimum} (got {value!r})")
        return value

    def choice(self, key: str, allowed: tuple[str, ...], default: Any = _REQUIRED) -> str:
        value = self._get(key, default)
        if value not in allowed:
            self.fail(key, f"must be one of {', '.join(allowed)} (got {value!r})")
        return value

    def table(self, key: str) -> "_Table":
        value = self._get(key, _REQUIRED)
        if not isinstance(value, dict):
            self.fail(key, "must be a table (a [section] in the file)")
        return _Table(value, f"{self.prefix}{key}.", self.source)

    def finish(self) -> None:
        """Refuse fields nobody read: a typo would otherwise silently do nothing."""
        unknown = sorted(set(self.data) - self._read)
        if unknown:
            self.fail(unknown[0], "is not a known setting")


def _looks_like_a_credential(name: str) -> bool:
    """True for a field name that suggests a credential, in any spelling: `api_key`,
    `api-key`, `apiKey`, `APIKEY`, `x-api-key`, `Authorization`, `bearer`, `token` ..."""
    return bool(_SECRET_NAME.search(_CAMEL_JOIN.sub("_", name).replace("-", "_").lower()))


def _reject_secret_fields(data: dict[str, Any], source: Path, prefix: str = "") -> None:
    """Keys come from the environment only; a credential-looking field is an error."""
    for key, value in data.items():
        if _looks_like_a_credential(key):
            raise ConfigError(
                f"{source}: field '{prefix}{key}' looks like a credential. Keys never go in "
                "the setup file; put them in .env (see .env.example) and leave them out here."
            )
        if isinstance(value, dict):
            _reject_secret_fields(value, source, f"{prefix}{key}.")
        elif isinstance(value, list):
            for i, item in enumerate(value):
                if isinstance(item, dict):
                    _reject_secret_fields(item, source, f"{prefix}{key}[{i}].")


def _resolve(root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (root / path).resolve()


def _documents(top: _Table, documents_dir: Path) -> list[DocumentSpec]:
    raw = top._get("documents", _REQUIRED)
    if not isinstance(raw, list) or not raw or not all(isinstance(d, dict) for d in raw):
        top.fail("documents", "must be one or more [[documents]] tables")
    if not documents_dir.is_dir():
        top.fail("documents_dir", f"is not a folder: {documents_dir}")
    specs: list[DocumentSpec] = []
    seen: set[str] = set()
    for i, entry in enumerate(raw):
        doc = _Table(entry, f"documents[{i}].", top.source)
        doc_id = doc.text("id")
        if not _SLUG.fullmatch(doc_id):
            doc.fail("id", f"must be a simple slug: lowercase letters, digits, hyphens (got {doc_id!r})")
        if doc_id in seen:
            doc.fail("id", f"is a duplicate (got {doc_id!r}); every document needs its own id")
        seen.add(doc_id)
        file = documents_dir / doc.text("file")
        if not file.is_file():
            doc.fail("file", f"does not exist: {file}")
        authors = doc._get("authors", [])
        if not isinstance(authors, list) or not all(isinstance(a, str) for a in authors):
            doc.fail("authors", f"must be a list of strings (got {authors!r})")
        year = doc._get("year", None)
        if year is not None and (isinstance(year, bool) or not isinstance(year, int | str)):
            doc.fail("year", f"must be a year, as a number or a string (got {year!r})")
        specs.append(
            DocumentSpec(
                id=doc_id,
                file=file,
                title=doc.text("title", None),
                authors=list(authors),
                year=None if year is None else str(year),
                url=doc.text("url", None),
                source_type=doc.text("source_type", "document"),
                license=doc.text("license", None),
            )
        )
        doc.finish()
    return specs


def _qdrant(table: _Table, root: Path, name: str) -> QdrantSettings:
    url = table.text("url", None)
    path = table.text("path", None)
    if (url is None) == (path is None):
        raise ConfigError(
            f"{table.source}: [qdrant] needs exactly one of 'url' (a server) or 'path' "
            f"(a local folder); got {'both' if url else 'neither'}"
        )
    if url is not None and not url.startswith(("http://", "https://")):
        table.fail("url", f"must start with http:// or https:// (got {url!r})")
    settings = QdrantSettings(
        url=url,
        path=None if path is None else _resolve(root, path),
        collection=table.text("collection", name),
        timeout_s=table.number("timeout_s", 30, minimum=1),
        timeout_retries=int(table.number("timeout_retries", 1, minimum=0)),
    )
    table.finish()
    return settings


def _embedding(table: _Table) -> EmbeddingSettings:
    provider = table.choice("provider", EMBEDDING_PROVIDERS)
    if provider == "local" and "max_tokens" not in table.data:
        # A local model cuts its input at its own limit, counted in ITS tokens (WordPiece for
        # the demo model), without saying so. The splitter counts `cl100k_base` tokens, so no
        # default is right for every model: the file's author sets it with a margin.
        table.fail(
            "max_tokens",
            "is required when provider = \"local\": a local model silently cuts its input "
            "at its own limit (512 of its own tokens for the demo model), and the splitter "
            "counts tiktoken cl100k_base tokens, which differ. Set max_tokens well below "
            "the model's limit; corpora/demo/corpus.toml shows how it was chosen",
        )
    settings = EmbeddingSettings(
        provider=provider,
        model=table.text("model"),
        dims=table.integer("dims"),
        batch_size=table.integer("batch_size", 100),
        max_tokens=table.integer("max_tokens", OPENAI_EMBEDDING_MAX_TOKENS),
    )
    table.finish()
    return settings


def _rerank(table: _Table) -> RerankSettings:
    provider = table.choice("provider", RERANK_PROVIDERS)
    settings = RerankSettings(
        provider=provider,
        model=table.text("model") if provider != "none" else table.text("model", None),
        top_n=table.integer("top_n", 10),
    )
    table.finish()
    return settings


def _model_fields(table: _Table) -> dict[str, Any]:
    """The fields every model role shares: provider, model, base_url, key_env, request."""
    base_url = table.text("base_url", None)
    if base_url is not None and not base_url.startswith(("http://", "https://")):
        table.fail("base_url", f"must start with http:// or https:// (got {base_url!r})")
    key_env = table.text("key_env", None, allow_empty=True)
    if key_env and not _ENV_NAME.fullmatch(key_env):
        table.fail(
            "key_env",
            "must be the NAME of an environment variable (letters, digits, underscores), not "
            "the key itself, written in capitals (for example MY_PROVIDER_API_KEY). Keys "
            "live in .env (see .env.example)",
        )
    request: dict[str, Any] = {}
    if "request" in table.data:
        request = dict(table.table("request").data)
        for option in request:
            if option in _RESERVED_REQUEST_OPTIONS:
                table.fail(f"request.{option}", "is set by the program for every call and cannot be given here")
    return {
        "provider": table.choice("provider", LLM_PROVIDERS, "anthropic"),
        "model": table.text("model"),
        "base_url": base_url,
        "key_env": key_env,
        "request": request,
    }


def load_corpus(path: str | Path) -> CorpusConfig:
    """Read and validate a `corpus.toml`; raise `ConfigError` naming the file and field."""
    source = Path(path).expanduser().resolve()
    try:
        with open(source, "rb") as handle:
            data = tomllib.load(handle)
    except FileNotFoundError:
        raise ConfigError(f"{source}: setup file not found") from None
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{source}: not valid TOML ({exc})") from None

    _reject_secret_fields(data, source)
    root = source.parent
    top = _Table(data, "", source)
    if "eval_judge_model" in data:
        raise ConfigError(
            f"{source}: field 'eval_judge_model' is no longer a setting. Use a [judge] table "
            'with model = "..." (and provider, base_url, key_env if the judge is not Claude).'
        )

    name = top.text("name")
    documents_dir = _resolve(root, top.text("documents_dir", "documents"))
    documents = _documents(top, documents_dir)
    qdrant = _qdrant(top.table("qdrant"), root, name)
    embedding = _embedding(top.table("embedding"))
    rerank = _rerank(top.table("rerank"))

    generation_table = top.table("generation")
    generation = GenerationSettings(
        **_model_fields(generation_table),
        temperature=generation_table.number("temperature", 0.2, minimum=0),
        max_tokens=generation_table.integer("max_tokens", 4096),
    )
    generation_table.finish()

    condense_table = top.table("condense")
    condense = CondenseSettings(
        **_model_fields(condense_table),
        max_tokens=condense_table.integer("max_tokens", 200),
    )
    condense_table.finish()

    # An absent [judge] table means the judge is the answering model, reached the same way.
    if "judge" in data:
        judge_table = top.table("judge")
        judge = JudgeSettings(
            **_model_fields(judge_table),
            max_tokens=judge_table.integer("max_tokens", 300),
        )
        judge_table.finish()
    else:
        judge = JudgeSettings(
            model=generation.model, provider=generation.provider,
            base_url=generation.base_url, key_env=generation.key_env, request=generation.request,
        )

    eval_set = top.text("eval_set", None)
    config = CorpusConfig(
        name=name,
        description=top.text("description"),
        assistant_name=top.text("assistant_name"),
        root=root,
        documents_dir=documents_dir,
        documents=documents,
        qdrant=qdrant,
        embedding=embedding,
        rerank=rerank,
        search_top_k=top.integer("search_top_k", 50),
        generation=generation,
        condense=condense,
        # Only the path is resolved: the evaluation set is written after the corpus
        # exists, so a missing file is normal here and checked by whoever reads it.
        eval_set=None if eval_set is None else _resolve(root, eval_set),
        judge=judge,
    )
    top.finish()
    return config


def resolve_corpus_path(cli_value: str | None) -> Path:
    """Which setup file to use: the CLI flag, else env CORPUS_CONFIG, else the demo."""
    chosen = (cli_value or "").strip() or os.environ.get(CORPUS_CONFIG_ENV, "").strip()
    if chosen:
        return Path(chosen).expanduser().resolve()
    return DEFAULT_CORPUS_PATH


def api_key(name: str) -> str | None:
    """A key from the environment, or None if unset or blank. Loads `.env` on first use
    (without overriding variables already set), so importing this module reads no file."""
    load_dotenv()
    return os.environ.get(name, "").strip() or None


def required_api_keys(
    config: CorpusConfig, *, answering: bool = True, rerank: bool = True, judging: bool = False
) -> list[str]:
    """The keys a command needs with this setup file: the key of each model it calls
    (`answering`: the answering and question-rewriting models; `judging`: the judge), the key of a
    non-local embedding provider and, when `rerank`, of a Cohere reranker. A model that needs no
    key (`key_env = ""`) adds none, and a key several roles share is listed once. Every script
    asks here, so the list is written once."""
    roles = []
    if answering:
        roles += [config.generation, config.condense]
    if judging:
        roles.append(config.judge)
    keys = [name for name in dict.fromkeys(role.key_name for role in roles) if name]
    if config.embedding.provider == "openai" and "OPENAI_API_KEY" not in keys:
        keys.append("OPENAI_API_KEY")
    if rerank and config.rerank.provider == "cohere" and "COHERE_API_KEY" not in keys:
        keys.append("COHERE_API_KEY")
    return keys


def env_name_for_message(name: str) -> str:
    """`name` for an error message, or a fixed phrase when it is not shaped like a variable
    name. The loader refuses such a `key_env`, so this only matters for a settings object built
    another way; a pasted key must never reach a message."""
    return name if _ENV_NAME.fullmatch(name) else "the variable named in key_env"


def require_api_keys(*names: str) -> None:
    """Exit with a clear message listing every missing key; a no-op when all are set."""
    missing = [env_name_for_message(name) for name in names if not api_key(name)]
    if missing:
        print(f"Error: missing API key(s): {', '.join(missing)}")
        print("Set them in your .env file. See .env.example for the template.")
        raise SystemExit(1)
