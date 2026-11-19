"""The setup-file loader: validation, path resolution, key handling."""

from pathlib import Path

import pytest

from agentic_rag.config import (
    DEFAULT_CORPUS_PATH,
    ConfigError,
    CorpusConfig,
    JudgeSettings,
    api_key,
    load_corpus,
    require_api_keys,
    required_api_keys,
    resolve_corpus_path,
)


def broken(tmp_corpus, old: str, new: str, **kw) -> CorpusConfig:
    """Load the tiny corpus with `old` replaced by `new` in its setup file."""
    assert old in tmp_corpus.toml
    return tmp_corpus(toml=tmp_corpus.toml.replace(old, new), **kw)


# --- the shipped demo and the happy path -------------------------------------------------


def test_demo_toml_loads_and_documents_exist(demo_config):
    assert demo_config.name == "demo"
    assert [d.id for d in demo_config.documents] == [
        "nist-ai-100-1",
        "nist-ai-600-1",
        "nist-ai-rmf-faqs",
        "nist-sp-1270",
        "nist-ai-100-5",
        "nist-ir-8312",
    ]
    assert all(d.file.is_file() for d in demo_config.documents)


def test_demo_defaults_and_resolved_paths(demo_config):
    assert demo_config.embedding.provider == "local"
    assert demo_config.embedding.dims == 384
    assert demo_config.rerank.provider == "local"
    assert demo_config.search_top_k == 50
    assert demo_config.rerank.top_n == 10
    assert demo_config.qdrant.url is None
    assert demo_config.qdrant.path == demo_config.root / ".index" / "qdrant"
    assert demo_config.qdrant.collection == "demo"
    # the demo runs free: all three model roles use the local Ollama server and need no key
    for role in (demo_config.generation, demo_config.condense, demo_config.judge):
        assert role.provider == "openai_compatible" and role.model == "qwen3:8b"
        assert role.base_url == "http://localhost:11434/v1" and role.key_env == "" and role.key_name == ""
    assert demo_config.judge.max_tokens == 300  # enough for the one-sentence JSON answer once thinking is off
    # thinking is switched off for the two short-output roles, through the request table
    assert demo_config.condense.request == {"reasoning_effort": "none"}
    assert demo_config.judge.request == {"reasoning_effort": "none"}
    assert demo_config.generation.request == {}


def test_modal_toml_loads_and_shares_the_demo_index(demo_config):
    cfg = load_corpus(DEFAULT_CORPUS_PATH.with_name("corpus.modal.toml"))
    assert [d.id for d in cfg.documents] == [d.id for d in demo_config.documents]
    assert cfg.qdrant.path == demo_config.qdrant.path and cfg.qdrant.collection == demo_config.qdrant.collection
    for role in (cfg.generation, cfg.condense, cfg.judge):
        assert role.provider == "openai_compatible"
        assert role.key_env == "MODAL_LLM_API_KEY"
        assert role.base_url.endswith("/v1")
    assert cfg.condense.request == {"chat_template_kwargs": {"enable_thinking": False}}
    assert cfg.judge.request == cfg.condense.request


def test_missing_eval_set_file_does_not_fail(demo_config):
    assert demo_config.eval_set == demo_config.root / "eval_set.json"


def test_tiny_corpus_loads_with_defaults(tmp_corpus):
    config = tmp_corpus()
    assert config.documents[0].source_type == "document"
    assert config.documents[0].authors == []
    assert config.documents[0].year is None
    assert config.generation.temperature == 0.2
    assert config.embedding.batch_size == 100
    assert config.eval_set is None
    assert config.judge == JudgeSettings(model="test-generation-model")  # no [judge]: the answering model
    assert config.qdrant.collection == "tiny"


def test_year_number_becomes_string(tmp_corpus):
    config = broken(tmp_corpus, 'title = "Tiny"', "year = 2023")
    assert config.documents[0].year == "2023"


def test_config_is_frozen(demo_config):
    with pytest.raises(AttributeError):
        demo_config.name = "other"


# --- path resolution ----------------------------------------------------------------------


def test_relative_paths_resolve_against_the_toml_folder_not_the_cwd(
    tmp_corpus, tmp_path, monkeypatch
):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    config = broken(tmp_corpus, 'path = ".index"', 'path = "idx"\n')
    assert config.root == tmp_path.resolve()
    assert config.documents_dir == tmp_path.resolve() / "documents"
    assert config.documents[0].file == tmp_path.resolve() / "documents" / "tiny.md"
    assert config.qdrant.path == tmp_path.resolve() / "idx"


def test_absolute_qdrant_path_is_kept(tmp_corpus, tmp_path):
    config = broken(tmp_corpus, 'path = ".index"', f'path = "{tmp_path / "abs"}"')
    assert config.qdrant.path == tmp_path / "abs"


# --- validation: every rule names the field and the file ---------------------------------


def assert_names(excinfo, *fragments: str):
    message = str(excinfo.value)
    assert "corpus.toml" in message
    for fragment in fragments:
        assert fragment in message


def test_unknown_embedding_provider(tmp_corpus):
    with pytest.raises(ConfigError) as exc:
        broken(tmp_corpus, 'provider = "local"', 'provider = "cohere"')
    assert_names(exc, "embedding.provider", "cohere")


def test_unknown_rerank_provider(tmp_corpus):
    with pytest.raises(ConfigError) as exc:
        broken(tmp_corpus, 'provider = "none"', 'provider = "openai"')
    assert_names(exc, "rerank.provider", "openai")


def test_rerank_none_needs_no_model_but_others_do(tmp_corpus):
    assert tmp_corpus().rerank.model is None
    with pytest.raises(ConfigError) as exc:
        broken(tmp_corpus, 'provider = "none"', 'provider = "local"')
    assert_names(exc, "rerank.model")


def test_qdrant_with_both_url_and_path(tmp_corpus):
    with pytest.raises(ConfigError) as exc:
        broken(tmp_corpus, 'path = ".index"', 'path = ".index"\nurl = "http://localhost:6333"')
    assert_names(exc, "[qdrant]", "both")


def test_qdrant_with_neither_url_nor_path(tmp_corpus):
    with pytest.raises(ConfigError) as exc:
        broken(tmp_corpus, 'path = ".index"', 'collection = "x"')
    assert_names(exc, "[qdrant]", "neither")


def test_qdrant_url_alone_is_valid(tmp_corpus):
    config = broken(tmp_corpus, 'path = ".index"', 'url = "http://localhost:6333"')
    assert config.qdrant.url == "http://localhost:6333"
    assert config.qdrant.path is None


def test_qdrant_url_needs_a_scheme(tmp_corpus):
    with pytest.raises(ConfigError) as exc:
        broken(tmp_corpus, 'path = ".index"', 'url = "localhost:6333"')
    assert_names(exc, "qdrant.url")


def test_missing_document_file(tmp_corpus):
    with pytest.raises(ConfigError) as exc:
        broken(tmp_corpus, 'file = "tiny.md"', 'file = "nope.md"')
    assert_names(exc, "documents[0].file", "nope.md")


def test_duplicate_document_id(tmp_corpus):
    two = tmp_corpus.toml + '\n[[documents]]\nid = "tiny-doc"\nfile = "tiny.md"\n'
    with pytest.raises(ConfigError) as exc:
        tmp_corpus(toml=two)
    assert_names(exc, "documents[1].id", "duplicate", "tiny-doc")


@pytest.mark.parametrize("bad", ["0", "-3", "1.5", '"384"', "true"])
def test_dims_must_be_a_positive_integer(tmp_corpus, bad):
    with pytest.raises(ConfigError) as exc:
        broken(tmp_corpus, "dims = 8", f"dims = {bad}")
    assert_names(exc, "embedding.dims", "positive integer")


def test_dims_is_required(tmp_corpus):
    with pytest.raises(ConfigError) as exc:
        broken(tmp_corpus, "dims = 8", "")
    assert_names(exc, "embedding.dims", "missing")


@pytest.mark.parametrize("bad", ["Has Spaces", "UPPER", "under_score", "-lead", "trail-", "a--b", "../x", ""])
def test_document_id_must_be_a_simple_slug(tmp_corpus, bad):
    with pytest.raises(ConfigError) as exc:
        broken(tmp_corpus, 'id = "tiny-doc"', f'id = "{bad}"')
    assert_names(exc, "documents[0].id")


def test_unknown_field_is_refused(tmp_corpus):
    with pytest.raises(ConfigError) as exc:
        broken(tmp_corpus, 'name = "tiny"', 'name = "tiny"\nsearch_topk = 5')
    assert_names(exc, "search_topk", "not a known setting")


def test_missing_section_is_named(tmp_corpus):
    with pytest.raises(ConfigError) as exc:
        broken(tmp_corpus, "[condense]\nmodel = \"test-condense-model\"\n", "")
    assert_names(exc, "condense")


def test_no_documents_is_an_error(tmp_corpus):
    head = tmp_corpus.toml.split("[[documents]]")[0]
    with pytest.raises(ConfigError) as exc:
        tmp_corpus(toml=head)
    assert_names(exc, "documents")


def test_missing_setup_file_and_bad_toml(tmp_path):
    with pytest.raises(ConfigError) as exc:
        load_corpus(tmp_path / "corpus.toml")
    assert_names(exc, "not found")
    (tmp_path / "corpus.toml").write_text("name = ", encoding="utf-8")
    with pytest.raises(ConfigError) as exc:
        load_corpus(tmp_path / "corpus.toml")
    assert_names(exc, "not valid TOML")


# --- keys never live in the setup file ----------------------------------------------------


@pytest.mark.parametrize("field", ["api_key", "openai_key", "token", "secret", "cohere_api_key"])
def test_key_looking_field_is_refused_with_a_pointer_to_env(tmp_corpus, field):
    with pytest.raises(ConfigError) as exc:
        broken(tmp_corpus, 'dims = 8', f'dims = 8\n{field} = "x"')
    assert_names(exc, f"embedding.{field}", ".env")


def test_key_looking_field_in_a_document_is_refused(tmp_corpus):
    with pytest.raises(ConfigError) as exc:
        broken(tmp_corpus, 'title = "Tiny"', 'title = "Tiny"\ntoken = "x"')
    assert_names(exc, "documents[0].token", ".env")


def test_max_tokens_is_not_mistaken_for_a_secret(tmp_corpus):
    assert broken(tmp_corpus, "max_tokens = 400", "max_tokens = 100").embedding.max_tokens == 100


# --- the embedding input cap depends on the provider -------------------------------------


def test_a_local_embedding_model_must_set_its_own_cap_and_is_told_why(tmp_corpus):
    with pytest.raises(ConfigError) as exc:
        broken(tmp_corpus, "max_tokens = 400\n", "")
    assert_names(exc, "embedding.max_tokens", "required", "local", "silently", "cl100k_base")


def _openai_toml(tmp_corpus, *, keep_cap: bool) -> str:
    toml = tmp_corpus.toml.replace('provider = "local"\nmodel = "test-model"', 'provider = "openai"\nmodel = "m"')
    return toml if keep_cap else toml.replace("max_tokens = 400\n", "")


def test_openai_embeddings_default_to_the_models_8191_token_limit(tmp_corpus):
    assert tmp_corpus(toml=_openai_toml(tmp_corpus, keep_cap=False)).embedding.max_tokens == 8191
    assert tmp_corpus(toml=_openai_toml(tmp_corpus, keep_cap=True)).embedding.max_tokens == 400


def test_the_demo_cap_sits_well_under_the_local_models_512_token_limit(demo_config):
    assert demo_config.embedding.max_tokens == 350  # chosen by measurement; see corpus.toml


def test_generation_max_tokens_defaults_to_4096_like_the_demo_file(tmp_corpus, demo_config):
    assert tmp_corpus().generation.max_tokens == 4096
    assert demo_config.generation.max_tokens == 4096


# --- resolve_corpus_path ------------------------------------------------------------------


def test_resolve_prefers_cli_over_env_over_default(monkeypatch, tmp_path):
    assert resolve_corpus_path(None) == DEFAULT_CORPUS_PATH
    monkeypatch.setenv("CORPUS_CONFIG", str(tmp_path / "env.toml"))
    assert resolve_corpus_path(None) == tmp_path / "env.toml"
    assert resolve_corpus_path("") == tmp_path / "env.toml"
    assert resolve_corpus_path(str(tmp_path / "cli.toml")) == tmp_path / "cli.toml"


def test_blank_env_falls_back_to_default(monkeypatch):
    monkeypatch.setenv("CORPUS_CONFIG", "  ")
    assert resolve_corpus_path(None) == DEFAULT_CORPUS_PATH


def test_relative_cli_value_resolves_against_the_cwd(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert resolve_corpus_path("x/corpus.toml") == Path(tmp_path.resolve(), "x", "corpus.toml")


def test_default_path_is_the_demo_file():
    assert DEFAULT_CORPUS_PATH.is_file()


# --- api_key and require_api_keys ---------------------------------------------------------


def test_api_key_reads_the_environment(monkeypatch):
    assert api_key("OPENAI_API_KEY") is None
    monkeypatch.setenv("OPENAI_API_KEY", "fake-value")
    assert api_key("OPENAI_API_KEY") == "fake-value"
    monkeypatch.setenv("OPENAI_API_KEY", "   ")
    assert api_key("OPENAI_API_KEY") is None


def test_api_key_loads_dotenv_lazily(monkeypatch):
    calls = []
    monkeypatch.setattr("agentic_rag.config.load_dotenv", lambda *a, **k: calls.append(1))
    assert calls == []
    api_key("COHERE_API_KEY")
    assert calls == [1]


# --- model roles: provider, base_url, key_env, [judge] ---------------------------------------------


def test_model_roles_default_to_anthropic_with_its_default_key_name(tmp_corpus):
    config = tmp_corpus()
    for role in (config.generation, config.condense, config.judge):
        assert role.provider == "anthropic" and role.base_url is None and role.key_env is None
        assert role.key_name == "ANTHROPIC_API_KEY"


def test_each_role_reads_its_own_provider_fields(tmp_corpus):
    toml = tmp_corpus.toml.replace(
        '[generation]\nmodel = "test-generation-model"',
        '[generation]\nprovider = "anthropic"\nmodel = "test-generation-model"\nbase_url = "http://localhost:4000"\nkey_env = "PROXY_KEY"',
    ) + '\n[judge]\nmodel = "test-judge-model"\nkey_env = ""\n'
    config = tmp_corpus(toml=toml)
    assert config.generation.base_url == "http://localhost:4000" and config.generation.key_name == "PROXY_KEY"
    assert config.condense.key_name == "ANTHROPIC_API_KEY"
    assert config.judge.model == "test-judge-model" and config.judge.key_name == "" and config.judge.provider == "anthropic"


def test_a_judge_table_does_not_inherit_the_generation_key_settings(tmp_corpus):
    toml = tmp_corpus.toml.replace(
        'model = "test-generation-model"', 'model = "test-generation-model"\nkey_env = "PROXY_KEY"'
    ) + '\n[judge]\nmodel = "test-judge-model"\n'
    assert tmp_corpus(toml=toml).judge.key_name == "ANTHROPIC_API_KEY"


def test_without_a_judge_table_the_judge_is_reached_like_the_answering_model(tmp_corpus):
    toml = tmp_corpus.toml.replace(
        'model = "test-generation-model"', 'model = "test-generation-model"\nbase_url = "http://localhost:4000"\nkey_env = ""'
    )
    config = tmp_corpus(toml=toml)
    assert config.judge == JudgeSettings(
        model="test-generation-model", provider="anthropic", base_url="http://localhost:4000", key_env=""
    )


def test_the_old_top_level_judge_setting_is_gone(tmp_corpus):
    with pytest.raises(ConfigError) as exc:
        tmp_corpus(toml='eval_judge_model = "x"\n' + tmp_corpus.toml)
    assert_names(exc, "eval_judge_model", "[judge] table", 'model = "..."')


def test_a_judge_table_needs_a_model(tmp_corpus):
    with pytest.raises(ConfigError) as exc:
        tmp_corpus(toml=tmp_corpus.toml + '\n[judge]\nkey_env = ""\n')
    assert_names(exc, "judge.model", "required")


@pytest.mark.parametrize("table", ["generation", "condense", "judge"])
def test_unknown_provider_names_the_allowed_ones(tmp_corpus, table):
    toml = tmp_corpus.toml + ('\n[judge]\nmodel = "j"\n' if table == "judge" else "")
    toml = toml.replace(f"[{table}]\n", f'[{table}]\nprovider = "carrier-pigeon"\n')
    with pytest.raises(ConfigError) as exc:
        tmp_corpus(toml=toml)
    assert_names(exc, f"{table}.provider", "anthropic", "carrier-pigeon")


def test_base_url_must_be_an_http_address(tmp_corpus):
    with pytest.raises(ConfigError) as exc:
        broken(tmp_corpus, 'model = "test-condense-model"', 'model = "test-condense-model"\nbase_url = "localhost:11434"')
    assert_names(exc, "condense.base_url", "http")


def test_key_env_is_accepted_though_it_has_key_in_its_name(tmp_corpus):
    config = broken(tmp_corpus, 'model = "test-condense-model"', 'model = "test-condense-model"\nkey_env = "MY_CONDENSE_KEY"')
    assert config.condense.key_env == "MY_CONDENSE_KEY"


@pytest.mark.parametrize(
    "value",
    ["sk-ant-abc123", "has space", "9STARTS_WITH_DIGIT", "gsk_FAKEFAKEFAKE0123", "AIzaSyFAKEFAKE0123", "lowercase_name"],
)
def test_key_env_must_be_a_variable_name_so_a_pasted_key_is_refused(tmp_corpus, value):
    with pytest.raises(ConfigError) as exc:
        broken(tmp_corpus, 'model = "test-condense-model"', f'model = "test-condense-model"\nkey_env = "{value}"')
    assert_names(exc, "condense.key_env", "NAME of an environment variable")
    assert value not in str(exc.value)  # the refused text is never echoed back


@pytest.mark.parametrize("field", ["api_key", "token", "anthropic_key"])
def test_key_looking_fields_are_still_refused_in_every_model_table(tmp_corpus, field):
    with pytest.raises(ConfigError) as exc:
        broken(tmp_corpus, 'model = "test-condense-model"', f'model = "test-condense-model"\n{field} = "x"')
    assert_names(exc, f"condense.{field}", ".env")


def test_the_demo_needs_no_key_for_any_command(demo_config):
    assert required_api_keys(demo_config, judging=True) == []
    assert required_api_keys(demo_config, answering=False, judging=True) == []


def test_required_api_keys_come_from_the_configured_providers(claude_config):
    from dataclasses import replace

    assert required_api_keys(claude_config, judging=True) == ["ANTHROPIC_API_KEY"]  # one key, listed once
    custom = replace(
        claude_config,
        generation=replace(claude_config.generation, key_env="ANSWER_KEY"),
        judge=replace(claude_config.judge, key_env="JUDGE_KEY"),
    )
    assert required_api_keys(custom) == ["ANSWER_KEY", "ANTHROPIC_API_KEY"]  # answering + rewriting
    assert required_api_keys(custom, answering=False, judging=True) == ["JUDGE_KEY"]
    assert required_api_keys(custom, judging=True) == ["ANSWER_KEY", "ANTHROPIC_API_KEY", "JUDGE_KEY"]


def test_an_openai_style_role_reads_openai_api_key_unless_key_env_says_otherwise(tmp_corpus):
    toml = tmp_corpus.toml.replace(
        'model = "test-generation-model"', 'provider = "openai_compatible"\nmodel = "gpt-test"'
    ).replace(
        'model = "test-condense-model"',
        'provider = "openai_compatible"\nbase_url = "https://api.groq.com/openai/v1"\n'
        'key_env = "GROQ_API_KEY"\nmodel = "llama-test"',
    )
    config = tmp_corpus(toml=toml)
    assert required_api_keys(config) == ["OPENAI_API_KEY", "GROQ_API_KEY"]


def test_a_setup_that_needs_no_keys_asks_for_none(claude_config):
    from dataclasses import replace

    keyless = replace(
        claude_config,
        generation=replace(claude_config.generation, key_env=""),
        condense=replace(claude_config.condense, key_env=""),
        judge=replace(claude_config.judge, key_env=""),
    )
    assert required_api_keys(keyless, judging=True) == []
    hosted = replace(keyless, embedding=replace(keyless.embedding, provider="openai"))
    assert required_api_keys(hosted, judging=True) == ["OPENAI_API_KEY"]


def test_required_api_keys_follow_the_providers_and_the_command(claude_config):
    assert required_api_keys(claude_config) == ["ANTHROPIC_API_KEY"]  # local embedding and rerank need none
    assert required_api_keys(claude_config, answering=False) == []
    from dataclasses import replace

    hosted = replace(
        claude_config,
        embedding=replace(claude_config.embedding, provider="openai"),
        rerank=replace(claude_config.rerank, provider="cohere"),
    )
    assert required_api_keys(hosted) == ["ANTHROPIC_API_KEY", "OPENAI_API_KEY", "COHERE_API_KEY"]
    assert required_api_keys(hosted, answering=False, rerank=False) == ["OPENAI_API_KEY"]


def test_require_api_keys_passes_when_all_set(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-a")
    monkeypatch.setenv("COHERE_API_KEY", "fake-b")
    require_api_keys("OPENAI_API_KEY", "COHERE_API_KEY")


def test_require_api_keys_exits_naming_every_missing_key(monkeypatch, capsys):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-a")
    with pytest.raises(SystemExit) as exc:
        require_api_keys("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "COHERE_API_KEY")
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert "ANTHROPIC_API_KEY" in out
    assert "COHERE_API_KEY" in out
    assert "OPENAI_API_KEY" not in out
    assert ".env" in out


def test_require_api_keys_never_prints_a_name_that_is_not_a_variable_name(monkeypatch, capsys):
    pasted = "gsk_FAKEFAKEFAKE0123"
    with pytest.raises(SystemExit):
        require_api_keys("OPENAI_API_KEY", pasted)
    out = capsys.readouterr().out
    assert pasted not in out and "OPENAI_API_KEY" in out and "key_env" in out


# --- [<role>.request] and [judge] max_tokens --------------------------------------------------


@pytest.mark.parametrize("table", ["generation", "condense", "judge"])
def test_a_role_may_carry_request_options_sent_as_they_are(tmp_corpus, table):
    toml = tmp_corpus.toml + '\n[judge]\nmodel = "j"\n'
    toml = toml.replace(
        f"[{table}]\n", f'[{table}.request]\nreasoning_effort = "none"\nthinking = {{ type = "disabled" }}\n\n[{table}]\n'
    )
    role = getattr(tmp_corpus(toml=toml), table)
    assert role.request == {"reasoning_effort": "none", "thinking": {"type": "disabled"}}


def test_without_a_request_table_the_options_are_empty_and_a_missing_judge_table_copies_generation(tmp_corpus):
    config = tmp_corpus()
    assert config.generation.request == config.condense.request == config.judge.request == {}
    toml = tmp_corpus.toml.replace(
        'model = "test-generation-model"', 'model = "test-generation-model"\n[generation.request]\ntop_k = 3'
    )
    assert tmp_corpus(toml=toml).judge.request == {"top_k": 3}


def test_request_must_be_a_table(tmp_corpus):
    with pytest.raises(ConfigError) as exc:
        broken(tmp_corpus, 'model = "test-condense-model"', 'model = "test-condense-model"\nrequest = "none"')
    assert_names(exc, "condense.request", "must be a table")


@pytest.mark.parametrize("option", ["model", "max_tokens", "tools", "tool_choice", "messages", "system", "stream"])
def test_request_may_not_repeat_what_the_program_sets(tmp_corpus, option):
    toml = tmp_corpus.toml.replace('model = "test-condense-model"', 'model = "test-condense-model"\n[condense.request]\n' + f"{option} = 1")
    with pytest.raises(ConfigError) as exc:
        tmp_corpus(toml=toml)
    assert_names(exc, f"condense.request.{option}", "set by the program")


@pytest.mark.parametrize("field", ["api_key", "token", "anthropic_key"])
def test_key_looking_fields_are_refused_inside_a_request_table_too(tmp_corpus, field):
    toml = tmp_corpus.toml.replace(
        'model = "test-condense-model"', 'model = "test-condense-model"\n[condense.request]\n' + f'{field} = "gsk_FAKE"'
    )
    with pytest.raises(ConfigError) as exc:
        tmp_corpus(toml=toml)
    assert_names(exc, f"condense.request.{field}", ".env")
    assert "gsk_FAKE" not in str(exc.value)


@pytest.mark.parametrize(
    "field", ["api-key", "apiKey", "apikey", "API_KEY", "x-api-key", "Authorization", "authorization", "bearer", "accessToken", "client-secret", "Password"]
)
def test_every_spelling_of_a_key_name_is_refused_inside_a_request_table(tmp_corpus, field):
    toml = tmp_corpus.toml.replace(
        'model = "test-condense-model"', 'model = "test-condense-model"\n[condense.request]\n' + f'"{field}" = "gsk_FAKE"'
    )
    with pytest.raises(ConfigError) as exc:
        tmp_corpus(toml=toml)
    assert_names(exc, f"condense.request.{field}", ".env")
    assert "gsk_FAKE" not in str(exc.value)


@pytest.mark.parametrize("nested", ['{ "x-api-key" = "gsk_FAKE" }', '{ Authorization = "Bearer gsk_FAKE" }', '{ a = { apiKey = "gsk_FAKE" } }'])
def test_key_names_hidden_in_nested_request_tables_are_refused(tmp_corpus, nested):
    toml = tmp_corpus.toml.replace(
        'model = "test-condense-model"', 'model = "test-condense-model"\n[condense.request]\nextra_headers = ' + nested
    )
    with pytest.raises(ConfigError) as exc:
        tmp_corpus(toml=toml)
    assert_names(exc, "condense.request.extra_headers", ".env")
    assert "gsk_FAKE" not in str(exc.value)


@pytest.mark.parametrize("option", ["extra_headers", "extra_query", "extra_body", "timeout", "api_key", "base_url"])
def test_request_may_not_carry_headers_or_transport_settings(tmp_corpus, option):
    toml = tmp_corpus.toml.replace('model = "test-condense-model"', 'model = "test-condense-model"\n[condense.request]\n' + f'{option} = "x"')
    with pytest.raises(ConfigError) as exc:
        tmp_corpus(toml=toml)
    assert_names(exc, f"condense.request.{option}")
    assert '"x"' not in str(exc.value)


def test_judge_max_tokens_defaults_to_300_and_can_be_set(tmp_corpus):
    assert tmp_corpus().judge.max_tokens == 300
    config = tmp_corpus(toml=tmp_corpus.toml + '\n[judge]\nmodel = "j"\nmax_tokens = 900\n')
    assert config.judge.max_tokens == 900
    with pytest.raises(ConfigError) as exc:
        tmp_corpus(toml=tmp_corpus.toml + '\n[judge]\nmodel = "j"\nmax_tokens = 0\n')
    assert_names(exc, "judge.max_tokens", "positive integer")
