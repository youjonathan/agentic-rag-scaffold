"""Document-list lookups: every function, every filter slot, the forgiving-value rules, each
error message, zero matches, truncation and sort order. Pure in-memory; no network."""

from dataclasses import replace
from pathlib import Path

import pytest

from agentic_rag.catalog import (
    Catalog,
    CatalogError,
    build_catalog,
    count,
    describe,
    distinct_values,
    get_record,
    list_documents,
)
from agentic_rag.config import CorpusConfig, DocumentSpec


def _spec(doc_id, title, authors, year, source_type, url=None) -> DocumentSpec:
    return DocumentSpec(
        id=doc_id,
        file=Path(f"{doc_id}.md"),
        title=title,
        authors=authors,
        year=year,
        url=url,
        source_type=source_type,
        license=None,
    )


# Six documents, deliberately out of id order, with a repeated year, a repeated author, two
# spellings of one person, an undated document, an author-less document and a title-less one.
_SPECS = [
    _spec("d-delta", "Delta Guide", ["Roe, Rick"], "2023", "report"),
    _spec("a-alpha", "Alpha Guide", ["Doe, Jane", "Roe, Rick"], "2019", "report", "https://x/a"),
    _spec("e-epsilon", None, [], "2023", "web_page"),
    _spec("b-beta", "Beta Study", ["Doe, Jane"], "2021", "paper"),
    _spec("c-gamma", "Gamma Notes", ["Poe, Ann", "Doe, J."], "2021", "paper"),
    _spec("f-zeta", "Zeta", ["Poe, Ann"], None, "paper"),
]


@pytest.fixture
def six(demo_config) -> CorpusConfig:
    return replace(demo_config, documents=list(_SPECS))


@pytest.fixture
def catalog(six) -> Catalog:
    return build_catalog(six)


def _ids(result) -> list[str]:
    return [d["doc_id"] for d in result["documents"]]


# --- build_catalog -----------------------------------------------------------------------


def test_build_catalog_sorts_by_doc_id_and_copies_the_fields(catalog):
    assert [r.doc_id for r in catalog.records] == [
        "a-alpha", "b-beta", "c-gamma", "d-delta", "e-epsilon", "f-zeta",
    ]  # fmt: skip
    alpha = catalog.records[0]
    assert alpha.as_dict() == {
        "doc_id": "a-alpha",
        "title": "Alpha Guide",
        "authors": ["Doe, Jane", "Roe, Rick"],
        "year": "2019",
        "source_type": "report",
        "url": "https://x/a",
    }


def test_demo_setup_file_builds_a_catalog(demo_config):
    demo = build_catalog(demo_config)
    assert len(demo.records) == len(demo_config.documents) >= 3
    assert count(demo)["n"] == len(demo_config.documents)
    assert describe(demo)["n_documents"] == len(demo_config.documents)
    first = demo_config.documents[0]
    assert get_record(demo, first.id)["record"]["title"] == first.title


def test_tmp_corpus_builds_a_one_document_catalog(tmp_corpus):
    tiny = build_catalog(tmp_corpus())
    assert [r.doc_id for r in tiny.records] == ["tiny-doc"]
    assert tiny.records[0].year is None
    assert count(tiny)["summary"] == "1 of 1 document in this document list (no filters given)."


# --- count -------------------------------------------------------------------------------


def test_count_without_filters_is_the_whole_list(catalog):
    assert count(catalog) == {
        "summary": "6 of 6 documents in this document list (no filters given).",
        "n": 6,
        "n_domain": 6,
    }
    assert list(count(catalog)) == ["summary", "n", "n_domain"]  # summary leads


def test_count_filters_none_and_empty_are_the_same(catalog):
    assert count(catalog, None) == count(catalog, {}) == count(catalog)


@pytest.mark.parametrize(
    ("filters", "n", "words"),
    [
        ({"year": 2023}, 2, "year 2023"),
        ({"year_min": 2021}, 4, "year 2021 or later"),
        ({"year_max": 2021}, 3, "year 2021 or earlier"),
        ({"source_type": "paper"}, 3, 'source type "paper"'),
        ({"title_contains": "guide"}, 2, 'title containing "guide"'),
        ({"author": "Roe, Rick"}, 2, 'author "Roe, Rick"'),
    ],
)
def test_each_filter_slot_alone(catalog, filters, n, words):
    result = count(catalog, filters)
    assert result["n"] == n
    assert result["n_domain"] == 6
    assert result["summary"] == f"{n} of 6 documents {'matches' if n == 1 else 'match'} {words}."


def test_filter_slots_combine_with_and(catalog):
    result = count(
        catalog,
        {"author": "Doe, Jane", "year_min": 2020, "source_type": "paper", "title_contains": "stu"},
    )
    assert result["n"] == 1
    assert result["summary"] == (
        '1 of 6 documents matches author "Doe, Jane" and year 2020 or later '
        'and source type "paper" and title containing "stu".'
    )
    assert count(catalog, {"year_min": 2021, "year_max": 2021})["n"] == 2
    assert count(catalog, {"year": 2021, "source_type": "report"})["n"] == 0


def test_matching_is_case_and_spacing_insensitive(catalog):
    assert count(catalog, {"author": "  doe,   JANE "})["n"] == 2
    assert count(catalog, {"source_type": "PAPER"})["n"] == 3
    assert count(catalog, {"title_contains": "GAMMA   notes"})["n"] == 1


def test_author_filter_is_a_whole_string_match(catalog):
    assert count(catalog, {"author": "Doe"})["n"] == 0  # a surname is not an author string
    assert count(catalog, {"author": "Doe, J."})["n"] == 1  # the other spelling is a different string


def test_undated_document_never_matches_a_year_filter(catalog):
    assert count(catalog, {"year_min": 0})["n"] == 5
    assert count(catalog, {"year_max": 9999})["n"] == 5
    assert count(catalog, {"year": 2023})["n"] == 2


def test_forgiving_year_values(catalog):
    assert count(catalog, {"year": "2023"}) == count(catalog, {"year": 2023})
    assert count(catalog, {"year": " 2023 "})["n"] == 2
    assert count(catalog, {"year_min": "2021", "year_max": "2021"})["n"] == 2


@pytest.mark.parametrize("empty", [None, "", "   ", [], ()])
def test_empty_values_mean_not_given(catalog, empty):
    every_slot_empty = dict.fromkeys(
        ("author", "year", "year_min", "year_max", "source_type", "title_contains"), empty
    )
    assert count(catalog, every_slot_empty) == count(catalog)
    assert count(catalog, {"year": 2019, "author": empty})["n"] == 1


def test_non_year_string_is_not_a_year_that_matches(tmp_corpus):
    cfg = tmp_corpus()
    odd = replace(cfg, documents=[replace(cfg.documents[0], year="c. 1999")])
    odd_catalog = build_catalog(odd)
    assert count(odd_catalog, {"year_min": 0})["n"] == 0
    assert distinct_values(odd_catalog, "year")["values"] == [{"value": "c. 1999", "count": 1}]


def test_zero_matches_is_a_result_not_an_error(catalog):
    result = count(catalog, {"year": 2030})
    assert result == {
        "summary": "No documents in this list match year 2030 (0 of 6).",
        "n": 0,
        "n_domain": 6,
    }


def test_zero_matches_with_an_author_filter_says_where_the_strings_are(catalog):
    summary = count(catalog, {"author": "Nobody"})["summary"]
    assert summary.startswith('No documents in this list match author "Nobody" (0 of 6).')
    assert 'distinct_values with dimension "author"' in summary


# --- filter errors -----------------------------------------------------------------------


def test_unknown_filter_slot_is_rejected_and_names_the_valid_ones(catalog):
    with pytest.raises(CatalogError) as caught:
        count(catalog, {"year": 2023, "venue": "x"})
    message = str(caught.value)
    assert "'venue'" in message
    for slot in ("author", "year", "year_min", "year_max", "source_type", "title_contains"):
        assert slot in message


def test_unknown_slot_is_rejected_even_when_its_value_is_empty(catalog):
    with pytest.raises(CatalogError, match="'venue'"):
        count(catalog, {"venue": ""})


def test_every_lookup_rejects_unknown_slots(catalog):
    for call in (
        lambda: list_documents(catalog, {"nope": 1}),
        lambda: distinct_values(catalog, "year", {"nope": 1}),
    ):
        with pytest.raises(CatalogError, match="'nope'"):
            call()


def test_catalog_error_is_a_value_error():
    assert issubclass(CatalogError, ValueError)


@pytest.mark.parametrize("bad", ["2023", 2023, ["year"], 3.5, True])
def test_filters_must_be_an_object(catalog, bad):
    with pytest.raises(CatalogError, match="filters must be an object.*Valid filter slots"):
        count(catalog, bad)


@pytest.mark.parametrize("slot", ["year", "year_min", "year_max"])
@pytest.mark.parametrize("bad", ["last year", "20x3", True, 2023.5, [2023]])
def test_bad_year_value_names_the_slot(catalog, slot, bad):
    with pytest.raises(CatalogError, match=f"filters.{slot} must be a whole number such as 2023"):
        count(catalog, {slot: bad})


@pytest.mark.parametrize("slot", ["author", "source_type", "title_contains"])
@pytest.mark.parametrize("bad", [2023, ["a", "b"], {"name": "x"}])
def test_bad_text_value_names_the_slot(catalog, slot, bad):
    with pytest.raises(CatalogError, match=f"filters.{slot} must be a single string"):
        count(catalog, {slot: bad})


# --- list_documents ----------------------------------------------------------------------


def test_list_documents_default_is_everything_sorted_by_doc_id(catalog):
    result = list_documents(catalog)
    assert list(result) == ["summary", "n", "n_returned", "truncated", "documents"]
    assert result["n"] == result["n_returned"] == 6
    assert result["truncated"] is False
    assert _ids(result) == ["a-alpha", "b-beta", "c-gamma", "d-delta", "e-epsilon", "f-zeta"]
    assert result["summary"] == "6 of 6 documents in this document list (no filters given). All are listed."
    assert set(result["documents"][0]) == {"doc_id", "title", "authors", "year", "source_type", "url"}


def test_list_documents_filters_and_summary(catalog):
    result = list_documents(catalog, {"year": 2021})
    assert _ids(result) == ["b-beta", "c-gamma"]
    assert result["summary"] == "2 of 6 documents match year 2021. All are listed."


def test_list_documents_fields_keep_doc_id_and_order(catalog):
    result = list_documents(catalog, {"year": 2019}, fields=["year", "title", "year"])
    assert result["documents"] == [{"doc_id": "a-alpha", "year": "2019", "title": "Alpha Guide"}]


def test_fields_forgiving_single_string_and_empty(catalog):
    assert list_documents(catalog, fields="year")["documents"][0] == {
        "doc_id": "a-alpha",
        "year": "2019",
    }
    assert list_documents(catalog, fields=[]) == list_documents(catalog)
    assert list_documents(catalog, fields=None) == list_documents(catalog)


def test_unknown_field_is_rejected_and_lists_valid_ones(catalog):
    with pytest.raises(CatalogError) as caught:
        list_documents(catalog, fields=["title", "doi"])
    message = str(caught.value)
    assert "'doi'" in message
    for field in ("title", "authors", "year", "source_type", "url"):
        assert field in message
    with pytest.raises(CatalogError, match="fields must be a list"):
        list_documents(catalog, fields=[3])


def test_doc_id_in_fields_is_accepted_and_dropped(catalog):
    result = list_documents(catalog, {"year": 2019}, fields=["doc_id", "title"])
    assert result["documents"] == [{"doc_id": "a-alpha", "title": "Alpha Guide"}]
    assert list_documents(catalog, {"year": 2019}, fields="doc_id")["documents"] == [{"doc_id": "a-alpha"}]


def test_doc_id_with_an_unknown_field_still_fails_naming_only_the_unknown(catalog):
    with pytest.raises(CatalogError) as caught:
        list_documents(catalog, fields=["doc_id", "doi"])
    message = str(caught.value)
    assert "'doi'" in message
    assert "'doc_id'" not in message


def test_limit_truncates_but_n_is_the_full_count(catalog):
    result = list_documents(catalog, {"source_type": "paper"}, limit=2)
    assert result["n"] == 3
    assert result["n_returned"] == 2
    assert result["truncated"] is True
    assert _ids(result) == ["b-beta", "c-gamma"]
    assert result["summary"].startswith('3 of 6 documents match source type "paper".')
    assert "Only the first 2 are listed (limit 2); 3 is the full count." in result["summary"]


def test_limit_at_or_above_the_match_count_is_not_truncated(catalog):
    for limit in (3, 100):
        result = list_documents(catalog, {"source_type": "paper"}, limit=limit)
        assert (result["n"], result["n_returned"], result["truncated"]) == (3, 3, False)


def test_limit_forgiving_and_validated(catalog):
    assert list_documents(catalog, limit="2")["n_returned"] == 2
    for unset in (None, ""):
        assert list_documents(catalog, limit=unset)["n_returned"] == 6
    with pytest.raises(CatalogError, match="limit must be 1 or more.*count"):
        list_documents(catalog, limit=0)
    with pytest.raises(CatalogError, match="limit must be 1 or more"):
        list_documents(catalog, limit=-3)
    with pytest.raises(CatalogError, match="limit must be a whole number such as 10"):
        list_documents(catalog, limit="many")
    with pytest.raises(CatalogError, match="limit must be a whole number"):
        list_documents(catalog, limit=True)


def test_sort_by_year_both_directions_with_undated_last(catalog):
    asc = list_documents(catalog, sort="year")
    desc = list_documents(catalog, sort="year", sort_direction="desc")
    assert _ids(asc) == ["a-alpha", "b-beta", "c-gamma", "d-delta", "e-epsilon", "f-zeta"]
    # Ties (2023, 2021) keep doc_id ascending in descending order too; undated stays last.
    assert _ids(desc) == ["d-delta", "e-epsilon", "b-beta", "c-gamma", "a-alpha", "f-zeta"]


def test_sort_by_text_fields(catalog):
    by_title = list_documents(catalog, sort="title")
    assert _ids(by_title) == ["a-alpha", "b-beta", "d-delta", "c-gamma", "f-zeta", "e-epsilon"]
    by_title_desc = list_documents(catalog, sort="title", sort_direction="desc")
    assert _ids(by_title_desc) == ["f-zeta", "c-gamma", "d-delta", "b-beta", "a-alpha", "e-epsilon"]
    by_type = list_documents(catalog, sort="source_type")
    assert _ids(by_type) == ["b-beta", "c-gamma", "f-zeta", "a-alpha", "d-delta", "e-epsilon"]
    by_authors = list_documents(catalog, sort="authors")
    # "doe, jane" sorts before "doe, jane; roe, rick".
    assert _ids(by_authors)[:2] == ["b-beta", "a-alpha"]
    assert _ids(by_authors)[-1] == "e-epsilon"  # no authors: last
    by_url = list_documents(catalog, sort="url")
    assert _ids(by_url)[0] == "a-alpha"


def test_sort_by_doc_id_descending_and_numeric_years_sort_as_numbers(catalog, tmp_corpus):
    assert _ids(list_documents(catalog, sort="doc_id", sort_direction="desc"))[0] == "f-zeta"
    cfg = tmp_corpus()
    early = replace(cfg.documents[0], id="early", year="999")
    late = replace(cfg.documents[0], id="late", year="2023")
    mixed = build_catalog(replace(cfg, documents=[late, early]))
    assert _ids(list_documents(mixed, sort="year")) == ["early", "late"]


def test_sort_with_a_limit_sorts_before_cutting(catalog):
    newest = list_documents(catalog, sort="year", sort_direction="desc", limit=1)
    assert _ids(newest) == ["d-delta"]
    assert newest["n"] == 6 and newest["truncated"] is True


def test_sort_forgiving_and_validated(catalog):
    assert list_documents(catalog, sort="", sort_direction="") == list_documents(catalog)
    assert list_documents(catalog, sort=None, sort_direction=None) == list_documents(catalog)
    with pytest.raises(CatalogError) as caught:
        list_documents(catalog, sort="venue")
    for name in ("'venue'", "doc_id", "title", "authors", "year", "source_type", "url"):
        assert name in str(caught.value)
    with pytest.raises(CatalogError, match="sort_direction must be 'asc' or 'desc'"):
        list_documents(catalog, sort="year", sort_direction="down")
    with pytest.raises(CatalogError, match="sort_direction must be 'asc' or 'desc'"):
        list_documents(catalog, sort_direction="down")
    with pytest.raises(CatalogError, match="sort must be a single string"):
        list_documents(catalog, sort=["year"])


def test_list_documents_zero_matches(catalog):
    result = list_documents(catalog, {"year": 2030})
    assert result == {
        "summary": "No documents in this list match year 2030 (0 of 6).",
        "n": 0,
        "n_returned": 0,
        "truncated": False,
        "documents": [],
    }


def test_list_documents_one_match_uses_singular_verb(catalog):
    assert list_documents(catalog, {"year": 2019})["summary"] == (
        "1 of 6 documents matches year 2019. All are listed."
    )


# --- distinct_values ---------------------------------------------------------------------


def test_distinct_authors_are_strings_ordered_by_count_then_value(catalog):
    result = distinct_values(catalog, "author")
    assert list(result) == [
        "summary", "dimension", "n_values", "n_matched", "n_domain", "values",
    ]  # fmt: skip
    assert result["dimension"] == "author"
    assert result["values"] == [
        {"value": "Doe, Jane", "count": 2},
        {"value": "Poe, Ann", "count": 2},
        {"value": "Roe, Rick", "count": 2},
        {"value": "Doe, J.", "count": 1},
    ]
    assert (result["n_values"], result["n_matched"], result["n_domain"]) == (4, 6, 6)
    assert result["summary"].startswith("4 distinct author strings across 6 of 6 documents.")
    assert "two spellings of one person count twice" in result["summary"]
    assert "1 document of the 6 matched has no author string recorded." in result["summary"]


def test_distinct_author_counts_a_repeated_string_once_per_document(tmp_corpus):
    cfg = tmp_corpus()
    twice = replace(cfg.documents[0], authors=["Doe, Jane", "Doe, Jane", " "])
    result = distinct_values(build_catalog(replace(cfg, documents=[twice])), "author")
    assert result["values"] == [{"value": "Doe, Jane", "count": 1}]


def test_distinct_years_source_types_and_titles(catalog):
    years = distinct_values(catalog, "year")
    assert years["values"] == [
        {"value": "2021", "count": 2},
        {"value": "2023", "count": 2},
        {"value": "2019", "count": 1},
    ]
    assert years["summary"] == (
        "3 distinct years across 6 of 6 documents. 1 document of the 6 matched has no year recorded."
    )
    types = distinct_values(catalog, "source_type")
    assert types["values"] == [
        {"value": "paper", "count": 3},
        {"value": "report", "count": 2},
        {"value": "web_page", "count": 1},
    ]
    assert types["summary"] == "3 distinct source types across 6 of 6 documents."
    titles = distinct_values(catalog, "title")
    assert titles["n_values"] == 5  # one document has no title
    assert titles["values"][0] == {"value": "Alpha Guide", "count": 1}
    assert "no title recorded" in titles["summary"]


def test_distinct_values_with_filters(catalog):
    result = distinct_values(catalog, "author", {"year": 2021})
    assert result["values"] == [
        {"value": "Doe, J.", "count": 1},
        {"value": "Doe, Jane", "count": 1},
        {"value": "Poe, Ann", "count": 1},
    ]
    assert (result["n_matched"], result["n_domain"]) == (2, 6)
    assert result["summary"].startswith(
        "3 distinct author strings across 2 of 6 documents matching year 2021."
    )
    only_one = distinct_values(catalog, "year", {"source_type": "report"})
    assert only_one["summary"] == "2 distinct years across 2 of 6 documents matching source type \"report\"."
    single = distinct_values(catalog, "year", {"year": 2019})
    assert single["summary"] == "1 distinct year across 1 of 6 documents matching year 2019."


def test_distinct_values_zero_matches(catalog):
    result = distinct_values(catalog, "author", {"year": 2030})
    assert result["n_values"] == result["n_matched"] == 0
    assert result["values"] == []
    assert result["summary"] == (
        "No documents in this list match year 2030 (0 of 6), so there are no author strings to list."
    )


def test_distinct_values_forgiving_dimension_and_filters(catalog):
    assert distinct_values(catalog, " year ", None) == distinct_values(catalog, "year", {})


def test_unknown_dimension_is_rejected_and_lists_valid_ones(catalog):
    for bad in ("venue", "", None, 3, ["year"]):
        with pytest.raises(CatalogError) as caught:
            distinct_values(catalog, bad)
        message = str(caught.value)
        assert "Unknown dimension" in message
        for dim in ("author", "year", "source_type", "title"):
            assert dim in message


# --- get_record --------------------------------------------------------------------------


def test_get_record(catalog):
    result = get_record(catalog, "a-alpha")
    assert list(result) == ["summary", "record"]
    assert result["summary"] == 'Record for a-alpha: "Alpha Guide" (2019).'
    assert result["record"] == {
        "doc_id": "a-alpha",
        "title": "Alpha Guide",
        "authors": ["Doe, Jane", "Roe, Rick"],
        "year": "2019",
        "source_type": "report",
        "url": "https://x/a",
    }
    assert get_record(catalog, "  b-beta ")["record"]["doc_id"] == "b-beta"


def test_get_record_with_missing_title_and_year(catalog):
    assert get_record(catalog, "e-epsilon")["summary"] == "Record for e-epsilon: (no title) (2023)."
    assert get_record(catalog, "f-zeta")["summary"] == 'Record for f-zeta: "Zeta".'
    assert get_record(catalog, "f-zeta")["record"]["year"] is None


def test_get_record_unknown_id_is_an_error_that_lists_ids_and_claims_nothing_else(catalog):
    with pytest.raises(CatalogError) as caught:
        get_record(catalog, "a-alfa")
    message = str(caught.value)
    assert message.startswith("No document with the id 'a-alfa' is in this document list.")
    assert "Valid ids: a-alpha, b-beta, c-gamma, d-delta, e-epsilon, f-zeta." in message
    assert "exist" not in message  # says nothing about the world


def test_get_record_id_matching_is_exact(catalog):
    with pytest.raises(CatalogError, match="No document with the id 'A-ALPHA'"):
        get_record(catalog, "A-ALPHA")


@pytest.mark.parametrize("bad", ["", "   ", None, 7])
def test_get_record_bad_argument(catalog, bad):
    with pytest.raises(CatalogError, match="doc_id must be a non-empty string"):
        get_record(catalog, bad)


def test_get_record_error_bounds_the_id_list(demo_config):
    many = [_spec(f"doc-{i:03d}", f"T{i}", [], "2020", "paper") for i in range(60)]
    big = build_catalog(replace(demo_config, documents=many))
    with pytest.raises(CatalogError) as caught:
        get_record(big, "missing")
    message = str(caught.value)
    assert "first 50 of 60" in message
    assert "doc-049" in message
    assert "doc-050" not in message


# --- describe ----------------------------------------------------------------------------


def test_describe(catalog):
    result = describe(catalog)
    assert list(result) == ["summary", "n_documents", "years", "source_types", "n_author_strings"]
    assert result["n_documents"] == 6
    assert result["years"] == ["2019", "2021", "2023"]
    assert result["source_types"] == ["paper", "report", "web_page"]
    assert result["n_author_strings"] == 4
    assert result["summary"] == (
        "This document list has 6 documents, years 2019 to 2023, 3 source types and 4 author strings."
    )


def test_describe_singular_and_empty_cases(tmp_corpus):
    tiny = describe(build_catalog(tmp_corpus()))
    assert tiny["n_documents"] == 1
    assert tiny["years"] == []
    assert tiny["summary"] == (
        "This document list has 1 document, no years recorded, 1 source type and 0 author strings."
    )
    cfg = tmp_corpus()
    one_year = replace(cfg.documents[0], year="2024", authors=["A"])
    result = describe(build_catalog(replace(cfg, documents=[one_year])))
    assert result["summary"] == (
        "This document list has 1 document, year 2024, 1 source type and 1 author string."
    )


def test_results_are_plain_json_values(catalog):
    import json

    for result in (
        count(catalog, {"year": 2021}),
        list_documents(catalog),
        distinct_values(catalog, "author"),
        get_record(catalog, "a-alpha"),
        describe(catalog),
    ):
        assert json.loads(json.dumps(result)) == result
