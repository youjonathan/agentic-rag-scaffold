"""Chunking: one paragraph = one passage, in document order. No merging.

Paragraphs are the natural unit of retrieval: a passage that is a whole thought cites well.
Only a paragraph longer than `max_tokens` is split, on token boundaries. `max_tokens` is
counted in tiktoken `cl100k_base` tokens, which is exactly the unit of OpenAI's embedding
models; a local model counts in its own tokens, so for it the setup file's cap is set with a
margin and `embeddings.py` checks every text against the model's own limit before embedding.
Short paragraphs stay short: fixing fragments is the parser's job, not a merge step here.

Every passage, including each piece of a split paragraph, gets its own `chunk_order`, so
sorting by it always gives document order. Passage ids are deterministic,
`{document_id}_s{section_order}_c{chunk_order}` (`_p{n}` is added to the pieces of a split
paragraph, to show which piece it is), so ingesting the same file twice writes the same ids.
"""

import functools

import tiktoken

from agentic_rag.config import DocumentSpec
from agentic_rag.ingest.parse import ParsedDocument


@functools.cache
def _encoder() -> tiktoken.Encoding:
    """The `cl100k_base` encoding, loaded on first use. tiktoken fetches its file the first
    time it is needed on a machine and caches it, so importing this module never touches
    the network."""
    return tiktoken.get_encoding("cl100k_base")


def split_to_cap(text: str, max_tokens: int) -> list[str]:
    """Hard-split text into pieces of at most `max_tokens` tokens, on token boundaries."""
    tokens = _encoder().encode(text)
    return [
        _encoder().decode(tokens[start : start + max_tokens])
        for start in range(0, len(tokens), max_tokens)
    ]


def chunk_document(parsed: ParsedDocument, spec: DocumentSpec, max_tokens: int) -> list[dict]:
    """The passage dicts of one parsed document. Each carries the document's metadata from its
    `DocumentSpec`; page keys appear only when the paragraph came from a source with pages."""
    meta = {
        "document_id": spec.id,
        "title": spec.title,
        "authors": spec.authors,
        "year": spec.year,
        "url": spec.url,
        "source_type": spec.source_type,
    }
    passages: list[dict] = []
    chunk_order = 0
    for section_order, section in enumerate(parsed.sections):
        for paragraph in section.paragraphs:
            if not paragraph.text.strip():
                continue
            base = {**meta, "section": section.heading, "section_order": section_order}
            if paragraph.pages is not None:
                base["pdf_page_start"] = paragraph.pages.start
                base["pdf_page_end"] = paragraph.pages.end
                if paragraph.pages.printed_start is not None:
                    base["printed_page_start"] = paragraph.pages.printed_start
                    base["printed_page_end"] = paragraph.pages.printed_end
            pieces = split_to_cap(paragraph.text, max_tokens)
            for piece_number, piece in enumerate(pieces):
                chunk_id = f"{spec.id}_s{section_order}_c{chunk_order}"
                if len(pieces) > 1:
                    chunk_id += f"_p{piece_number}"
                # An unsplit paragraph keeps its exact text, not a decode of its tokens.
                text = paragraph.text if len(pieces) == 1 else piece
                passages.append(
                    {**base, "chunk_order": chunk_order, "chunk_id": chunk_id, "chunk_text": text}
                )
                chunk_order += 1
    return passages
