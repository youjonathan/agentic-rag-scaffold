"""Ingestion: parse each document, cut it into passages, embed them and write them to Qdrant.

`parse.py` reads a file into sections of paragraphs, `chunk.py` turns paragraphs into
passage dicts, and `pipeline.py` runs the whole path for one setup file.
"""
