from functools import cache
from pathlib import Path
import re

_BIBLIOGRAPHY = (
    Path(__file__).resolve().parents[1] / "data" / "files" / "references.bib"
)
_FOOTCITE = re.compile(r":footcite:(?:[pt]:)?`([^`]+)`")
_ENTRY = re.compile(r"^@\w+\{([^,\s]+),\n(.*?)\n\}", re.DOTALL | re.MULTILINE)
_FIELD_START = re.compile(r"(\w+)\s*=\s*\{")
_VENUES = ("journal", "booktitle", "howpublished", "school", "publisher")
_ACCENT = re.compile(r"\\(?:['\"`^~=.]|[cuvHkr](?=[\s{]))\s*(?:\{(\w)\}|(\w))")
_LETTERS = {r"\o{}": "ø", r"{\o}": "ø", r"\O{}": "Ø", r"{\O}": "Ø", r"$\ast$": "*"}


def cited_keys(doc):
    """Return the bibliography keys cited with ``footcite`` in a docstring.

    Parameters
    ----------
    doc : str or None
        Docstring to search.

    Returns
    -------
    set of str
        Cited keys.
    """
    return {
        key.strip() for keys in _FOOTCITE.findall(doc or "") for key in keys.split(",")
    }


def _parse_fields(body):
    """Split a BibTeX entry body into a dict of its brace-delimited fields.

    Parameters
    ----------
    body : str
        Text of the entry after its key.

    Returns
    -------
    dict
        Field name to value.
    """
    fields = {}
    pos = 0
    while match := _FIELD_START.search(body, pos):
        depth, pos = 1, match.end()
        while depth:
            depth += (body[pos] == "{") - (body[pos] == "}")
            pos += 1
        fields[match.group(1)] = " ".join(body[match.end() : pos - 1].split())
    return fields


@cache
def _load_bibliography():
    """Parse the bibliography file into a dict of its entries' fields."""
    text = _BIBLIOGRAPHY.read_text(encoding="utf-8")
    return {key: _parse_fields(body) for key, body in _ENTRY.findall(text)}


def _plain(text):
    """Strip BibTeX accents, math and braces from a field value.

    Parameters
    ----------
    text : str
        Field value.

    Returns
    -------
    str
        Plain text.
    """
    for latex, letter in _LETTERS.items():
        text = text.replace(latex, letter)
    text = _ACCENT.sub(lambda m: m[1] or m[2], text).replace("\\&", "&")
    return text.replace("$", "").replace("{", "").replace("}", "")


def _sentence(text):
    """End a field with a period unless it has end punctuation.

    Parameters
    ----------
    text : str
        Plain-text field.

    Returns
    -------
    str
        Punctuated text.
    """
    return text if text.endswith((".", "?", "!")) else f"{text}."


def format_entry(fields):
    """Format the fields of one bibliography entry as a plain text citation.

    Parameters
    ----------
    fields : dict
        BibTeX field name to value.

    Returns
    -------
    str
        Citation; empty when the entry has no author, year, title, venue or url.
    """
    authors = [_plain(a) for a in re.split(r"\s+and\s+", fields.get("author", "")) if a]
    if len(authors) > 3:
        authors = [f"{authors[0]} et al."]
    byline = ", ".join(authors)
    if "year" in fields:
        byline = f"{byline} ({fields['year']})".strip()
    parts = [_sentence(byline)] if byline else []
    if "title" in fields:
        parts.append(_sentence(_plain(fields["title"])))
    venue = next((fields[n] for n in _VENUES if n in fields), "")
    if venue:
        parts.append(_sentence(_plain(venue)))
    if fields.get("url"):
        parts.append(fields["url"].replace("\\_", "_"))
    return " ".join(parts)


def format_references(keys):
    """Format bibliography entries as plain text citations.

    Parameters
    ----------
    keys : iterable of str
        Keys of ``dipy/data/files/references.bib``.

    Returns
    -------
    list of str
        One citation per key, sorted by key; keys missing from the bibliography
        are skipped.
    """
    bibliography = _load_bibliography()
    entries = (format_entry(bibliography[k]) for k in sorted(keys) if k in bibliography)
    return [entry for entry in entries if entry]
