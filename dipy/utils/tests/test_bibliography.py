from pathlib import Path
import re

import pytest

from dipy.data import DATA_DIR
from dipy.utils.bibliography import cited_keys, format_entry, format_references


@pytest.mark.parametrize(
    "doc, expected",
    [
        (None, set()),
        ("No citation here.", set()),
        ("See :footcite:`Aganj2009`.", {"Aganj2009"}),
        (
            "See :footcite:p:`Aganj2009` and :footcite:t:`Avram2015`.",
            {"Aganj2009", "Avram2015"},
        ),
        ("See :footcite:`Aganj2009, Avram2015`.", {"Aganj2009", "Avram2015"}),
    ],
)
def test_cited_keys(doc, expected):
    assert cited_keys(doc) == expected


@pytest.mark.parametrize(
    "fields, expected",
    [
        ({}, ""),
        ({"title": "A title"}, "A title."),
        ({"author": "Doe, J.", "title": "Title"}, "Doe, J. Title."),
        ({"year": "2001", "title": "Title"}, "(2001). Title."),
        (
            {
                "author": "Doe, J. and Roe, R. and Poe, P. and Moe, M.",
                "year": "2001",
                "title": "Title",
            },
            "Doe, J. et al. (2001). Title.",
        ),
        (
            {"author": "Doe, J. and Roe, R. and Poe, P.", "title": "Title"},
            "Doe, J., Roe, R., Poe, P. Title.",
        ),
        ({"title": "Title", "journal": "A Journal"}, "Title. A Journal."),
        ({"title": "Title", "booktitle": "A Book"}, "Title. A Book."),
        ({"title": "Title", "howpublished": "A Site"}, "Title. A Site."),
        ({"title": "Title", "school": "A University"}, "Title. A University."),
        ({"title": "Title", "publisher": "A Publisher"}, "Title. A Publisher."),
        (
            {"title": "Title", "publisher": "A Publisher", "journal": "A Journal"},
            "Title. A Journal.",
        ),
        (
            {"title": "Title", "url": "https://example.org/a\\_b"},
            "Title. https://example.org/a_b",
        ),
    ],
)
def test_format_entry(fields, expected):
    assert format_entry(fields) == expected


def test_format_references():
    (entry,) = format_references({"Aganj2010"})
    assert "Aganj" in entry
    assert "(2010)" in entry
    assert "Reconstruction of the orientation distribution function" in entry


def test_format_every_bibliography_entry():
    text = (Path(DATA_DIR) / "references.bib").read_text(encoding="utf-8")
    keys = re.findall(r"^@\w+\{([^,\s]+),$", text, re.MULTILINE)
    assert len(keys) == len(re.findall(r"^@\w+\{", text, re.MULTILINE))

    for entry in format_references(keys):
        assert not re.search(r"[\\{}$]|\.\.|[?!]\.", entry), entry


@pytest.mark.parametrize(
    "key, present, absent",
    [
        (
            "Chigurupati2024",
            (
                "style transfer and nonrigid registration. Proceedings of the "
                "International Society for Magnetic Resonance in Medicine (ISMRM)."
            ),
            "",
        ),
        (
            "Tuch2002",
            "Massachusetts Institute of Technology. http://hdl.handle.net/1721.1/8348",
            "",
        ),
        ("Amirbekian2016", "University of California San Francisco.", "http"),
        ("Rheault2015", "Francois Rheault", "\\"),
    ],
)
def test_format_references_of_unusual_entries(key, present, absent):
    (entry,) = format_references({key})
    assert present in entry
    if absent:
        assert absent not in entry


def test_format_references_skips_unknown_keys():
    (entry,) = format_references({"NoSuchKey2099", "Aganj2010"})
    assert "Aganj" in entry
