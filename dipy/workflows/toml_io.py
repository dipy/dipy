"""Write pipeline configurations as TOML text.

``tomllib`` only reads TOML; these helpers write the subset the ``dipy_auto``
configurations use, so that the text parses back to the same values. The
module imports no workflow module, so that any of them can use it.
"""

from datetime import date, time as clock_time
import json
import os
import re

import numpy as np


def toml_key(*, key):
    """Write a TOML key, quoting it when it is not a bare key.

    Parameters
    ----------
    key : str
        Key to write.

    Returns
    -------
    str
        The key in TOML syntax.
    """
    key = str(key)
    if re.fullmatch(r"[A-Za-z0-9_-]+", key):
        return key
    return toml_value(value=key)


def toml_value(*, value):
    """Write a value in TOML syntax.

    Strings become basic strings, lists and tuples arrays and dictionaries
    inline tables. ``None`` has no TOML counterpart: it is dropped from
    arrays and tables, and :func:`format_toml_config` skips keys holding it.

    Parameters
    ----------
    value : bool, int, float, str, os.PathLike, date, time, list, tuple or dict
        Value to write. Dates and times, which ``tomllib`` reads from TOML
        date-time literals, are written back as such literals.

    Returns
    -------
    str
        The value in TOML syntax.

    Raises
    ------
    TypeError
        If the value has no TOML representation.
    """
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        value = float(value)
        if np.isnan(value):
            return "nan"
        if np.isinf(value):
            return "inf" if value > 0 else "-inf"
        return repr(value)
    if isinstance(value, (str, os.PathLike)):
        # JSON escapes are a subset of TOML basic string escapes, apart from
        # DEL, which TOML forbids unescaped.
        return json.dumps(os.fspath(value), ensure_ascii=False).replace(
            "\x7f", "\\u007F"
        )
    if isinstance(value, clock_time) and value.utcoffset() is not None:
        raise TypeError(f"TOML has no time of day with an offset: {value!r}")
    if isinstance(value, (date, clock_time)):
        return value.isoformat()
    if isinstance(value, (list, tuple)):
        items = [toml_value(value=item) for item in value if item is not None]
        return f"[{', '.join(items)}]"
    if isinstance(value, dict):
        items = [
            f"{toml_key(key=key)} = {toml_value(value=item)}"
            for key, item in value.items()
            if item is not None
        ]
        return f"{{ {', '.join(items)} }}" if items else "{}"
    raise TypeError(f"Cannot write a {type(value).__name__} value to TOML: {value!r}")


def toml_entries(*, table, first=()):
    """Write the ``key = value`` lines of a table.

    Parameters
    ----------
    table : dict
        Table to write. Keys holding ``None`` are skipped.
    first : sequence of str
        Keys written before the others, when present.

    Returns
    -------
    list of str
        One line per key.
    """
    keys = [key for key in first if key in table]
    keys += [key for key in table if key not in keys]
    return [
        f"{toml_key(key=key)} = {toml_value(value=table[key])}"
        for key in keys
        if table[key] is not None
    ]


def format_toml_config(config):
    """Format configuration as readable TOML string.

    Top-level dictionaries become ``[table]`` sections, ``[General]`` and
    ``[io]`` first, and lists of dictionaries become arrays of tables, such
    as the ``[[pipeline]]`` sections whose ``name`` and ``cli`` are written
    first. A dictionary inside a top-level table becomes a ``[table.key]``
    sub-table, such as ``[qc_rules.dipy_track]``; deeper ones, and those
    inside arrays of tables, are written as inline tables, so that the
    output always parses back to ``config``, ``None`` values aside.

    Parameters
    ----------
    config : dict
        Configuration dictionary.

    Returns
    -------
    str
        Formatted TOML string.
    """

    def is_table_array(value):
        return (
            isinstance(value, list)
            and bool(value)
            and all(isinstance(item, dict) for item in value)
        )

    plain = {
        key: value
        for key, value in config.items()
        if not isinstance(value, dict) and not is_table_array(value)
    }
    tables = [key for key in ("General", "io") if isinstance(config.get(key), dict)]
    tables += [
        key
        for key, value in config.items()
        if isinstance(value, dict) and key not in tables
    ]
    arrays = [key for key, value in config.items() if is_table_array(value)]

    lines = toml_entries(table=plain)
    if lines:
        lines.append("")

    for key in tables:
        entries = {k: v for k, v in config[key].items() if not isinstance(v, dict)}
        if entries or not config[key]:
            lines.append(f"[{toml_key(key=key)}]")
            lines.extend(toml_entries(table=entries))
            lines.append("")
        for sub, table in config[key].items():
            if isinstance(table, dict):
                lines.append(f"[{toml_key(key=key)}.{toml_key(key=sub)}]")
                lines.extend(toml_entries(table=table))
                lines.append("")

    for key in arrays:
        for item in config[key]:
            lines.append(f"[[{toml_key(key=key)}]]")
            lines.extend(toml_entries(table=item, first=("name", "cli")))
            lines.append("")

    return "\n".join(lines)
