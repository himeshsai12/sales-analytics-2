"""Turn uploaded bytes (Excel, CSV, SQL dump, SQLite, XML) into named DataFrames."""
from __future__ import annotations

import csv
import io
import os
import re
import sqlite3
import tempfile
import xml.etree.ElementTree as ET
from collections import OrderedDict

import pandas as pd

from . import detector

MAX_ROWS = 1_000_000


class ParseError(Exception):
    """Raised with a message that is safe to show to the user."""


def parse_file(name: str, data: bytes, header: str = "auto") -> tuple[dict[str, pd.DataFrame], list[str]]:
    """Return ({table_name: dataframe}, warnings) for one uploaded file.

    header: 'auto' scores the first rows, 'header' forces the first row, 'none' forces col_0..col_n.
    Each frame carries the decision in `frame.attrs["header"]`.
    """
    if not data:
        raise ParseError(f"{name} is empty.")
    ext = os.path.splitext(name)[1].lower()
    notes: list[str] = []
    try:
        if data.startswith(b"SQLite format 3\x00"):
            tables = _parse_sqlite(data, notes)
        elif ext in (".db", ".sqlite", ".sqlite3"):
            raise ParseError(f"{name} is not a valid SQLite database.")
        elif ext in (".xlsx", ".xlsm", ".xls"):
            tables = _parse_excel(data, notes, header)
        elif ext in (".csv", ".tsv", ".txt"):
            tables = _parse_csv(data, header)
        elif ext == ".sql":
            tables = parse_sql_dump(_decode(data), notes)
        elif ext == ".xml":
            tables = _parse_xml(data)
        else:
            raise ParseError(f"Unsupported file type: {ext or name}")
    except ParseError:
        raise
    except Exception as exc:  # corrupted or password-protected files land here
        raise ParseError(f"Could not read {name}: {exc}") from exc

    result = OrderedDict()
    for table, df in tables.items():
        if df is None or df.dropna(how="all").empty:
            notes.append(f"Skipped empty table '{table}' in {name}.")
            continue
        if len(df) > MAX_ROWS:
            notes.append(f"'{table}' was cut to the first {MAX_ROWS:,} rows.")
            df = df.head(MAX_ROWS)
        if "header" not in df.attrs:  # SQL, SQLite and XML
            df = _check_schema_names(df, header)
        result[table] = df.reset_index(drop=True)
    if not result:
        raise ParseError(f"{name} contains no data rows.")
    return result, notes


def _decode(data: bytes) -> str:
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16")
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1")


# ---------------------------------------------------------------- Excel / CSV
def _parse_excel(data: bytes, notes: list[str], header: str) -> dict[str, pd.DataFrame]:
    # Trust the file's magic bytes rather than its extension.
    if data.startswith(b"PK"):
        engine = "openpyxl"
    elif data.startswith(b"\xd0\xcf\x11\xe0"):
        engine = "xlrd"
    else:  # many "xls" exports are really delimited text
        notes.append("The file is not a real Excel workbook, so it was read as delimited text.")
        return _parse_csv(data, header)
    sheets = pd.read_excel(io.BytesIO(data), sheet_name=None, header=None, engine=engine)
    return {str(name): detector.build_table(df.astype(object).values.tolist(), header)
            for name, df in sheets.items()}


def _parse_csv(data: bytes, header: str = "auto") -> dict[str, pd.DataFrame]:
    text = _decode(data)
    sample = text[:20000]
    lines = [ln for ln in sample.splitlines() if ln.strip()][:20]
    delimiter = max(",;\t|", key=lambda d: sorted(ln.count(d) for ln in lines)[len(lines) // 2]) if lines else ","
    rows = list(csv.reader(io.StringIO(text, newline=""), delimiter=delimiter))
    return {"data": detector.build_table(rows, header)}


def _check_schema_names(df: pd.DataFrame, header: str) -> pd.DataFrame:
    """Column names from SQL/XML are trusted unless they are placeholders such as column_1 or 0."""
    generic = [bool(re.fullmatch(r"(column|col|c|field|f)?_?\d+(\.\d+)*", str(c), re.I)) for c in df.columns]
    if sum(generic) >= 0.6 * len(generic):
        rows = df.astype(object).values.tolist()
        rebuilt = detector.build_table(rows, header)
        if rebuilt is not None and not rebuilt.empty:
            return rebuilt
    out = detector.mask_missing(df)
    out.attrs["header"] = {"detected": True, "row": None, "score": 100,
                           "reasons": ["column names come from the file's structure"]}
    return out


# ---------------------------------------------------------------------- SQLite
def _parse_sqlite(data: bytes, notes: list[str]) -> dict[str, pd.DataFrame]:
    handle, path = tempfile.mkstemp(suffix=".db")
    os.close(handle)
    try:
        with open(path, "wb") as fh:
            fh.write(data)
        con = sqlite3.connect(path)
        con.text_factory = lambda b: b.decode("utf-8", errors="replace")
        con.execute("PRAGMA query_only = ON")
        try:
            names = [r[0] for r in con.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table','view') "
                "AND name NOT LIKE 'sqlite_%' ORDER BY type, name")]
            tables = OrderedDict()
            for name in names:
                quoted = '"' + name.replace('"', '""') + '"'
                try:
                    tables[name] = pd.read_sql_query(f"SELECT * FROM {quoted} LIMIT {MAX_ROWS}", con)
                except Exception as exc:
                    notes.append(f"Could not read '{name}': {exc}")
            return tables
        finally:
            con.close()
    finally:
        os.unlink(path)


# -------------------------------------------------------------------- SQL dump
def _tokenizer(backslash_escapes: bool) -> re.Pattern:
    string = (r"'[^'\\]*(?:(?:\\.|'')[^'\\]*)*'" if backslash_escapes else r"'[^']*(?:''[^']*)*'")
    return re.compile(
        rf"(?P<comment>--[^\n]*|\#[^\n]*|/\*.*?\*/)|(?P<string>{string})"
        r'|(?P<ident>`[^`]*`|"[^"]*(?:""[^"]*)*"|\[[^\]\n]*\])'
        r"|(?P<punct>[(),;])|(?P<space>\s+)|(?P<word>[^\s(),;'\"`\[#/-]+|.)", re.S)


_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "0": "\0"}


def _unquote_string(token: str, backslash: bool) -> str:
    body = token[1:-1]
    if not backslash:
        return body.replace("''", "'")
    return re.sub(r"\\(.)|''", lambda m: "'" if m.group(1) is None else _ESCAPES.get(m.group(1), m.group(1)),
                  body, flags=re.S)


def _clean_ident(token: str) -> str:
    return token.strip().strip('`"[]')


class _Stream:
    def __init__(self, text: str, backslash: bool):
        pattern = _tokenizer(backslash)
        self._it = ((m.lastgroup, m.group()) for m in pattern.finditer(text)
                    if m.lastgroup not in ("comment", "space"))
        self._next = None

    def peek(self):
        if self._next is None:
            self._next = next(self._it, ("eof", ""))
        return self._next

    def pop(self):
        token = self.peek()
        self._next = None
        return token


def _read_name(stream: _Stream) -> str:
    """Read `schema`.`table` or schema.table and return the table part."""
    parts = []
    while True:
        kind, value = stream.peek()
        if kind in ("word", "ident"):
            stream.pop()
            parts.append(value)
            nxt_kind, nxt = stream.peek()
            if value.endswith(".") or (nxt_kind == "word" and nxt.startswith(".")):
                continue
        break
    joined = "".join(parts)
    pieces = [p for p in re.split(r"\.(?![^\[`\"]*[\]`\"]\s*$)", joined) if p]
    return _clean_ident(pieces[-1]) if pieces else ""


def _read_group(stream: _Stream) -> list[list[tuple[str, str]]]:
    """Consume '( ... )' and split it on top-level commas."""
    stream.pop()  # "("
    depth, items, current = 0, [], []
    while True:
        kind, value = stream.pop()
        if kind == "eof":
            return []  # truncated dump: drop the incomplete tuple
        if value == "(" and kind == "punct":
            depth += 1
        elif value == ")" and kind == "punct":
            if depth == 0:
                items.append(current)
                return items
            depth -= 1
        elif value == "," and kind == "punct" and depth == 0:
            items.append(current)
            current = []
            continue
        current.append((kind, value))


def _sql_value(tokens: list[tuple[str, str]], backslash: bool):
    if not tokens:
        return None
    if len(tokens) == 1:
        kind, value = tokens[0]
        if kind == "string":
            return _unquote_string(value, backslash)
        if value.upper() in ("NULL", "DEFAULT"):
            return None
    for kind, value in tokens:  # N'x', CAST('x' AS DATE), TO_DATE('x', 'fmt')
        if kind == "string":
            return _unquote_string(value, backslash)
    text = "".join(v for _, v in tokens)
    try:
        return int(text)
    except ValueError:
        try:
            return float(text)
        except ValueError:
            return text


def _extract_copy_blocks(text: str, store: dict) -> str:
    """PostgreSQL 'COPY table (cols) FROM stdin;' blocks."""
    pattern = re.compile(r"^COPY\s+([^\s(]+)\s*\(([^)]*)\)\s+FROM\s+stdin;\s*?\n(.*?)^\\\.\s*?$",
                         re.I | re.M | re.S)
    unescape = lambda s: None if s == r"\N" else re.sub(
        r"\\(.)", lambda m: _ESCAPES.get(m.group(1), m.group(1)), s)

    def handle(match):
        table = _clean_ident(match.group(1).split(".")[-1])
        cols = [_clean_ident(c) for c in match.group(2).split(",")]
        entry = store.setdefault(table, {"columns": cols, "rows": []})
        for line in match.group(3).splitlines():
            values = [unescape(v) for v in line.split("\t")]
            if len(values) == len(cols):
                entry["rows"].append(dict(zip(cols, values)))
        return ""

    return pattern.sub(handle, text)


def parse_sql_dump(text: str, notes: list[str]) -> dict[str, pd.DataFrame]:
    """Read CREATE TABLE + INSERT/REPLACE statements. Nothing is ever executed."""
    store: dict[str, dict] = OrderedDict()
    schemas: dict[str, list[str]] = {}
    text = _extract_copy_blocks(text, store)
    backslash = bool(re.search(r"ENGINE\s*=|MySQL dump|MariaDB|`|\\'", text))
    stream = _Stream(text, backslash)
    skipped = 0

    while True:
        kind, value = stream.pop()
        if kind == "eof":
            break
        word = value.upper() if kind == "word" else ""
        if word == "CREATE":
            while stream.peek()[1].upper() in ("OR", "REPLACE", "TEMP", "TEMPORARY", "UNLOGGED", "GLOBAL"):
                stream.pop()
            if stream.peek()[1].upper() != "TABLE":
                continue
            stream.pop()
            while stream.peek()[1].upper() in ("IF", "NOT", "EXISTS"):
                stream.pop()
            table = _read_name(stream)
            if stream.peek()[1] != "(":
                continue
            columns = []
            for item in _read_group(stream):
                if not item:
                    continue
                first_kind, first = item[0]
                if first_kind == "word" and first.upper() in (
                        "PRIMARY", "KEY", "FOREIGN", "UNIQUE", "CONSTRAINT", "INDEX", "CHECK", "FULLTEXT"):
                    continue
                columns.append(_clean_ident(first))
            schemas[table.lower()] = columns
        elif word in ("INSERT", "REPLACE"):
            while stream.peek()[1].upper() in ("IGNORE", "LOW_PRIORITY", "DELAYED", "HIGH_PRIORITY", "OR", "REPLACE"):
                stream.pop()
            if stream.peek()[1].upper() != "INTO":
                continue
            stream.pop()
            table = _read_name(stream)
            columns = None
            if stream.peek()[1] == "(":
                columns = [_clean_ident("".join(v for _, v in item)) for item in _read_group(stream)]
            if stream.peek()[1].upper() not in ("VALUES", "VALUE"):
                continue  # INSERT ... SELECT cannot be evaluated offline
            stream.pop()
            while stream.peek()[1] == "(":
                values = [_sql_value(item, backslash) for item in _read_group(stream)]
                if not values:
                    break
                cols = columns or schemas.get(table.lower())
                if not cols or len(cols) != len(values):
                    if columns or cols:
                        skipped += 1
                        cols = None
                    if cols is None:
                        cols = [f"column_{i + 1}" for i in range(len(values))]
                entry = store.setdefault(table, {"columns": list(cols), "rows": []})
                entry["rows"].append(dict(zip(cols, values)))
                if stream.peek()[1] == ",":
                    stream.pop()
                else:
                    break

    if skipped:
        notes.append(f"{skipped} SQL row(s) had a different number of values than columns.")
    if not store:
        raise ParseError("No INSERT INTO ... VALUES or COPY data was found in the SQL file.")
    return {table: pd.DataFrame(entry["rows"]) for table, entry in store.items()}


# ------------------------------------------------------------------------- XML
def _local(tag: str) -> str:
    return tag.split("}")[-1].split(":")[-1]


def _is_leaf(elem) -> bool:
    return len(elem) == 0


def _own_fields(elem) -> dict:
    fields = {_local(k): v for k, v in elem.attrib.items()}
    if _is_leaf(elem) and elem.text and elem.text.strip():
        fields[_local(elem.tag) if not fields else "value"] = elem.text.strip()
    return fields


def _merge(target: dict, extra: dict, prefix: str) -> None:
    for key, value in extra.items():
        name = key
        if name in target:
            name = f"{prefix}_{key}"
        while name in target:
            name += "_"
        target[name] = value


def _repeating_tags(root) -> set[tuple[str, str]]:
    """(parent, child) pairs that repeat anywhere, so a lone child is still treated as a row."""
    found = set()
    for parent in root.iter():
        seen = set()
        for child in parent:
            if len(child) or child.attrib:
                tag = _local(child.tag)
                if tag in seen:
                    found.add((_local(parent.tag), tag))
                seen.add(tag)
    return found


def _flatten(elem, repeating: set, depth: int = 0) -> tuple[dict, dict[str, list[dict]]]:
    """Return (scalar fields of elem, {repeating tag: rows})."""
    if depth > 40:
        raise ParseError("XML is nested too deeply.")
    fields = {_local(k): v for k, v in elem.attrib.items()}
    if _is_leaf(elem) and elem.text and elem.text.strip():
        fields[_local(elem.tag) if not fields else "value"] = elem.text.strip()

    groups: dict[str, list] = OrderedDict()
    for child in elem:
        groups.setdefault(_local(child.tag), []).append(child)

    repeats: dict[str, list[dict]] = OrderedDict()
    for tag, children in groups.items():
        plain = all(_is_leaf(c) and not c.attrib for c in children)
        single = len(children) == 1 and (_local(elem.tag), tag) not in repeating
        if plain:
            text = "; ".join((c.text or "").strip() for c in children if (c.text or "").strip())
            _merge(fields, {tag: text or None}, _local(elem.tag))
        elif single and _is_leaf(children[0]):
            child = children[0]
            extra = {f"{tag}_{_local(k)}": v for k, v in child.attrib.items()}
            if child.text and child.text.strip():
                extra[tag] = child.text.strip()
            _merge(fields, extra, _local(elem.tag))
        elif single:
            sub_fields, sub_repeats = _flatten(children[0], repeating, depth + 1)
            prefixed = {(k if k.lower().startswith(tag.lower()) else f"{tag}_{k}"): v
                        for k, v in sub_fields.items()}
            _merge(fields, prefixed, _local(elem.tag))
            for key, rows in sub_repeats.items():
                repeats.setdefault(key, []).extend(rows)
        else:
            rows = repeats.setdefault(tag, [])
            for child in children:
                rows.extend(_records(child, repeating, depth + 1))
    return fields, repeats


def _records(elem, repeating: set, depth: int) -> list[dict]:
    """Expand one repeating element into rows, inheriting parent fields."""
    fields, repeats = _flatten(elem, repeating, depth)
    if not repeats:
        return [fields]
    tag, rows = max(repeats.items(), key=lambda kv: len(kv[1]))
    out = []
    for row in rows:
        merged = dict(fields)
        _merge(merged, row, tag)
        out.append(merged)
        if len(out) > MAX_ROWS:
            break
    return out


def _parse_xml(data: bytes) -> dict[str, pd.DataFrame]:
    if re.search(rb"<!ENTITY", data[:100_000], re.I):
        raise ParseError("XML files with custom entity declarations are not accepted.")
    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise ParseError(f"Invalid XML: {exc}") from exc
    fields, repeats = _flatten(root, _repeating_tags(root))
    if not repeats:
        return {_local(root.tag): pd.DataFrame([fields] if len(root) else [])}
    # Separate top-level sections (e.g. <products> and <orders>) become separate tables.
    return {tag: pd.DataFrame(rows) for tag, rows in repeats.items()}


# -------------------------------------------------------- relational enrichment
def join_lookups(tables: dict[str, pd.DataFrame], fact: str) -> pd.DataFrame:
    """Follow *_id keys from a fact table into lookup tables (products, orders, ...)."""
    def key(s: str) -> str:
        return re.sub(r"[^a-z0-9]", "", s.lower())

    def stem(s: str) -> str:
        k = key(s)
        if k.endswith("ies"):
            return k[:-3] + "y"
        return k[:-1] if k.endswith("s") else k

    result = tables[fact].copy()
    header = dict(result.attrs)
    used = {fact}
    for _ in range(3):  # order_items -> orders -> customers
        for column in list(result.columns):
            if not key(column).endswith("id") or key(column) == "id":
                continue
            entity = stem(key(column)[:-2])
            for name, other in tables.items():
                if name in used or not (stem(name) == entity or stem(name).endswith(entity)):
                    continue
                right = next((c for c in other.columns if key(c) in ("id", key(column))), None)
                if right is None or other[right].isna().all():
                    continue
                lookup = other.drop_duplicates(right).copy()
                lookup.columns = [right if c == right else (f"{stem(name)}_{c}" if key(c) in
                                  ("name", "id", "date", "price", "title") or c in result.columns else c)
                                  for c in lookup.columns]
                lookup["_join"] = lookup[right].astype(str)
                lookup = lookup.drop(columns=[right])
                lookup = lookup[[c for c in lookup.columns if c == "_join" or c not in result.columns]]
                result["_join"] = result[column].astype(str)
                result = result.merge(lookup, on="_join", how="left").drop(columns="_join")
                used.add(name)
                break
    result.attrs = header
    return result
