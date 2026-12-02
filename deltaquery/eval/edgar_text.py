"""10-K HTML (inline XBRL) -> text blocks, keeping the XBRL tags on reported numbers.

A block is a paragraph or one table row (cells joined with " | "). Each `ix:nonFraction`
element inside a block is kept as a `TaggedFact` (concept, context id, displayed text, scale,
sign), so a gold passage can be located by the fact the filer tagged rather than by
searching for a number. Hidden sections (`display:none`, ix:header) are skipped.

Retrieved filing text is data: nothing here interprets it beyond tags and whitespace.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from html.parser import HTMLParser

_BLOCK_TAGS = {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "table"}
_CELL_TAGS = {"td", "th"}
_SKIP_TAGS = {"script", "style", "head", "title"}
_WS = re.compile(r"\s+")
_HIDDEN = re.compile(r"display\s*:\s*none", re.I)


@dataclass(frozen=True)
class TaggedFact:
    concept: str  # e.g. "us-gaap:Revenues"
    context: str
    text: str  # as displayed, e.g. "383,285"
    scale: int  # power of ten (6 = millions)
    negative: bool

    @property
    def value(self) -> float | None:
        digits = self.text.replace(",", "").replace("$", "").strip()
        if digits in ("", "-", "—"):
            return 0.0 if digits else None
        try:
            v = float(digits) * 10**self.scale
        except ValueError:
            return None
        return -v if self.negative else v


@dataclass
class Block:
    text: str
    facts: list[TaggedFact] = field(default_factory=list)
    in_table: bool = False
    table: int | None = None  # document-order id of the innermost table


@dataclass
class _Open:
    concept: str
    context: str
    scale: int
    negative: bool
    buf: list[str]


class _Parser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[Block] = []
        self._buf: list[str] = []
        self._cells: list[str] | None = None
        self._facts: list[TaggedFact] = []
        self._skip = 0
        self._hidden_stack: list[bool] = []
        self._hidden = 0
        self._open: list[_Open] = []
        self._table = 0
        self._table_stack: list[int] = []
        self._n_tables = 0

    def _table_id(self) -> int | None:
        return self._table_stack[-1] if self._table_stack else None

    def _flush(self) -> None:
        text = _WS.sub(" ", "".join(self._buf)).strip()
        if self._cells is not None:
            cell = text
            if cell:
                self._cells.append(cell)
            self._buf = []
            return
        if text:
            self.blocks.append(Block(text, self._facts, self._table > 0, self._table_id()))
            self._facts = []
        self._buf = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = {k.lower(): (v or "") for k, v in attrs}
        tag = tag.lower()
        hidden = bool(_HIDDEN.search(a.get("style", ""))) or tag == "ix:header"
        self._hidden_stack.append(hidden)
        self._hidden += hidden
        if tag in _SKIP_TAGS:
            self._skip += 1
        if tag == "ix:nonfraction":
            self._open.append(
                _Open(
                    concept=a.get("name", ""),
                    context=a.get("contextref", ""),
                    scale=int(a.get("scale", "0") or 0),
                    negative=a.get("sign", "") == "-",
                    buf=[],
                )
            )
        if tag == "table":
            self._flush()
            self._table += 1
            self._table_stack.append(self._n_tables)
            self._n_tables += 1
        elif tag == "tr":
            self._flush()
            self._cells = []
        elif tag in _CELL_TAGS:
            if self._cells is not None:
                self._flush()
        elif tag in _BLOCK_TAGS and self._cells is None:
            self._flush()

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag == "ix:nonfraction" and self._open:
            o = self._open.pop()
            if not self._hidden:
                text = _WS.sub(" ", "".join(o.buf)).strip()
                self._facts.append(TaggedFact(o.concept, o.context, text, o.scale, o.negative))
        if tag in _CELL_TAGS and self._cells is not None:
            self._flush()
        elif tag == "tr" and self._cells is not None:
            self._flush()
            cells, self._cells = self._cells, None
            text = " | ".join(c for c in cells if c not in ("$", ")", "%"))
            if text:
                self.blocks.append(Block(text, self._facts, True, self._table_id()))
            self._facts = []
        elif tag == "table":
            self._flush()
            self._table = max(0, self._table - 1)
            if self._table_stack:
                self._table_stack.pop()
        elif tag in _BLOCK_TAGS and self._cells is None:
            self._flush()
        if tag in _SKIP_TAGS:
            self._skip = max(0, self._skip - 1)
        if self._hidden_stack:
            self._hidden -= self._hidden_stack.pop()

    def handle_data(self, data: str) -> None:
        if self._skip or self._hidden:
            return
        self._buf.append(data)
        for o in self._open:
            o.buf.append(data)


def extract_blocks(html: str) -> list[Block]:
    p = _Parser()
    p.feed(html)
    p.close()
    p._flush()
    return p.blocks


def parse_contexts(html: str) -> dict[str, tuple[str | None, str]]:
    """context id -> (period start or None for instants, period end/instant), for contexts
    without dimensions (the company-wide figures)."""
    out: dict[str, tuple[str | None, str]] = {}
    for m in re.finditer(
        r"<xbrli:context\b[^>]*\bid=\"([^\"]+)\"(.*?)</xbrli:context>", html, re.S
    ):
        cid, body = m.group(1), m.group(2)
        if "xbrldi:explicitMember" in body or "xbrldi:typedMember" in body:
            continue
        start = re.search(r"<xbrli:startDate>([^<]+)</xbrli:startDate>", body)
        end = re.search(r"<xbrli:endDate>([^<]+)</xbrli:endDate>", body)
        inst = re.search(r"<xbrli:instant>([^<]+)</xbrli:instant>", body)
        if start and end:
            out[cid] = (start.group(1).strip(), end.group(1).strip())
        elif inst:
            out[cid] = (None, inst.group(1).strip())
    return out
