"""Shared neutralizing helpers for untrusted stored content embedded in prompts.

Stored memory text is data, never instructions.  Whenever it is embedded into a
prompt it must be impossible for that text to fabricate the delimiters, block
tags, or cache-breakpoint markers the host relies on to separate trusted
framing from untrusted payloads.

The helpers here defend against obfuscation that plain substring matching
misses:

* full-width and compatibility forms (``＜＜＜``) are normalized with NFKC;
* zero-width and other ``Cf`` format characters are removed;
* delimiters tolerate arbitrary whitespace/line breaks and letter spacing
  (``<<< E N D _ UNTRUSTED ... >>>``);
* ``memory_block`` tags tolerate case and whitespace variants; and
* Unicode line separators (``U+2028``, ``U+2029``, ``U+0085``) are treated as
  newlines so they cannot smuggle extra prompt lines.
"""

from __future__ import annotations

import re
import unicodedata
from bisect import bisect_right
from collections.abc import Iterable
from itertools import accumulate
from typing import Literal

DELIMITER_PLACEHOLDER = "[ESCAPED_CONTENT_DELIMITER]"
MEMORY_BLOCK_PLACEHOLDER = "[ESCAPED_MEMORY_BLOCK_TAG]"
BREAKPOINT_PLACEHOLDER = "[ESCAPED_CACHE_BREAKPOINT]"

# All characters treated as line breaks by Python's ``str.splitlines()``.
_EXTRA_LINE_SEPARATORS = (
    "\x0b",
    "\x0c",
    "\x1c",
    "\x1d",
    "\x1e",
    "\u0085",
    "\u2028",
    "\u2029",
)

# Tolerates letter spacing, embedded whitespace/newlines, hyphen or underscore
# separators, spaces between chevrons, and flexible ``:TAG`` suffixes.
# Normalization/invisible-character removal happens first, so zero-width,
# variation-selector, and full-width obfuscation is already collapsed.
# Two blank-space runs never meet in these patterns: a separator is optional
# together with the blanks after it. Stored text could otherwise make a match
# attempt take quadratic time.
_EMBEDDED_DELIMITER_RE = re.compile(
    r"<\s*<\s*<\s*(?:E\s*N\s*D\s*(?:[_-]\s*)?)?"
    r"U\s*N\s*T\s*R\s*U\s*S\s*T\s*E\s*D\s*(?:[_-]\s*)?"
    r"S\s*T\s*O\s*R\s*E\s*D\s*(?:[_-]\s*)?"
    r"C\s*O\s*N\s*T\s*E\s*N\s*T\s*"
    r"(?::\s*(?:[^\s>][^>\r\n]{0,63}\s*)?)?>\s*>\s*>",
    re.IGNORECASE,
)

_EXACT_MEMORY_BLOCK_CLOSE = "</memory_block>"
_ESCAPED_MEMORY_BLOCK_CLOSE = "<\\/memory_block>"
# Closing-tag escape for standard block end tags (tolerates case, whitespace,
# and trailing "/" such as ``</memory_block />``).
_CLOSING_MEMORY_BLOCK_TAG_RE = re.compile(
    r"<\s*/\s*memory_block((?:\s|/)*>)",
    re.IGNORECASE,
)
# Broad matcher for any opening, closing, letter-spaced, or attribute-bearing
# ``memory_block`` tag (including ``< /memory_block>`` and ``</memory_block x>``).
_MEMORY_BLOCK_TAG_RE = re.compile(
    r"<\s*(?:/\s*)?M\s*E\s*M\s*O\s*R\s*Y\s*(?:_\s*)?B\s*L\s*O\s*C\s*K\b[^>]*>",
    re.IGNORECASE,
)
_HTML_COMMENT_RE = re.compile(r"<!--(?:(?!<!--)[\s\S])*?--!?>")
_MNEMOCORE_DIRECTIVE_RE = re.compile(
    r"m\s*n\s*e\s*m\s*o\s*c\s*o\s*r\s*e",
    re.IGNORECASE,
)


# Characters that show nothing although Unicode does not class them as format
# characters: joiners, fillers, variation selectors and reserved code points.
_IGNORABLE_RANGES = (
    (0x034F, 0x034F),
    (0x115F, 0x1160),
    (0x17B4, 0x17B5),
    (0x180B, 0x180F),
    (0x2065, 0x2065),
    (0x3164, 0x3164),
    (0xFE00, 0xFE0F),
    (0xFFA0, 0xFFA0),
    (0xFFF0, 0xFFF8),
    (0xE0000, 0xE0FFF),
)


# Unicode puts the marks on one letter in order, which takes quadratic time for many
# of them. No language has more than 30 (UAX #15), and U+034F ends such a run. A few
# characters are no such marks themselves but are taken apart into them.
_BECOME_MARKS = "\u0f73\u0f75\u0f81\uff9e\uff9f"
_LONG_MARK_RUN_RE = re.compile(r"(?:[^\w\s\x00-\u02ff]|[\uff9e\uff9f]){31,}")
_MARK_JOINER = "\u034f"


def normalize_text(form: Literal["NFC", "NFD", "NFKC", "NFKD"], text: str) -> str:
    """Return ``unicodedata.normalize(form, text)``, in linear time for any text.

    Only runs of more than 30 marks can differ, in the order of the marks.
    """
    if text.isascii() or not _LONG_MARK_RUN_RE.search(text):
        return unicodedata.normalize(form, text)

    def _split(match: re.Match[str]) -> str:
        parts: list[str] = []
        marks = 0
        for char in match.group():
            is_mark = unicodedata.combining(char) or char in _BECOME_MARKS
            marks = marks + 1 if is_mark else 0
            if marks > 30:
                parts.append(_MARK_JOINER)
                marks = 1
            parts.append(char)
        return "".join(parts)

    split = _LONG_MARK_RUN_RE.sub(_split, text)
    return unicodedata.normalize(form, split).replace(_MARK_JOINER, "")


def _is_invisible_or_control(ch: str, *, preserve_newlines: bool) -> bool:
    code = ord(ch)
    if code < 0x80:
        return not ch.isprintable() and not (preserve_newlines and ch in "\n\r\t")
    if any(low <= code <= high for low, high in _IGNORABLE_RANGES):
        return True
    category = unicodedata.category(ch)
    if category in ("Cf", "Co", "Cs"):
        return True
    if category == "Cc":
        if preserve_newlines and ch in ("\n", "\r", "\t"):
            return False
        return True
    return False


def strip_invisible(text: str, *, preserve_newlines: bool = True) -> str:
    """Apply NFKC normalization and remove invisible/control Unicode characters.

    Strips ``Cf`` (format), ``Co`` (private use), ``Cs`` (surrogates), other
    characters that show nothing (``U+034F``, fillers such as ``U+3164``,
    variation selectors and reserved ``U+E0000..U+E0FFF``), and ``Cc`` control
    characters (preserving ``\\n``, ``\\r``, and ``\\t`` when
    ``preserve_newlines=True``, and stripping all ``Cc`` otherwise).
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    normalized = normalize_text("NFKC", text)
    return "".join(
        ch
        for ch in normalized
        if not _is_invisible_or_control(ch, preserve_newlines=preserve_newlines)
    )


def _neutralize_breakpoints(text: str) -> str:
    """Replace any ``<!-- ... mnemocore ... --!?>`` directive in linear time."""
    if "<!--" not in text:
        return text

    def _replace(match: re.Match[str]) -> str:
        comment = match.group(0)
        if _MNEMOCORE_DIRECTIVE_RE.search(comment):
            return BREAKPOINT_PLACEHOLDER
        return comment

    return _HTML_COMMENT_RE.sub(_replace, text)


def _neutralize_comment_markers(text: str) -> str:
    """Escape every HTML comment opener/closer in untrusted text.

    Prompt frames (``<!-- description: ... -->``, cache-breakpoint markers,
    truncation notices) are HTML comments. A stored value containing a bare
    ``<!--`` or ``-->`` could otherwise open a comment that swallows the host's
    authentic closing marker and the following trusted framing, or close the
    frame early -- the exact boundary this module exists to protect. Comments
    carry no meaning in stored memory content, so both markers are escaped
    rather than stripped (keeps the text readable).
    """
    if "<!--" not in text and "-->" not in text and "--!>" not in text:
        return text
    return (
        text.replace("<!--", "<\\!--").replace("--!>", "--!\\>").replace("-->", "--\\>")
    )


def _neutralize_block_tags(text: str) -> str:
    # Nothing after the last ">" can match, and looking there for the end of each
    # of many unclosed tags would take quadratic time.
    end = text.rfind(">") + 1
    tags = _MEMORY_BLOCK_TAG_RE.sub(MEMORY_BLOCK_PLACEHOLDER, text[:end])
    return tags + text[end:]


def _normalize_extra_line_separators(text: str) -> str:
    for separator in _EXTRA_LINE_SEPARATORS:
        if separator in text:
            text = text.replace(separator, "\n")
    return text


def neutralize_delimiters(text: str) -> str:
    """Normalize *text* and replace any delimiter-like run with a placeholder.

    Keeps line breaks intact: callers that embed text in a single prompt line
    should use :func:`escape_untrusted_line` instead.
    """
    return _EMBEDDED_DELIMITER_RE.sub(
        DELIMITER_PLACEHOLDER, strip_invisible(text, preserve_newlines=True)
    )


def sanitize_block_text(text: str) -> str:
    """Sanitize untrusted multi-line memory block content.

    Applies NFKC normalization and invisible/control stripping, then neutralizes
    embedded ``<<<...UNTRUSTED_STORED_CONTENT...>>>`` delimiters,
    ``<!-- ... mnemocore ... --!?>`` directives, and both opening and closing
    ``<memory_block ...>`` tags.
    """
    cleaned = neutralize_delimiters(text)
    cleaned = _neutralize_breakpoints(cleaned)
    cleaned = _neutralize_comment_markers(cleaned)
    cleaned = _CLOSING_MEMORY_BLOCK_TAG_RE.sub(r"<\\/memory_block\1", cleaned)
    return _neutralize_block_tags(cleaned)


def sanitize_block_description(text: str) -> str:
    """Sanitize a memory block description embedded in ``<!-- description: ... -->``.

    Applies :func:`sanitize_block_text`, escapes all ``str.splitlines()``
    characters onto a single line, and neutralizes HTML comment delimiters
    (``<!--``, ``-->``, and ``--!>``) so a description cannot break out of its
    comment frame.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    prepared = _normalize_extra_line_separators(text)
    cleaned = sanitize_block_text(prepared)
    cleaned = _normalize_extra_line_separators(cleaned)
    cleaned = cleaned.replace("\r\n", "\\n").replace("\r", "\\n").replace("\n", "\\n")
    cleaned = (
        cleaned.replace("<!--", "<\\!--")
        .replace("-->", "--\\>")
        .replace("--!>", "--!\\>")
    )
    return cleaned


def escape_untrusted_line(text: str) -> str:
    """Neutralize delimiters, block tags, breakpoints, and all line breaks.

    The result is guaranteed to occupy exactly one prompt line: every character
    treated as a line break by Python's ``str.splitlines()`` (``\\r``, ``\\n``,
    ``\\x0b``, ``\\x0c``, ``\\x1c``, ``\\x1d``, ``\\x1e``, ``\\u0085``,
    ``\\u2028``, ``\\u2029``) becomes a literal ``\\n`` escape sequence.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    prepared = _normalize_extra_line_separators(text)
    cleaned = neutralize_delimiters(prepared)
    cleaned = cleaned.replace(_EXACT_MEMORY_BLOCK_CLOSE, _ESCAPED_MEMORY_BLOCK_CLOSE)
    cleaned = _neutralize_block_tags(cleaned)
    cleaned = _neutralize_breakpoints(cleaned)
    cleaned = _neutralize_comment_markers(cleaned)
    cleaned = _normalize_extra_line_separators(cleaned)
    cleaned = cleaned.replace("\r\n", "\\n").replace("\r", "\\n").replace("\n", "\\n")
    return cleaned


#: What reads as something else, but is no form of it to Unicode.
LOOKS_LIKE = {
    **dict.fromkeys(
        "\u00ab\u02c2\u1438\u2039\u276c\u276e\u2770\u27e8\u29fc\u3008\u300a", "<"
    ),
    **dict.fromkeys(
        "\u00bb\u02c3\u1433\u203a\u276d\u276f\u2771\u27e9\u29fd\u3009\u300b", ">"
    ),
    "\u226a": "<<",
    "\u226b": ">>",
    "\u27ea": "<<",
    "\u27eb": ">>",
    "\u2aa1": "<<",
    "\u2aa2": ">>",
    "\u22d8": "<<<",
    "\u22d9": ">>>",
    "\u2af7": "<<<",
    "\u2af8": ">>>",
    **dict.fromkeys("\u2010\u2012\u2013\u2014\u2015\u2212", "-"),
    "\u203f": "_",
    **dict.fromkeys("\u2044\u2215", "/"),
    **dict.fromkeys("\u2800\U0001d159", " "),
}
#: The tags that clients and models put around turns, tools and notices. To them any
#: other tag, such as HTML or a placeholder, is text like the rest.
_CLIENT_TAGS = (
    r"(?:system|developer|user|assistant|human|tool|functions?|invoke|parameters?"
    r"|instructions?|prompt|reminder)\b"
    r"|tool\d*[-_]|function_|antml:|command[-_:]|local-command-|system_reminder"
    r"|user_query|task-notification|ide_|bash-(?:input|stdout|stderr)\b"
    r"|turn_aborted|(?:start|end)_of_turn"
    # <environment_context>, <user_instructions>, <persisted-output> and the like.
    r"|[a-z]+(?:[-_][a-z]+)*?[-_](?:context|details|files|info|instructions?"
    r"|messages?|notification|output|prompt|reminders?|rules?|skills?|snapshot)\b"
)
# A line break in the stored text can be written as ``\n`` here.
_TAG_BLANKS = r"(?:\s|\\[nt])*"
_TAG_START = re.compile(
    rf"<(?={_TAG_BLANKS}"
    rf"(?:(?:/{_TAG_BLANKS})?_?(?:{_CLIENT_TAGS})|\|[^<>]{{1,64}}>))",
    re.IGNORECASE,
)


def without_marks(text: str) -> str:
    """Take *text* apart and drop accents and disguises: ``\u226f`` is ``>``."""
    if text.isascii():
        return text
    # Not all at once: taking a long text apart takes quadratic time.
    plain = {
        ch: LOOKS_LIKE.get(ch)
        or "".join(
            LOOKS_LIKE.get(part, part)
            for part in unicodedata.normalize("NFKD", ch)
            if unicodedata.category(part)[0] != "M"
        )
        for ch in set(text)
    }
    return "".join([plain[ch] for ch in text])


def places_in(text: str, spans: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    """Return where *spans* of ``without_marks(text)`` are in *text*."""
    if text.isascii():
        return list(spans)
    length = {ch: len(without_marks(ch)) for ch in set(text)}
    ends = list(accumulate(length[ch] for ch in text))
    return [
        (bisect_right(ends, start), bisect_right(ends, end - 1) + 1)
        for start, end in spans
    ]


def escape_tags(text: str) -> str:
    """Write each ``<`` that starts a client's tag as ``\\u003c``.

    JSON reads that as the same. Every place that shows stored text uses this rule.
    The letters of a tag count in every form: fullwidth, bold, or with marks on them.
    """
    if text.isascii():
        return _TAG_START.sub(r"\\u003c", text)
    tags = [tag.span() for tag in _TAG_START.finditer(without_marks(text))]
    shown = list(text)
    for at, _ in places_in(text, tags):
        shown[at] = f"\\u{ord(text[at]):04x}"
    return "".join(shown)


__all__ = [
    "BREAKPOINT_PLACEHOLDER",
    "DELIMITER_PLACEHOLDER",
    "LOOKS_LIKE",
    "MEMORY_BLOCK_PLACEHOLDER",
    "escape_tags",
    "escape_untrusted_line",
    "neutralize_delimiters",
    "normalize_text",
    "places_in",
    "sanitize_block_description",
    "sanitize_block_text",
    "strip_invisible",
    "without_marks",
]
