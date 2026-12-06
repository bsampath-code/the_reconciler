"""Conservative, standard-library company field normalization.

Normalization is for comparison and blocking, not entity decisions. Original
values are preserved by :func:`normalize_record`; legal forms and meaningful
business words are retained in ``normalized_name`` and only recognized legal
forms at the end of a name are removed in ``core_name``.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from datetime import date, datetime
import math
import re
import unicodedata
from typing import Any, Literal


DatePrecision = Literal["day", "month", "year", "ambiguous", "missing", "invalid"]

_MISSING_MARKERS = {"null", "none", "nan", "n/a", "na", "<na>"}
_NON_WORD = re.compile(r"[\W_]+", flags=re.UNICODE)
_SPACE = re.compile(r"\s+")
_INTL_APOSTROPHE = re.compile(r"\b(?:int|internat)['’]l\b", flags=re.IGNORECASE)
_ISO_DATE = re.compile(r"^(\d{4})-(\d{1,2})-(\d{1,2})$")
_ISO_SLASH_DATE = re.compile(r"^(\d{4})/(\d{1,2})/(\d{1,2})$")
_YEAR_MONTH = re.compile(r"^(\d{4})[-/](\d{1,2})$")
_SLASH_OR_DASH_DATE = re.compile(r"^(\d{1,2})[/-](\d{1,2})[/-](\d{4})$")
_YEAR_ONLY = re.compile(r"^(\d{4})$")

# These expansions are deliberately limited to common, unambiguous company
# name shortenings found in the profile and linked-name examples. They expand
# words; they never delete identity-bearing words.
_NAME_ABBREVIATIONS = {
    "bros": "brothers",
    "co": "company",
    "ind": "industries",
    "inds": "industries",
    "intl": "international",
    "mfg": "manufacturing",
    "pte": "private",
    "pvt": "private",
}

# Longest aliases first. Matching occurs only at the end of a name, so for
# example "Limited Products" is not treated as a legal suffix.
_LEGAL_SUFFIX_ALIASES: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (("private", "limited"), ("private", "limited")),
    (("company", "limited"), ("company", "limited")),
    (("aktiengesellschaft",), ("ag",)),
    (("corporation",), ("corporation",)),
    (("incorporated",), ("incorporated",)),
    (("limited",), ("limited",)),
    (("l", "l", "c"), ("limited", "liability", "company")),
    (("l", "l", "p"), ("limited", "liability", "partnership")),
    (("l", "p"), ("limited", "partnership")),
    (("llc",), ("limited", "liability", "company")),
    (("llp",), ("limited", "liability", "partnership")),
    (("ltd",), ("limited",)),
    (("ltda",), ("limited",)),
    (("inc",), ("incorporated",)),
    (("corp",), ("corporation",)),
    (("plc",), ("public", "limited", "company")),
    (("pte", "ltd"), ("private", "limited")),
    (("pte", "limited"), ("private", "limited")),
    (("pvt", "ltd"), ("private", "limited")),
    (("pvt", "limited"), ("private", "limited")),
    (("s", "a", "r", "l"), ("sarl",)),
    (("s", "a", "s"), ("sas",)),
    (("b", "v"), ("bv",)),
    (("n", "v"), ("nv",)),
    (("s", "a"), ("sa",)),
    (("s", "l"), ("sl",)),
    (("srl",), ("srl",)),
    (("gmbh",), ("gmbh",)),
    (("plc",), ("public", "limited", "company")),
    (("ag",), ("ag",)),
    (("f", "z", "e"), ("fze",)),
    (("fze",), ("fze",)),
    (("kk",), ("kk",)),
    (("oy",), ("oy",)),
    (("ab",), ("ab",)),
    (("as",), ("as",)),
    (("kg",), ("kg",)),
    (("pty", "ltd"), ("proprietary", "limited")),
    (("pty", "limited"), ("proprietary", "limited")),
    (("pty",), ("proprietary",)),
    (("company",), ("company",)),
)
_LEGAL_SUFFIX_ALIASES = tuple(sorted(_LEGAL_SUFFIX_ALIASES, key=lambda item: len(item[0]), reverse=True))
_CANONICAL_SUFFIXES = {alias: canonical for alias, canonical in _LEGAL_SUFFIX_ALIASES}

# The profile found no case/spacing variants in the city field. These are
# conservative geographic abbreviations for common city-name spellings.
_CITY_ABBREVIATIONS = {
    "ft": "fort",
    "fuk": "fukuoka",
    "hyd": "hyderabad",
    "mt": "mount",
    "par": "paris",
    "sao": "sao paulo",
    "sea": "seattle",
    "st": "saint",
}
_JURISDICTION_ALIASES = {
    "UK": "GB",
    "GBR": "GB",
    "USA": "US",
    "US": "US",
    "UAE": "AE",
    "ARE": "AE",
    "IND": "IN",
    "IN": "IN",
    "DEU": "DE",
    "DE": "DE",
    "FRA": "FR",
    "FR": "FR",
    "NLD": "NL",
    "NL": "NL",
    "SGP": "SG",
    "SG": "SG",
    "BRA": "BR",
    "BR": "BR",
    "JPN": "JP",
    "JP": "JP",
}


@dataclass(frozen=True, slots=True)
class ParsedDate:
    """A date at its available precision, with the input preserved verbatim.

    ``value`` is ISO-formatted for known dates (``YYYY-MM-DD``, ``YYYY-MM``,
    or ``YYYY``). It is ``None`` for missing, invalid, or ambiguous values.
    Ambiguous numeric dates are kept distinct from malformed dates.
    """

    original: Any
    precision: DatePrecision
    value: str | None

    @property
    def is_comparable(self) -> bool:
        return self.value is not None


def is_missing_value(value: Any) -> bool:
    """Return whether a scalar is a known null/blank representation."""
    if value is None:
        return True
    if isinstance(value, (float, int)) and not isinstance(value, bool):
        try:
            if math.isnan(value):
                return True
        except (TypeError, ValueError):
            pass
    # Handles Decimal/numpy NaNs and pandas.NA without depending on them.
    try:
        not_equal_to_self = value != value
        if isinstance(not_equal_to_self, bool) and not_equal_to_self:
            return True
    except Exception:
        pass
    try:
        text = str(value).strip()
    except Exception:
        return False
    return not text or text.casefold() in _MISSING_MARKERS


def _plain_text(value: Any) -> str | None:
    if is_missing_value(value):
        return None
    if isinstance(value, (Mapping, list, tuple, set, frozenset)):
        return None
    try:
        raw = value.decode("utf-8", errors="replace") if isinstance(value, (bytes, bytearray)) else str(value)
    except Exception:
        return None
    text = unicodedata.normalize("NFKD", raw)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    return text


def _tokens(value: Any, *, ampersand_as_and: bool = True) -> list[str] | None:
    text = _plain_text(value)
    if text is None:
        return None
    text = text.casefold()
    # Handle observed apostrophe spellings before punctuation is separated.
    text = _INTL_APOSTROPHE.sub("international", text)
    if ampersand_as_and:
        text = text.replace("&", " and ")
    text = _NON_WORD.sub(" ", text)
    tokens = _SPACE.split(text.strip()) if text.strip() else []
    return tokens or None


def _expand_name_tokens(tokens: list[str]) -> list[str]:
    return [_NAME_ABBREVIATIONS.get(token, token) for token in tokens]


def _canonicalize_suffix(tokens: list[str]) -> list[str]:
    for alias, canonical in _LEGAL_SUFFIX_ALIASES:
        if len(tokens) >= len(alias) and tuple(tokens[-len(alias):]) == alias:
            return tokens[:-len(alias)] + list(canonical)
    return tokens


def normalize_company_name(value: Any) -> str | None:
    """Return a normalized name while retaining a canonical legal form.

    The result removes diacritics and punctuation, folds case and whitespace,
    expands a small observed abbreviation vocabulary, and canonicalizes a
    recognized terminal legal suffix. It does not perform fuzzy spelling
    correction or remove meaningful words.
    """
    tokens = _tokens(value)
    if tokens is None:
        return None
    tokens = _expand_name_tokens(tokens)
    tokens = _canonicalize_suffix(tokens)
    return " ".join(tokens) or None


def core_company_name(value: Any) -> str | None:
    """Return :func:`normalize_company_name` without a recognized final suffix.

    If the entire input is only a legal-form token, it is preserved rather
    than collapsing to an empty key.
    """
    normalized = normalize_company_name(value)
    if normalized is None:
        return None
    tokens = normalized.split()
    for suffix in sorted(_CANONICAL_SUFFIXES.values(), key=len, reverse=True):
        if len(tokens) > len(suffix) and tuple(tokens[-len(suffix):]) == suffix:
            return " ".join(tokens[:-len(suffix)])
    return normalized


def normalize_city(value: Any) -> str | None:
    """Normalize a city string and expand narrowly recognized city prefixes."""
    tokens = _tokens(value)
    if tokens is None:
        return None
    joined = " ".join(tokens)
    if joined in _CITY_ABBREVIATIONS:
        return _CITY_ABBREVIATIONS[joined]
    tokens = [_CITY_ABBREVIATIONS.get(token, token) if token in {"st", "mt", "ft"} else token for token in tokens]
    return " ".join(tokens) or None


def normalize_jurisdiction(value: Any) -> str | None:
    """Return a compact uppercase jurisdiction code, preserving unknown codes."""
    text = _plain_text(value)
    if text is None:
        return None
    code = _NON_WORD.sub("", text).upper()
    if not code:
        return None
    return _JURISDICTION_ALIASES.get(code, code)


def normalize_address(value: Any) -> str | None:
    """Normalize address text conservatively; retain numbers and all words."""
    tokens = _tokens(value)
    return " ".join(tokens) if tokens else None


def _full_date(year: int, month: int, day: int, original: Any) -> ParsedDate:
    try:
        parsed = date(year, month, day)
    except ValueError:
        return ParsedDate(original, "invalid", None)
    return ParsedDate(original, "day", parsed.isoformat())


def parse_incorporated_date(value: Any) -> ParsedDate:
    """Parse an incorporation date without guessing ambiguous day/month order.

    Supported forms include ISO dates, unambiguous slash/dash dates, textual
    English month names, ``YYYY-MM``/``YYYY/MM``, month-name plus year, and
    year-only strings. Slash/dash dates with both leading fields <= 12 are
    marked ambiguous rather than assigned a locale.
    """
    if is_missing_value(value):
        return ParsedDate(value, "missing", None)
    if isinstance(value, datetime):
        return ParsedDate(value, "day", value.date().isoformat())
    if isinstance(value, date):
        return ParsedDate(value, "day", value.isoformat())

    try:
        raw_text = value.decode("utf-8", errors="replace") if isinstance(value, (bytes, bytearray)) else str(value)
    except Exception:
        return ParsedDate(value, "invalid", None)
    if isinstance(value, (Mapping, list, tuple, set, frozenset)):
        return ParsedDate(value, "invalid", None)
    text = unicodedata.normalize("NFKC", raw_text).strip()
    match = _ISO_DATE.fullmatch(text) or _ISO_SLASH_DATE.fullmatch(text)
    if match:
        return _full_date(*(int(part) for part in match.groups()), value)

    match = _YEAR_MONTH.fullmatch(text)
    if match:
        year, month = (int(part) for part in match.groups())
        if not 1 <= year <= 9999 or not 1 <= month <= 12:
            return ParsedDate(value, "invalid", None)
        return ParsedDate(value, "month", f"{year:04d}-{month:02d}")

    match = _SLASH_OR_DASH_DATE.fullmatch(text)
    if match:
        first, second, year = (int(part) for part in match.groups())
        if first > 12 and 1 <= second <= 12:
            return _full_date(year, second, first, value)  # DD/MM/YYYY
        if second > 12 and 1 <= first <= 12:
            return _full_date(year, first, second, value)  # MM/DD/YYYY
        if 1 <= first <= 12 and 1 <= second <= 12:
            return ParsedDate(value, "ambiguous", None)
        return ParsedDate(value, "invalid", None)

    match = _YEAR_ONLY.fullmatch(text)
    if match:
        year = int(match.group(1))
        if 1 <= year <= 9999:
            return ParsedDate(value, "year", f"{year:04d}")
        return ParsedDate(value, "invalid", None)

    for fmt in ("%d %b %Y", "%d %B %Y", "%b %d %Y", "%B %d %Y"):
        try:
            parsed = datetime.strptime(text, fmt).date()
        except ValueError:
            continue
        return ParsedDate(value, "day", parsed.isoformat())
    for fmt in ("%b %Y", "%B %Y"):
        try:
            parsed = datetime.strptime(text, fmt)
        except ValueError:
            continue
        return ParsedDate(value, "month", f"{parsed.year:04d}-{parsed.month:02d}")
    return ParsedDate(value, "invalid", None)


def normalize_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """Copy a record, preserve original fields, and append normalized values."""
    result = dict(record)
    result["original_values"] = dict(record)
    result["normalized_name"] = normalize_company_name(record.get("name"))
    result["core_name"] = core_company_name(record.get("name"))
    result["normalized_city"] = normalize_city(record.get("city"))
    result["normalized_jurisdiction"] = normalize_jurisdiction(record.get("jurisdiction"))
    result["normalized_address"] = normalize_address(record.get("address_line"))
    result["incorporated_date"] = parse_incorporated_date(record.get("incorporated"))
    return result


def normalize_records(records: Iterable[Mapping[str, Any]]) -> Iterator[dict[str, Any]]:
    """Normalize records lazily so callers can process large CSVs in a stream."""
    for record in records:
        yield normalize_record(record)
