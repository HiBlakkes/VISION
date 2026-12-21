"""Localized string resources (resource type 17) and their text encoding.

Layout (``globaloutfitdata`` / ``globalreplayinfo`` / ``globallocalization``):

* reloc table: 16 internal pointers (counts = (16, 0, ...)), padded to 16 bytes = ref_size 0xA0
* body: +0 u32 16, +8 sixteen u64 pointers (patched by the table): locale k -> a string record
* string record: u32 length, then the encoded UTF-8 text INCLUDING its encoded NUL; 4-byte aligned
  Identical strings share one record (locale 10 is a copy of English, Spanish appears twice).

Locales: 0 English, 1 French, 2 German, 3 Italian, 4/5 Spanish, 6 Arabic, 7 Portuguese (Brazil),
8 Polish, 9 Japanese, 10 English (copy), 11 Korean, 12/13 Chinese, 14 Russian, 15 Czech.

Text is UTF-8 passed through a fixed byte substitution.  Recovered from the game's own strings
(including a "FONT VALIDATION" alphabet line), checked on 5,690 English strings.
"""
from __future__ import annotations

import struct
from typing import Dict, List, Optional

LOCALES = 16
ENGLISH = (0, 10)

# plain byte -> stored byte
_ENC: Dict[int, int] = {}
_CHARS = {
    " ": 0x2E, "a": 0x28, "b": 0x11, "c": 0x19, "d": 0x01, "e": 0x0B, "f": 0x73, "g": 0x7B, "h": 0x63,
    "i": 0x6B, "j": 0x53, "k": 0x5B, "l": 0x43, "m": 0x4B, "n": 0xB3, "o": 0xBB, "p": 0xA3, "q": 0xAB,
    "r": 0x93, "s": 0x9B, "t": 0x83, "u": 0x8B, "v": 0xF3, "w": 0xFB, "x": 0xE3, "y": 0xEB, "z": 0xD3,
    "A": 0x29, "B": 0x1E, "C": 0x06, "D": 0x0E, "E": 0x08, "F": 0x70, "G": 0x78, "H": 0x60, "I": 0x68,
    "J": 0x50, "K": 0x58, "L": 0x40, "M": 0x48, "N": 0xB0, "O": 0xB8, "P": 0xA0, "Q": 0xA8, "R": 0x90,
    "S": 0x98, "T": 0x80, "U": 0x88, "V": 0xF0, "W": 0xF8, "X": 0xE0, "Y": 0xE8, "Z": 0xD0,
    "0": 0xA1, "1": 0xA9, "2": 0x91, "3": 0x99, "4": 0x81, "5": 0x89, "6": 0xF1, "7": 0xF9, "8": 0xE1,
    "9": 0xE9, ".": 0xB1, ",": 0x41, "-": 0x49, "'": 0x79, ":": 0xD1, ";": 0xD9, "?": 0x39, "!": 0x16,
    "/": 0xB9, "<": 0xC1, "=": 0xC9, ">": 0x31, "&": 0x71, "(": 0x61, ")": 0x69, '"': 0x17, "#": 0x1F,
    "_": 0x38, "[": 0xD8, "]": 0xC8, "\n": 0x5E, "\0": 0x27,
}
for _c, _v in _CHARS.items():
    _ENC[ord(_c)] = _v
# UTF-8 bytes seen in accented / typographic characters
_ENC.update({0xC3: 0x1A, 0xE2: 0x15, 0x80: 0x23, 0x99: 0xEA, 0x94: 0x82, 0xA2: 0x13, 0x9C: 0xC2,
             0x9D: 0xCA, 0xA9: 0x6D, 0xAD: 0x4D, 0xB3: 0x9D, 0xBA: 0xD5, 0xA4: 0x03, 0xA8: 0x65})
_DEC = {v: k for k, v in _ENC.items()}
assert len(_DEC) == len(_ENC), "substitution table is not one-to-one"


def supported(text: str) -> List[str]:
    """Characters of ``text`` that cannot be encoded yet (empty list = all fine)."""
    bad = []
    for ch in dict.fromkeys(text):
        if any(b not in _ENC for b in ch.encode("utf-8")):
            bad.append(ch)
    return bad


def encode(text: str) -> bytes:
    bad = supported(text)
    if bad:
        raise ValueError(f"characters not supported in game text yet: {' '.join(repr(c) for c in bad)}")
    return bytes(_ENC[b] for b in text.encode("utf-8") + b"\0")


def decode(data: bytes) -> str:
    """Stored bytes -> text (unknown bytes as \\xNN; a trailing NUL is dropped)."""
    out = bytearray()
    unknown = []
    for x in data:
        if x in _DEC:
            out.append(_DEC[x])
        else:
            out += f"\\x{x:02x}".encode()
            unknown.append(x)
    if out.endswith(b"\0"):
        out = out[:-1]
    return out.decode("utf-8", "replace")


# ------------------------------------------------------------------------------ resources
def _counts_size(counts) -> int:
    return (28 + 8 * sum(counts) + 15) // 16 * 16


def parse(payload: bytes) -> List[bytes]:
    """The stored (encoded) string of each locale, 16 entries (b"" where missing)."""
    counts = struct.unpack_from("<7I", payload, 0)
    rs = _counts_size(counts)
    body = payload[rs:]
    out = [b""] * LOCALES
    for k in range(counts[0]):
        o, t = struct.unpack_from("<II", payload, 28 + 8 * k)
        loc = (o - 8) // 8
        if 0 <= loc < LOCALES:
            n = struct.unpack_from("<I", body, t)[0]
            out[loc] = body[t + 4:t + 4 + n]
    return out


def texts(payload: bytes) -> List[str]:
    return [decode(s) for s in parse(payload)]


def build(strings: List[bytes]) -> bytes:
    """A type-17 payload from 16 stored strings (identical ones are shared, as in vanilla)."""
    if len(strings) != LOCALES:
        raise ValueError(f"{LOCALES} locale strings expected")
    body = bytearray(struct.pack("<I", LOCALES) + b"\0" * 4 + b"\0" * (8 * LOCALES))
    where: Dict[bytes, int] = {}
    targets = []
    for s in strings:
        if s not in where:
            where[s] = len(body)
            body += struct.pack("<I", len(s)) + s
            body += b"\0" * (-len(body) % 4)
        targets.append(where[s])
    counts = (LOCALES, 0, 0, 0, 0, 0, 0)
    table = bytearray(struct.pack("<7I", *counts))
    for k, t in enumerate(targets):
        table += struct.pack("<II", 8 + 8 * k, t)
    table += b"\xCC" * (_counts_size(counts) - len(table))
    return bytes(table + body)


def with_text(template: Optional[bytes], text: str, all_locales: bool = False) -> bytes:
    """A string resource whose English (locales 0 and 10) is ``text``; the other locales keep the
    template's text (or also get ``text`` when ``all_locales`` or there is no template)."""
    new = encode(text)
    base = parse(template) if template else [new] * LOCALES
    out = [new if (all_locales or k in ENGLISH or not base[k]) else base[k] for k in range(LOCALES)]
    return build(out)
