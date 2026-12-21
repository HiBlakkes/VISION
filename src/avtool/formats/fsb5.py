"""FSB5: FMOD 5 sample banks, the payload of Sound (type 6) resources.

A Sound resource is a short wrapper followed by the bank, verified on live data::

    44 ac 00 00 | 00 00 00 00 | 00 00 00 00 | 64 00 00 00 | 00 00 80 3f | "FSB5" ...

    FSB5 header (60 bytes)
      0x00 char[4] 'FSB5'
      0x04 u32     version (1 on this game's banks)
      0x08 u32     sample count
      0x0C u32     sample-header size      (all sample headers together)
      0x10 u32     name-table size
      0x14 u32     data size
      0x18 u32     mode = codec (1 PCM8, 2 PCM16, ... 15 Vorbis)
      0x1C 8 bytes zero, 16 bytes hash, 8 bytes dummy

    sample header (>= 8 bytes; this game's are 20)
      u64 bitfield (little endian)
        bit 0      another (extra-parameter) chunk follows
        bits 1-4   frequency index (FREQUENCIES)
        bit 5      stereo flag (channels - 1)
        bits 6-33  data offset inside the data section, in 16-byte units
        bits 34-63 sample frames

    name table: u32 offset (from the table start) + NUL-terminated names
    data section: the sample data (FMOD Vorbis "blocks": u16 size + packet)

Verified on 214 banks of one StreamLayers DRM: all parse (rates 22.05-96 kHz, names such as
``footstep_sneaker_metal_mesh_run_01_preencode``), and 60 + sample headers + names + data is the
whole bank.  Those banks are Vorbis **without a setup header** (no ``vorbis`` codebook header
anywhere in the file), which is why this module can describe them but not decode them -- see
``decode_reason``.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import List, Optional

MAGIC = b"FSB5"
HEADER = struct.Struct("<4sIIIIII")     # 28 bytes of fields
HEADER_SIZE = 60                        # ... + zero[8] + hash[16] + dummy[8]
FREQUENCIES = (4000, 8000, 11000, 16000, 22050, 24000, 32000, 44100, 48000, 96000)
CODECS = {1: "PCM8", 2: "PCM16", 3: "PCM24", 4: "PCM32", 5: "PCMFLOAT", 6: "GCADPCM", 7: "IMAADPCM",
          8: "VAG", 9: "HEVAG", 10: "XMA", 11: "MPEG", 12: "CELT", 13: "AT9", 14: "XWMA", 15: "VORBIS",
          16: "FADPCM", 17: "OPUS"}
PCM = (1, 2, 3, 4, 5)


@dataclass
class Sample:
    offset: int          # byte offset of this sample's data inside the payload
    samples: int         # sample frames
    rate: int
    channels: int


@dataclass
class Bank:
    offset: int          # where FSB5 starts inside the resource (0 or 20)
    version: int
    samples: List[Sample]
    header_size: int
    data_size: int
    mode: int
    name: str = ""
    extra_headers: bool = False      # sample headers carry extra chunks (only the first sample is read)

    @property
    def codec_id(self) -> int:
        return self.mode & 0x1F

    @property
    def codec(self) -> str:
        return CODECS.get(self.codec_id, f"codec {self.mode:#x}")

    @property
    def rate(self) -> int:
        return self.samples[0].rate if self.samples else 0

    @property
    def channels(self) -> int:
        return max((s.channels for s in self.samples), default=0)

    @property
    def frames(self) -> int:
        return max((s.samples for s in self.samples), default=0)

    @property
    def duration(self) -> float:
        return self.frames / self.rate if self.rate else 0.0

    def describe(self) -> str:
        who = f" '{self.name}'" if self.name else ""
        return (f"FSB5 v{self.version}{who}: {len(self.samples)} sample(s), {self.codec}, "
                f"{self.channels} ch, {self.rate} Hz, {self.duration:.2f} s, data {self.data_size:,} B")


def find_bank(data: bytes, window: int = 64) -> Optional[int]:
    """Offset of the FSB5 magic (0 for a bare bank, 20 for this game's wrapped sounds)."""
    if data[:4] == MAGIC:
        return 0
    k = data.find(MAGIC, 0, window)
    return k if k >= 0 else None


def parse(data: bytes) -> Optional[Bank]:
    """Header, sample table and name of the bank; None when this is not an FSB5 payload."""
    off = find_bank(data)
    if off is None or len(data) < off + HEADER_SIZE:
        return None
    _magic, version, count, hdr_size, name_size, data_size, mode = HEADER.unpack_from(data, off)
    if count > 1_000_000 or hdr_size > len(data) or name_size > len(data):
        return None
    if off + HEADER_SIZE + hdr_size + name_size > len(data):
        return None
    data_start = off + HEADER_SIZE + hdr_size + name_size
    if data_start + data_size > len(data) and data_size:
        return None
    samples: List[Sample] = []
    p = off + HEADER_SIZE
    end = p + hdr_size
    extra = False
    for _ in range(count):
        if p + 8 > end:
            break
        bits = struct.unpack_from("<Q", data, p)[0]
        p += 8
        idx = (bits >> 1) & 0xF
        samples.append(Sample(data_start + ((bits >> 6) & 0x7FFFFFF) * 16,
                              (bits >> 34) & 0x3FFFFFFF,
                              FREQUENCIES[idx] if idx < len(FREQUENCIES) else 0,
                              ((bits >> 5) & 1) + 1))
        if bits & 1:                 # extra parameters: their size encoding varies between FMOD builds
            extra = True             # (this game: 12 bytes) -- do not guess, stop after the first sample
            break
    name = ""
    if name_size >= 4:
        base = off + HEADER_SIZE + hdr_size
        first = struct.unpack_from("<I", data, base)[0]
        if 4 <= first < name_size:
            name = data[base + first:base + name_size].split(b"\0")[0].decode("utf-8", "replace")
    return Bank(off, version, samples, hdr_size, data_size, mode, name, extra)


def describe(data: bytes) -> Optional[str]:
    b = parse(data)
    return b.describe() if b else None


def validate(data: bytes) -> Optional[str]:
    """None when ``data`` looks like a Sound resource this engine can load, else why not."""
    if not data:
        return "the file is empty"
    b = parse(data)
    if b is None:
        k = find_bank(data)
        if k is None:
            return ("not an FSB5 sound bank (no 'FSB5' magic in the first 64 bytes); a Sound resource is a "
                    "20-byte wrapper followed by the FMOD bank -- export one with avtool and replace with a "
                    "file built the same way")
        return (f"'FSB5' magic at +{k}, expected +0 or +20 (the wrapper the game's sounds use), or the header/"
                f"sample table is truncated")
    if b.offset and b.offset != 20:
        return f"the FSB5 bank starts at +{b.offset}, but the game's sounds put it at +20"
    if not b.samples:
        return "the bank has no samples"
    if not b.data_size:
        return "the bank has no sample data"
    return None


def decode_reason(data: bytes) -> Optional[str]:
    """None when avtool could turn this bank into PCM, else why it cannot (for the UI/log)."""
    b = parse(data)
    if b is None:
        return "not an FSB5 bank"
    if b.codec_id in PCM:
        return None
    if b.codec_id == 15:
        if b"vorbis" not in data:
            return ("FMOD 'preencode' Vorbis bank: the Vorbis setup header (its codebooks) is not stored in the "
                    "bank, so it cannot be decoded on its own -- only the game's audio runtime can play it")
        return "Vorbis needs a decoder, which avtool does not bundle"
    return f"{b.codec} needs a decoder, which avtool does not bundle"
