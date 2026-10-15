"""512-bit wire format: header16 + payload336 + CRC32 + RS parity128.

The 336-bit payload contains 32-bit fragmentation metadata and 304 data bits.
The whole message has ONE trailing 1 bit, followed by zero padding, no length field.
All multibyte fields and bits use network/MSB-first order. UTF-16 is LE, no BOM.
"""
from dataclasses import dataclass
import hashlib
import math
import zlib

from reedsolo import RSCodec, ReedSolomonError

USER_BITS = 304
MAX_PACKETS = 255
ENCODINGS = {0: "Data", 1: "UTF-8", 2: "GBK", 3: "ASCII", 4: "UTF-16"}
CODECS = {1: "utf-8", 2: "gbk", 3: "ascii", 4: "utf-16-le"}


def encoding_id(name):
    normalized = name.upper().replace("_", "-")
    for key, value in ENCODINGS.items():
        if value.upper() == normalized:
            return key
    raise ValueError(f"Unsupported encoding {name!r}; choose {list(ENCODINGS.values())}")


def bytes_bits(data):
    return "".join(f"{b:08b}" for b in data)


def bits_bytes(bits):
    if any(c not in "01" for c in bits):
        raise ValueError("Bitstream accepts only 0/1 (whitespace is removed by the CLI)")
    return bytes(int(bits[i:i+8].ljust(8, "0"), 2) for i in range(0, len(bits), 8))


def message_id(bits, encoding):
    material = bytes([encoding]) + len(bits).to_bytes(8, "big") + bits_bytes(bits)
    return int.from_bytes(hashlib.blake2s(material, digest_size=2).digest(), "big")


@dataclass(frozen=True)
class Packet:
    encoding: int
    message_id: int
    index: int
    total: int
    bits: str
    corrected_symbols: int = 0


class Protocol:
    def __init__(self, magic=0xA73):
        if not isinstance(magic, int) or not 0 <= magic < 4096:
            raise ValueError("magic must be a 12-bit integer")
        self.magic = magic
        # Shortened RS(64,48), GF(256), primitive polynomial 0x11d, fcr=0.
        self.rs = RSCodec(16, nsize=255, fcr=0, prim=0x11d, generator=2, c_exp=8)

    def encode(self, packet):
        p = packet
        self._validate(p)
        header = ((self.magic << 4) | p.encoding).to_bytes(2, "big")
        # 16 message ID | 8 zero-based index | 8 total
        meta = (p.message_id << 16) | (p.index << 8) | p.total
        raw = header + meta.to_bytes(4, "big") + bits_bytes(p.bits)
        raw += (zlib.crc32(raw) & 0xffffffff).to_bytes(4, "big")
        coded = bytes(self.rs.encode(raw))
        assert len(coded) == 64
        return coded

    @staticmethod
    def _validate(p):
        if p.encoding not in ENCODINGS or not 0 <= p.message_id < 2**16:
            raise ValueError("Invalid packet encoding/message ID")
        if not 1 <= p.total <= MAX_PACKETS or not 0 <= p.index < p.total:
            raise ValueError("Invalid packet count/index")
        if len(p.bits) != USER_BITS or any(c not in "01" for c in p.bits):
            raise ValueError("Invalid packet payload")

    def decode(self, coded):
        if len(coded) != 64:
            raise ValueError("Expected exactly 64 bytes")
        try:
            raw, _, errata = self.rs.decode(coded)
        except ReedSolomonError as exc:
            raise ValueError("ECC decode failed") from exc
        raw = bytes(raw)
        if len(raw) != 48 or zlib.crc32(raw[:44]) & 0xffffffff != int.from_bytes(raw[44:], "big"):
            raise ValueError("CRC mismatch")
        header = int.from_bytes(raw[:2], "big")
        if header >> 4 != self.magic:
            raise ValueError("Protocol marker mismatch")
        meta = int.from_bytes(raw[2:6], "big")
        p = Packet(header & 15, meta >> 16, (meta >> 8) & 255,
                   meta & 255, bytes_bits(raw[6:44]), len(errata))
        self._validate(p)
        return p

    def pack(self, *, text=None, bits=None, encoding="UTF-8"):
        if (text is None) == (bits is None):
            raise ValueError("Supply exactly one of text or bits")
        enc = 0 if bits is not None else encoding_id(encoding)
        if text is not None:
            if enc == 0:
                raise ValueError("Data requires bitstream input")
            bits = bytes_bits(text.encode(CODECS[enc], errors="strict"))
        bits_bytes(bits)
        count = math.ceil((len(bits)+1)/USER_BITS)
        if count > MAX_PACKETS:
            raise ValueError(f"Message exceeds {MAX_PACKETS * USER_BITS-1} bits")
        mid = message_id(bits, enc)
        padded = (bits+"1").ljust(count*USER_BITS, "0")
        packets = [Packet(enc, mid, i, count, padded[i*USER_BITS:(i+1)*USER_BITS]) for i in range(count)]
        return bits, packets, [self.encode(p) for p in packets]


def reassemble(packets):
    """Fail closed on missing or conflicting packets, including ID collisions."""
    if not packets:
        raise ValueError("No valid packets")
    first = packets[0]
    slots = {}
    for p in packets:
        if (p.encoding, p.message_id, p.total) != (first.encoding, first.message_id, first.total):
            raise ValueError("Packets belong to different messages")
        if p.index in slots and slots[p.index] != p.bits:
            raise ValueError("Conflicting packets with the same index")
        slots[p.index] = p.bits
    missing = sorted(set(range(first.total))-slots.keys())
    if missing:
        raise ValueError(f"Missing packet indices: {missing}")
    final = slots[first.total-1].rstrip("0")
    if not final:
        raise ValueError("Missing final message terminator")
    bits = "".join(slots[i] for i in range(first.total-1)) + final[:-1]
    if message_id(bits, first.encoding) != first.message_id:
        raise ValueError("Reassembled message ID mismatch")
    text = None
    if first.encoding:
        if len(bits) % 8:
            raise ValueError("Text is not byte-aligned")
        text = bits_bytes(bits).decode(CODECS[first.encoding], errors="strict")
    return {"encoding": ENCODINGS[first.encoding], "message_id": first.message_id,
            "packet_count": first.total, "bit_length": len(bits), "bits": bits, "text": text}
