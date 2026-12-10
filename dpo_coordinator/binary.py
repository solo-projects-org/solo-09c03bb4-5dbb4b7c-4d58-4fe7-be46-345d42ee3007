"""Compact streaming binary codec for micro-batches.

The JSON API is convenient for small cases, but the 4096x64 / 512 pairs /
length-512 scenario carries ~128 MiB of hidden vectors per full pass, which
makes nested JSON (Python float objects) impossible under a 128 MiB container
limit.  This codec is read/written incrementally, pair by pair, so the server
never buffers a whole batch and never materialises all hidden vectors at once.

Wire format (little-endian)::

    header : b"DPC1" | u8 version(=1) | u8 dtype_code | u8 reserved | u8 flags
             | u32 num_pairs
    per pair:
        i64 pair_id
        chosen reply:   i32 T | i32 D | T*D floats(dtype) | i32[T] tokens
                        | u8[T] mask
        rejected reply: same

dtype_code: 0 -> float32, 1 -> float64.  Token ids are int32 on the wire.
Masks are raw bytes (one byte per position, 0/1).
"""

from __future__ import annotations

import struct
from typing import BinaryIO

import numpy as np

from .math_core import PairData, Reply, pair_fingerprint

MAGIC = b"DPC1"
VERSION = 1
# Explicit little-endian dtypes so the wire format is architecture independent.
DTYPE_CODES = {0: np.dtype("<f4"), 1: np.dtype("<f8")}
CODE_DTYPES = {np.dtype("<f4"): 0, np.dtype("<f8"): 1,
               np.dtype(np.float32): 0, np.dtype(np.float64): 1}


class BinaryError(ValueError):
    """Raised when a binary payload is truncated or malformed."""


class BinaryReader:
    def __init__(self, stream: BinaryIO):
        self.stream = stream

    def read_exact(self, n: int) -> bytes:
        chunks = []
        remaining = n
        while remaining > 0:
            chunk = self.stream.read(remaining)
            if not chunk:
                raise BinaryError("truncated binary payload")
            if len(chunk) > remaining:  # pragma: no cover - defensive
                chunks.append(chunk[:remaining])
                # Push the over-read bytes back is not possible for a socket
                # file object; callers always size reads exactly, so this
                # branch is unreachable with buffered read(n).
                raise BinaryError("binary reader over-read")
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def u8(self) -> int:
        return struct.unpack("<B", self.read_exact(1))[0]

    def u32(self) -> int:
        return struct.unpack("<I", self.read_exact(4))[0]

    def i32(self) -> int:
        return struct.unpack("<i", self.read_exact(4))[0]

    def i64(self) -> int:
        return struct.unpack("<q", self.read_exact(8))[0]

    def array(self, count: int, dtype: np.dtype) -> np.ndarray:
        if count < 0:
            raise BinaryError("negative array count")
        nbytes = count * np.dtype(dtype).itemsize
        raw = self.read_exact(nbytes)
        return np.frombuffer(raw, dtype=dtype).copy()


def read_header(reader: BinaryReader) -> tuple[np.dtype, int]:
    magic = reader.read_exact(4)
    if magic != MAGIC:
        raise BinaryError("bad binary magic (expected DPC1)")
    version = reader.u8()
    if version != VERSION:
        raise BinaryError(f"unsupported binary version {version}")
    code = reader.u8()
    if code not in DTYPE_CODES:
        raise BinaryError(f"unknown dtype code {code}")
    reader.u8()  # reserved
    reader.u8()  # flags
    num_pairs = reader.u32()
    return np.dtype(DTYPE_CODES[code]), num_pairs


def read_reply(reader: BinaryReader, dtype: np.dtype, v_size: int, d_size: int, where: str) -> Reply:
    t = reader.i32()
    d = reader.i32()
    if t < 0 or d < 0:
        raise BinaryError(f"{where}: negative sequence/dim")
    if d != d_size:
        raise BinaryError(f"{where}: hidden dim {d} != step weight D={d_size}")
    h = reader.array(t * d, dtype).reshape(t, d) if t > 0 else np.zeros((0, d_size), dtype=dtype)
    tokens = reader.array(t, np.dtype("<i4")).astype(np.int64)
    mask = np.frombuffer(reader.read_exact(t), dtype=np.uint8).copy() if t > 0 else np.zeros(0, dtype=np.uint8)
    if tokens.size != t or mask.size != t:
        raise BinaryError(f"{where}: token/mask length mismatch")
    if np.any(tokens < 0) or np.any(tokens >= v_size):
        bad = int(tokens[(tokens < 0) | (tokens >= v_size)][0]) if t else -1
        raise BinaryError(f"{where}: word id {bad} out of vocabulary V={v_size}")
    if np.any((mask != 0) & (mask != 1)):
        raise BinaryError(f"{where}: mask entries must be 0 or 1")
    if not np.all(np.isfinite(h)):
        raise BinaryError(f"{where}: hidden vectors contain NaN/Inf")
    return Reply(h=h, tokens=tokens, mask=mask)


def read_pair(reader: BinaryReader, dtype: np.dtype, v_size: int, d_size: int) -> PairData:
    pair_id = reader.i64()
    chosen = read_reply(reader, dtype, v_size, d_size, f"pair {pair_id} chosen")
    rejected = read_reply(reader, dtype, v_size, d_size, f"pair {pair_id} rejected")
    fp = pair_fingerprint(chosen, rejected)
    return PairData(pair_id=pair_id, key=pair_id, chosen=chosen, rejected=rejected, fingerprint=fp)


def encode_batch(pairs: list[dict], dtype: str | np.dtype = np.float32) -> bytes:
    """Encode a list of pair dicts for tests/clients.

    Each pair dict: ``{"pair_id": int, "chosen": Reply-like, "rejected": ...}``
    where a reply may be a :class:`Reply` or ``(h, tokens, mask)`` arrays.
    """
    dt = np.dtype(dtype)
    code = CODE_DTYPES[dt]
    out = bytearray()
    out += MAGIC
    out += struct.pack("<BBBB", VERSION, code, 0, 0)
    out += struct.pack("<I", len(pairs))
    for p in pairs:
        pid = int(p["pair_id"])
        out += struct.pack("<q", pid)
        for role in ("chosen", "rejected"):
            r = p[role]
            if isinstance(r, Reply):
                h, tokens, mask = r.h, r.tokens, r.mask
            else:
                h, tokens, mask = r
            h = np.asarray(h, dtype=dt)
            tokens = np.asarray(tokens, dtype=np.int64)
            mask = np.asarray(mask, dtype=np.uint8)
            t, d = h.shape
            out += struct.pack("<ii", t, d)
            out += np.ascontiguousarray(h).tobytes()
            out += np.ascontiguousarray(tokens, dtype="<i4").tobytes()
            out += np.ascontiguousarray(mask).tobytes()
    return bytes(out)


# ---------------------------------------------------------------------------
# DPC2: preference-pair builder streaming protocol
# ---------------------------------------------------------------------------

DPC2_MAGIC = b"DPC2"
DPC2_VERSION = 1
# Item flags.
F_PREFIX = 1 << 0   # prefix chunk; otherwise a continuation chunk
F_NOCAND = 1 << 1   # prompt-level shared prefix (no candidate id attached)


class DPC2Error(BinaryError):
    """Raised when a DPC2 payload is truncated or malformed."""


def read_dpc2_header(reader: BinaryReader) -> tuple[np.dtype, int]:
    magic = reader.read_exact(4)
    if magic != DPC2_MAGIC:
        raise DPC2Error("bad binary magic (expected DPC2)")
    version = reader.u8()
    if version != DPC2_VERSION:
        raise DPC2Error(f"unsupported DPC2 version {version}")
    code = reader.u8()
    if code not in DTYPE_CODES:
        raise DPC2Error(f"unknown dtype code {code}")
    reader.u8()  # reserved
    reader.u8()  # flags
    num_items = reader.u32()
    return np.dtype(DTYPE_CODES[code]), num_items


def read_dpc2_items(reader: BinaryReader, dtype: np.dtype, num_items: int,
                    v_size: int, d_size: int):
    """Yield normalized preference-item dicts from a DPC2 stream.

    Wire layout per item (little-endian)::

        i64 prompt_id | i64 candidate_id (ignored when F_NOCAND)
        | i64 seq_index (-1 for prefixes) | u8 flags | reply(T,D,h,tokens,mask)
    """
    from .math_core import reply_fingerprint

    for n in range(num_items):
        prompt_id = reader.i64()
        candidate_id = reader.i64()
        seq_index = reader.i64()
        flags = reader.u8()
        reply = read_reply(reader, dtype, v_size, d_size,
                           f"item {n} prompt {prompt_id}")
        is_prefix = bool(flags & F_PREFIX)
        no_cand = bool(flags & F_NOCAND)
        if not is_prefix and no_cand:
            raise DPC2Error(f"item {n}: continuation chunk requires a candidate id")
        if is_prefix and not no_cand and seq_index not in (-1, 0):
            raise DPC2Error(f"item {n}: prefix seq_index must be -1")
        n_valid = int(np.count_nonzero(reply.mask))
        if n_valid == 0:
            raise DPC2Error(f"item {n}: chunk must contain at least one valid position")
        cid = None if no_cand else candidate_id
        yield {
            "prompt_key": prompt_id,
            "prompt_id": prompt_id,
            "candidate_key": cid,
            "candidate_id": cid,
            "index": -1 if is_prefix else seq_index,
            "is_prompt_prefix": is_prefix and no_cand,
            "reply": reply,
            "fingerprint": reply_fingerprint(reply),
            "n_valid": n_valid,
            "where": f"prompt {prompt_id} candidate {cid}",
        }


def encode_pref_items(items: list[dict], dtype: str | np.dtype = np.float32) -> bytes:
    """Encode preference chunks for tests/clients.

    Each item dict: ``{"prompt_id": int, "candidate_id": int|None,
    "seq_index": int, "is_prefix": bool, "reply": Reply-like}``.
    """
    dt = np.dtype(dtype)
    code = CODE_DTYPES[dt]
    out = bytearray()
    out += DPC2_MAGIC
    out += struct.pack("<BBBB", DPC2_VERSION, code, 0, 0)
    out += struct.pack("<I", len(items))
    for it in items:
        is_prefix = bool(it.get("is_prefix", False))
        cid = it.get("candidate_id")
        no_cand = cid is None
        flags = (F_PREFIX if is_prefix else 0) | (F_NOCAND if no_cand else 0)
        out += struct.pack("<q", int(it["prompt_id"]))
        out += struct.pack("<q", 0 if no_cand else int(cid))
        out += struct.pack("<q", -1 if is_prefix else int(it["seq_index"]))
        out += struct.pack("<B", flags)
        r = it["reply"]
        if isinstance(r, Reply):
            h, tokens, mask = r.h, r.tokens, r.mask
        else:
            h, tokens, mask = r
        h = np.asarray(h, dtype=dt)
        tokens = np.asarray(tokens, dtype=np.int64)
        mask = np.asarray(mask, dtype=np.uint8)
        t, d = h.shape
        out += struct.pack("<ii", t, d)
        out += np.ascontiguousarray(h).tobytes()
        out += np.ascontiguousarray(tokens, dtype="<i4").tobytes()
        out += np.ascontiguousarray(mask).tobytes()
    return bytes(out)
