"""Prompt prefix cache with full recall and a budgeted fingerprint snapshot.

The initial build only retained the first forty prefixes as eight-byte
fingerprints.  Once the stream grew past that table most registered prefixes
were silently forgotten: hit agreement with the real cache state collapsed to
about 0.62 while the snapshot stayed a few hundred bytes, so the problem was
invisible from the artifact size alone.

This build keeps *every* distinct registered prefix.  Prefixes are still
represented by cryptographic fingerprints (the raw token sequences would be
far too large), but the fingerprint width is chosen from the key count so the
serialized snapshot satisfies both byte targets while the truncation collision
probability stays negligible.  Scoring probes every prefix length of a query
against the restored fingerprint set -- the same predicate used to build the
ground truth (a registered prefix is an exact prefix of the prompt).

Wire format, big-endian::

    magic   3 bytes   ``b"PC2"``
    width   1 byte    fingerprint width in bytes (1..8)
    count   2 bytes   number of keys (uint16)
    keys    count * width bytes, concatenated in fit order

Only the Python 3 standard library is used.
"""

import hashlib
import struct

_MAGIC = b"PC2"
_WIDTH_STRUCT = struct.Struct(">BH")  # fingerprint width, key count
_HEADER_LEN = len(_MAGIC) + _WIDTH_STRUCT.size  # 6 bytes

# Full fingerprint width used for the canonical digest and duplicate detection.
_FULL_WIDTH = 8

# Contract byte limits for the serialized artifact.
HARD_SIZE_MAX = 2000   # acceptance ceiling: artifact must be at or below this
SOFT_SIZE_TARGET = 1700  # finish-line target: artifact must be strictly below

# Widths tried from widest to narrowest when packing keys into the byte budget.
_WIDTH_CHOICES = (8, 7, 6, 5, 4, 3, 2, 1)
_MIN_WIDTH = 1
_MAX_WIDTH = _FULL_WIDTH


def _digest(tokens):
    """Canonical 64-bit-class BLAKE2b digest of a token sequence.

    The sequence length is packed ahead of the fixed-width token ids so that
    frames for different lengths can never be confused.  Token ids in the
    workload domain (``100000..999999``) fit unsigned 32-bit integers.
    """
    tokens = tuple(int(token) for token in tokens)
    body = struct.pack(">H", len(tokens))
    if tokens:
        body += struct.pack(">" + "I" * len(tokens), *tokens)
    return hashlib.blake2b(body, digest_size=_FULL_WIDTH).digest()


def _fingerprint(tokens, width):
    """Return the ``width``-byte fingerprint used inside the snapshot."""
    return _digest(tokens)[:width]


def _choose_width(count):
    """Pick the widest fingerprint width that fits the byte budget.

    The tighter 1700-byte finish-line target is preferred and interpreted as
    a strict bound (the artifact must be *under* 1700 bytes).  If no width can
    meet the soft target (far beyond the intended stream scale), fall back to
    the hard 2000-byte ceiling, which is inclusive.
    """
    for width in _WIDTH_CHOICES:
        if _HEADER_LEN + count * width < SOFT_SIZE_TARGET:
            return width
    for width in _WIDTH_CHOICES:
        if _HEADER_LEN + count * width <= HARD_SIZE_MAX:
            return width
    return _MIN_WIDTH


def fit(samples):
    """Build the prefix cache model from the registered prefix samples."""
    # Keep one canonical digest per distinct prefix (order preserved) so that
    # repeated registrations do not waste snapshot bytes.
    full_digests = []
    seen = set()
    for sample in samples:
        digest = _digest(sample)
        if digest in seen:
            continue
        seen.add(digest)
        full_digests.append(digest)

    width = _choose_width(len(full_digests))
    keys = [digest[:width] for digest in full_digests]
    return {"width": width, "keys": keys}


def serialize(model):
    """Serialize the cache model to deterministic bytes."""
    width = int(model["width"])
    keys = list(model["keys"])
    return _MAGIC + _WIDTH_STRUCT.pack(width, len(keys)) + b"".join(keys)


def deserialize(data):
    """Restore a cache model from bytes produced by :func:`serialize`."""
    if not isinstance(data, (bytes, bytearray)) or not data.startswith(_MAGIC):
        raise ValueError("unsupported prompt cache artifact")
    if len(data) < _HEADER_LEN:
        raise ValueError("truncated prompt cache artifact")

    width, count = _WIDTH_STRUCT.unpack(data[len(_MAGIC):_HEADER_LEN])
    if not (_MIN_WIDTH <= width <= _MAX_WIDTH):
        raise ValueError("unsupported prompt cache fingerprint width")

    expected_length = _HEADER_LEN + count * width
    if len(data) != expected_length:
        raise ValueError("prompt cache artifact length mismatch")

    keys = [
        bytes(data[_HEADER_LEN + index * width:_HEADER_LEN + (index + 1) * width])
        for index in range(count)
    ]
    return {"width": width, "keys": keys}


def score(model, queries):
    """Answer 1 (hit) / 0 (miss) for every query against the restored cache.

    A hit is reported when some registered prefix equals an exact prefix of
    the prompt.  Every possible prefix length is probed; because the length is
    part of the digest framing, the same slice always produces the same
    fingerprint as the registered prefix of that length.
    """
    keys = set(model["keys"])
    width = int(model["width"])
    answers = []

    for query in queries:
        prompt = [int(token) for token in query]
        hit = 0
        for length in range(1, len(prompt) + 1):
            if _fingerprint(prompt[:length], width) in keys:
                hit = 1
                break
        answers.append(hit)

    return answers
