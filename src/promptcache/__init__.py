"""Prompt prefix cache (initial build).

The cache keeps the first forty prefixes it sees as eight byte fingerprints and
answers a hit when one of them matches a prompt prefix.  A small prompt stream
is covered completely; longer streams fill the table and later prefixes are
simply not remembered.
"""

import hashlib
import struct

_MAGIC = b"PC1"
_CAPACITY = 40
_MIN_PREFIX = 10
_DIGEST = 8


def _fingerprint(tokens):
    body = struct.pack(">H", len(tokens)) + struct.pack(">" + "I" * len(tokens), *tokens)
    return hashlib.blake2b(body, digest_size=_DIGEST).digest()


def fit(samples):
    keys = []
    seen = set()
    for sample in samples:
        tokens = tuple(int(token) for token in sample)
        if len(tokens) < _MIN_PREFIX:
            continue
        key = _fingerprint(tokens)
        if key in seen:
            continue
        seen.add(key)
        keys.append(key)
        if len(keys) >= _CAPACITY:
            break
    return {"keys": keys}


def score(model, queries):
    keys = set(model["keys"])
    out = []
    for query in queries:
        prompt = [int(token) for token in query]
        hit = 0
        for length in range(_MIN_PREFIX, len(prompt) + 1):
            if _fingerprint(tuple(prompt[:length])) in keys:
                hit = 1
                break
        out.append(hit)
    return out


def serialize(model):
    keys = model["keys"]
    return _MAGIC + struct.pack(">H", len(keys)) + b"".join(keys)


def deserialize(data):
    if not data.startswith(_MAGIC):
        raise ValueError("unsupported prompt cache artifact")
    count = struct.unpack(">H", data[len(_MAGIC):len(_MAGIC) + 2])[0]
    start = len(_MAGIC) + 2
    keys = [data[start + index * _DIGEST:start + (index + 1) * _DIGEST] for index in range(count)]
    return {"keys": keys}