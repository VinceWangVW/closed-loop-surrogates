"""Recorded one-dimensional production seed identities."""
import hashlib


def e10_seed(identity, stream):
    if (not identity.startswith("e10/production/") or "\x00" in identity or
            not stream or "\x00" in stream):
        raise ValueError("E10 seeds require a production identity and separate stream")
    payload = f"{identity}\0{stream}".encode()
    raw = hashlib.blake2b(payload, person=b"pde-e10-stage2", digest_size=8).digest()
    return (44 << 56) | (int.from_bytes(raw, "big") & ((1 << 56) - 1))


def _seed(stream_id, identity, label):
    if not identity or not label or "\0" in identity or "\0" in label:
        raise ValueError("E11 seed identity and label must be unambiguous")
    raw = hashlib.blake2b(f"{identity}\0{label}".encode(), person=b"pde-e11-seed-v1",
                         digest_size=8).digest()
    return (stream_id << 56) | (int.from_bytes(raw, "big") & ((1 << 56) - 1))


def e11_seed(identity, label):
    if not identity.startswith("e11/oned/production/"):
        raise ValueError("E11 seeds require a one-dimensional production identity")
    return _seed(48, identity, label)
