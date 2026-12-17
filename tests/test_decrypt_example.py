"""examples/decrypt_call_file.py against files encrypted as Pine encrypts them.

encrypt() follows the platform's reference implementation of
artifact-encryption/v1, which is checked against Tink.
"""

import base64
import hashlib
import importlib.util
import io
import json
import os
import struct
from pathlib import Path

import httpx
import pytest

pytest.importorskip("cryptography")

from cryptography.exceptions import InvalidTag  # noqa: E402
from cryptography.hazmat.primitives import hashes, serialization  # noqa: E402
from cryptography.hazmat.primitives.asymmetric import padding, rsa  # noqa: E402
from cryptography.hazmat.primitives.ciphers.aead import AESGCM  # noqa: E402
from cryptography.hazmat.primitives.kdf.hkdf import HKDF  # noqa: E402

_SPEC = importlib.util.spec_from_file_location(
    "decrypt_call_file", Path(__file__).parent.parent / "examples" / "decrypt_call_file.py",
)
example = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(example)

CALL_ID = "3f2b8c4e-9a1d-4e6f-8b7a-2c5d9e0f1a3b"
TAG_BYTES = 16
FIRST_SEGMENT = example.SEGMENT_BYTES - example.TINK_HEADER_BYTES - TAG_BYTES


@pytest.fixture(scope="module")
def private_key():
    return rsa.generate_private_key(public_exponent=65537, key_size=3072)


def key_sha256(private_key) -> str:
    der = private_key.public_key().public_bytes(
        serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    return hashlib.sha256(der).hexdigest()


def encrypt(private_key, plaintext: bytes, *, call_id=CALL_ID, variant="unredacted", fmt=example.FORMAT) -> bytes:
    data_key = os.urandom(32)
    oaep = padding.OAEP(mgf=padding.MGF1(hashes.SHA256()), algorithm=hashes.SHA256(), label=None)
    header = json.dumps({
        "format": fmt,
        "key_algorithm": "RSA_OAEP_SHA256",
        "content_algorithm": "AES256_GCM_HKDF_1MB",
        "public_key_sha256": key_sha256(private_key),
        "encrypted_key": base64.b64encode(private_key.public_key().encrypt(data_key, oaep)).decode(),
        "call_id": call_id,
        "variant": variant,
        "name": f"{call_id}.transcript.json",
    }, separators=(",", ":")).encode()
    salt, nonce_prefix = os.urandom(example.SALT_BYTES), os.urandom(example.NONCE_PREFIX_BYTES)
    gcm = AESGCM(HKDF(algorithm=hashes.SHA256(), length=32, salt=salt, info=header).derive(data_key))
    out = struct.pack(">I", len(header)) + header + bytes([example.TINK_HEADER_BYTES]) + salt + nonce_prefix
    segments = [plaintext[:FIRST_SEGMENT]]
    rest = plaintext[len(segments[0]):]
    while rest:
        segments.append(rest[:example.SEGMENT_BYTES - TAG_BYTES])
        rest = rest[example.SEGMENT_BYTES - TAG_BYTES:]
    for index, segment in enumerate(segments):
        nonce = nonce_prefix + struct.pack(">I", index) + bytes([index == len(segments) - 1])
        out += gcm.encrypt(nonce, segment, None)
    return out


def decrypt(private_key, data: bytes, *, call_id=CALL_ID, variant="unredacted", sha256=None) -> bytes:
    dst = io.BytesIO()
    example.decrypt_file(
        io.BytesIO(data), dst, private_key,
        call_id=call_id, variant=variant, public_key_sha256=sha256 or key_sha256(private_key),
    )
    return dst.getvalue()


@pytest.mark.parametrize("size", [
    0, 1, FIRST_SEGMENT, FIRST_SEGMENT + 1, FIRST_SEGMENT + example.SEGMENT_BYTES - TAG_BYTES, 3 * example.SEGMENT_BYTES,
])
def test_decrypts_files_of_every_segment_count(private_key, size):
    plaintext = os.urandom(size)
    assert decrypt(private_key, encrypt(private_key, plaintext)) == plaintext


@pytest.mark.parametrize(("encrypt_args", "decrypt_args", "message"), [
    ({"fmt": "artifact-encryption/v2"}, {}, "unknown format"),
    ({"call_id": "another-call"}, {}, "another call or variant"),
    ({"variant": "redacted"}, {}, "another call or variant"),
    ({}, {"sha256": "0" * 64}, "another key"),
])
def test_refuses_a_file_that_is_not_the_one_expected(private_key, encrypt_args, decrypt_args, message):
    data = encrypt(private_key, b"transcript", **encrypt_args)
    with pytest.raises(ValueError, match=message):
        decrypt(private_key, data, **decrypt_args)


def test_refuses_a_changed_or_cut_file(private_key):
    data = encrypt(private_key, os.urandom(FIRST_SEGMENT + 10))
    changed = bytearray(data)
    changed[-1] ^= 1
    with pytest.raises(InvalidTag):
        decrypt(private_key, bytes(changed))
    with pytest.raises((InvalidTag, ValueError)):
        decrypt(private_key, data[:-20])


def test_download_checks_the_sha256_without_pine_credentials():
    content = b"encrypted file"
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, content=content)

    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        assert example.download("https://storage.example/a.enc", hashlib.sha256(content).hexdigest(), http) == content
        with pytest.raises(ValueError, match="sha256"):
            example.download("https://storage.example/a.enc", "0" * 64, http)
    assert all("Authorization" not in request.headers for request in requests)
