"""Download and decrypt the encrypted files of one recorded call.

See docs/http-api.md#decrypt-a-file for the format. Needs the SDK and
`cryptography`:

    pip install pine-assistant cryptography
    PINE_API_KEY=pine_sk_... PINE_USER_ID=<managed user id> \
        python examples/decrypt_call_file.py <call_id> private.pem out/

It writes each ready file as out/<variant>.<audio|transcript>. The private key
never leaves this machine.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import struct
from pathlib import Path
from typing import BinaryIO

import httpx
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from pine_assistant import PineAI

FORMAT = "artifact-encryption/v1"
SEGMENT_BYTES = 1 << 20
SALT_BYTES = 32
NONCE_PREFIX_BYTES = 7
TINK_HEADER_BYTES = 1 + SALT_BYTES + NONCE_PREFIX_BYTES


def read_up_to(src: BinaryIO, n: int) -> bytes:
    """Reads n bytes, or fewer only at the end of src."""
    data = b""
    while len(data) < n:
        chunk = src.read(n - len(data))
        if not chunk:
            break
        data += chunk
    return data


def read_exact(src: BinaryIO, n: int) -> bytes:
    data = read_up_to(src, n)
    if len(data) != n:
        raise ValueError("the file is cut short")
    return data


def decrypt_file(
    src: BinaryIO, dst: BinaryIO, private_key, *, call_id: str, variant: str, public_key_sha256: str,
) -> None:
    """Decrypts one file of the call and variant it must belong to, with the key the call names.

    Check the download against the file's sha256 in the call first: the
    header does not tell an audio from a transcript of the same variant.
    Segments are written to dst as they decrypt, so make dst a buffer and use
    it only once the whole file has decrypted.
    """
    (header_len,) = struct.unpack(">I", read_exact(src, 4))
    header_bytes = read_exact(src, header_len)
    header = json.loads(header_bytes)
    if header.get("format") != FORMAT:
        raise ValueError(f"unknown format {header.get('format')!r}")
    if (header.get("call_id"), header.get("variant")) != (call_id, variant):
        raise ValueError("the file belongs to another call or variant")
    if header.get("public_key_sha256") != public_key_sha256:
        raise ValueError("the file was encrypted with another key")
    data_key = private_key.decrypt(
        base64.b64decode(header["encrypted_key"]),
        padding.OAEP(mgf=padding.MGF1(hashes.SHA256()), algorithm=hashes.SHA256(), label=None),
    )
    if read_exact(src, 1)[0] != TINK_HEADER_BYTES:
        raise ValueError("malformed content header")
    salt, nonce_prefix = read_exact(src, SALT_BYTES), read_exact(src, NONCE_PREFIX_BYTES)
    key = HKDF(algorithm=hashes.SHA256(), length=32, salt=salt, info=header_bytes).derive(data_key)
    gcm = AESGCM(key)
    segment, index = read_up_to(src, SEGMENT_BYTES - TINK_HEADER_BYTES), 0
    while True:
        following = read_up_to(src, SEGMENT_BYTES)
        last = not following
        nonce = nonce_prefix + struct.pack(">I", index) + bytes([last])
        dst.write(gcm.decrypt(nonce, segment, None))
        if last:
            return
        segment, index = following, index + 1


def download(url: str, sha256: str, http: httpx.Client) -> bytes:
    """Downloads a signed URL without Pine's credentials and checks it against the call's sha256."""
    response = http.get(url)
    response.raise_for_status()
    if hashlib.sha256(response.content).hexdigest() != sha256:
        raise ValueError("the download does not match the call's sha256")
    return response.content


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("call_id")
    parser.add_argument("private_key", type=Path, help="the PEM private key of the key the call names")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    private_key = serialization.load_pem_private_key(args.private_key.read_bytes(), password=None)
    with PineAI(api_key=os.environ["PINE_API_KEY"], user_id=os.environ["PINE_USER_ID"]) as client:
        call = client.phone_calls.get(args.call_id)
    if call.artifacts is None or call.artifacts.encryption is None:
        raise SystemExit("the call has no encrypted files")
    args.output.mkdir(parents=True, exist_ok=True)
    with httpx.Client() as http:
        for variant in ("redacted", "unredacted"):
            files = getattr(call.artifacts, variant)
            for kind in ("audio", "transcript"):
                file = getattr(files, kind) if files else None
                if file is None or file.status != "ready" or not file.url or not file.sha256:
                    continue
                encrypted = download(file.url, file.sha256, http)
                plaintext = io.BytesIO()
                decrypt_file(
                    io.BytesIO(encrypted), plaintext, private_key,
                    call_id=call.call_id,
                    variant=variant,
                    public_key_sha256=call.artifacts.encryption.public_key_sha256,
                )
                (args.output / f"{variant}.{kind}").write_bytes(plaintext.getvalue())
                print(f"wrote {variant}.{kind}")


if __name__ == "__main__":
    main()
