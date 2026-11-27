"""
Crypto layer for Vortex.

- Key derivation: scrypt (password + random 16-byte salt -> 32-byte key)
- Encryption:     AES-256-GCM (confidentiality + integrity / tamper detection)

Encrypted blob format (all bytes):

    MAGIC(4) | SALT(16) | NONCE(12) | CIPHERTEXT + TAG(16)

The plaintext inside is a small "package" so we can hide both text and files:

    KIND(1) | NAME_LEN(2, big endian) | NAME(utf-8) | DATA
    KIND = 0 -> text message, KIND = 1 -> file
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

MAGIC = b"VTX1"
SALT_LEN = 16
NONCE_LEN = 12
TAG_LEN = 16
HEADER_LEN = len(MAGIC) + SALT_LEN + NONCE_LEN

# scrypt cost settings (n=2^15 is a good balance for an interactive app)
SCRYPT_N = 2**15
SCRYPT_R = 8
SCRYPT_P = 1

KIND_TEXT = 0
KIND_FILE = 1


class DecryptionError(Exception):
    """Wrong password, or the data was changed / damaged."""


@dataclass
class Payload:
    kind: int          # KIND_TEXT or KIND_FILE
    name: str          # file name ("" for text)
    data: bytes        # raw bytes (utf-8 for text)

    @property
    def text(self) -> str:
        return self.data.decode("utf-8", errors="replace")


def derive_key(password: str, salt: bytes) -> bytes:
    """Turn a password into a 256-bit AES key using scrypt."""
    if not password:
        raise ValueError("Password cannot be empty")
    kdf = Scrypt(salt=salt, length=32, n=SCRYPT_N, r=SCRYPT_R, p=SCRYPT_P)
    return kdf.derive(password.encode("utf-8"))


def pack_payload(p: Payload) -> bytes:
    name_b = p.name.encode("utf-8")
    if len(name_b) > 65535:
        raise ValueError("File name too long")
    return struct.pack(">BH", p.kind, len(name_b)) + name_b + p.data


def unpack_payload(raw: bytes) -> Payload:
    if len(raw) < 3:
        raise DecryptionError("Payload too short")
    kind, name_len = struct.unpack(">BH", raw[:3])
    name = raw[3:3 + name_len].decode("utf-8", errors="replace")
    data = raw[3 + name_len:]
    return Payload(kind=kind, name=name, data=data)


def encrypt(plaintext: bytes, password: str) -> bytes:
    """Encrypt bytes with a password. Returns the full blob."""
    salt = os.urandom(SALT_LEN)
    nonce = os.urandom(NONCE_LEN)
    key = derive_key(password, salt)
    # The header is used as "associated data", so changing it is also detected.
    header = MAGIC + salt + nonce
    ct = AESGCM(key).encrypt(nonce, plaintext, header)
    return header + ct


def decrypt(blob: bytes, password: str) -> bytes:
    """Decrypt a blob. Raises DecryptionError on wrong password / tampering."""
    if len(blob) < HEADER_LEN + TAG_LEN or blob[:4] != MAGIC:
        raise DecryptionError("No Vortex data found (bad header)")
    salt = blob[4:4 + SALT_LEN]
    nonce = blob[4 + SALT_LEN:HEADER_LEN]
    header = blob[:HEADER_LEN]
    key = derive_key(password, salt)
    try:
        return AESGCM(key).decrypt(nonce, blob[HEADER_LEN:], header)
    except InvalidTag as e:
        raise DecryptionError("Wrong password or the data was modified") from e


def encrypt_text(message: str, password: str) -> bytes:
    return encrypt(pack_payload(Payload(KIND_TEXT, "", message.encode("utf-8"))), password)


def encrypt_file(name: str, data: bytes, password: str) -> bytes:
    return encrypt(pack_payload(Payload(KIND_FILE, name, data)), password)


def decrypt_payload(blob: bytes, password: str) -> Payload:
    return unpack_payload(decrypt(blob, password))


def overhead_bytes(name: str = "") -> int:
    """Extra bytes added on top of the user's data."""
    return HEADER_LEN + TAG_LEN + 3 + len(name.encode("utf-8"))
