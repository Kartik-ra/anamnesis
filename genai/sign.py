# Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
"""Who made this .anam file? One permanent Ed25519 key per sender.

The signature covers every byte of the file before it. It proves something only against a public key you already have
from that person: a file that merely carries a key proves nothing, because anyone can make a key.

usage: python sign.py keygen                      make your key once (kept in your user folder, never in the project)
       python sign.py public                      print your public key, to give to people
       python sign.py sign <file.anam>
       python sign.py trust <name> <public key>   remember someone's key, received in person or on a trusted channel
       python sign.py verify <file.anam>

Ed25519 follows RFC 8032 and is checked against its test vectors. It is plain Python, not hardened against someone
timing it on the same computer."""
import ctypes
import hashlib
import json
import os
import struct
import sys

import anam

P = 2 ** 255 - 19
L = 2 ** 252 + 27742317777372353535851937790883648493
D = -121665 * pow(121666, P - 2, P) % P
HOME = os.path.join(os.path.expanduser('~'), '.anamnesis')
CONTEXT = b'anamnesis file v2\0'


def _add(p, q):
    a, b = (p[1] - p[0]) * (q[1] - q[0]) % P, (p[1] + p[0]) * (q[1] + q[0]) % P
    c, d = 2 * p[3] * q[3] * D % P, 2 * p[2] * q[2] % P
    e, f, g, h = b - a, d - c, d + c, b + a
    return e * f % P, g * h % P, f * g % P, e * h % P


def _mul(s, p):
    q = (0, 1, 1, 0)
    while s:
        if s & 1:
            q = _add(q, p)
        p, s = _add(p, p), s >> 1
    return q


def _x(y, sign):
    if y >= P:
        return None
    x2 = (y * y - 1) * pow(D * y * y + 1, P - 2, P) % P
    x = pow(x2, (P + 3) // 8, P)
    if (x * x - x2) % P:
        x = x * pow(2, (P - 1) // 4, P) % P
    if (x * x - x2) % P or (x == 0 and sign):
        return None
    return P - x if x & 1 != sign else x


_y = 4 * pow(5, P - 2, P) % P
BASE = (_x(_y, 0), _y, 1, _x(_y, 0) * _y % P)


def _pack(p):
    z = pow(p[2], P - 2, P)
    return (p[1] * z % P | (p[0] * z % P & 1) << 255).to_bytes(32, 'little')


def _unpack(b):
    y = int.from_bytes(b, 'little')
    x = _x(y & ((1 << 255) - 1), y >> 255)
    return None if x is None else (x, y & ((1 << 255) - 1), 1, x * (y & ((1 << 255) - 1)) % P)


def _expand(secret):
    h = hashlib.sha512(secret).digest()
    return int.from_bytes(h[:32], 'little') & ((1 << 254) - 8) | (1 << 254), h[32:]


def _hash(*parts):
    return int.from_bytes(hashlib.sha512(b''.join(parts)).digest(), 'little') % L


def public_key(secret):
    return _pack(_mul(_expand(secret)[0], BASE))


def sign_bytes(secret, message):
    a, prefix = _expand(secret)
    pub, r = _pack(_mul(a, BASE)), _hash(prefix, message)
    R = _pack(_mul(r, BASE))
    return R + ((r + _hash(R, pub, message) * a) % L).to_bytes(32, 'little')


def check_bytes(pub, message, sig):
    if len(pub) != 32 or len(sig) != 64:
        return False
    A, R, s = _unpack(pub), _unpack(sig[:32]), int.from_bytes(sig[32:], 'little')
    if A is None or R is None or s >= L or _mul(8, A)[0] == 0:  # the last test refuses keys that fit any message
        return False
    p, q = _mul(s, BASE), _add(R, _mul(_hash(sig[:32], pub, message), A))
    return (p[0] * q[2] - q[0] * p[2]) % P == 0 and (p[1] * q[2] - q[1] * p[2]) % P == 0


# ---- the key at rest ---------------------------------------------------------------------------
def _dpapi(data, lock):
    """Windows ties the stored key to the user's account, so a copied key file is useless elsewhere."""
    class Blob(ctypes.Structure):
        _fields_ = [('n', ctypes.c_uint32), ('p', ctypes.POINTER(ctypes.c_char))]
    src, out = Blob(len(data), ctypes.cast(ctypes.create_string_buffer(data, len(data)), ctypes.POINTER(ctypes.c_char))), Blob()
    f = ctypes.windll.crypt32.CryptProtectData if lock else ctypes.windll.crypt32.CryptUnprotectData
    if not f(ctypes.byref(src), None, None, None, None, 1, ctypes.byref(out)):
        raise OSError('Windows could not open the stored key (another user account or computer?)')
    res = ctypes.string_at(out.p, out.n)
    free = ctypes.windll.kernel32.LocalFree
    free.argtypes = [ctypes.c_void_p]
    free(out.p)
    return res


def make_key(home=HOME):
    path = os.path.join(home, 'sender.key')
    os.makedirs(home, exist_ok=True)
    secret = os.urandom(32)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_BINARY', 0), 0o600)  # never overwrites a key
    with os.fdopen(fd, 'wb') as f:
        f.write(_dpapi(secret, True) if os.name == 'nt' else secret)
    return public_key(secret)


def my_key(home=HOME):
    with open(os.path.join(home, 'sender.key'), 'rb') as f:
        b = f.read()
    return _dpapi(b, False) if os.name == 'nt' else b


def known(home=HOME):
    p = os.path.join(home, 'known_senders.json')
    if not os.path.exists(p):
        return {}
    with open(p, encoding='utf-8') as f:
        return json.load(f)


def trust(name, pub_hex, home=HOME):
    if len(bytes.fromhex(pub_hex)) != 32:
        raise ValueError('a public key is 64 hexadecimal digits')
    k = known(home)
    if k.get(name, pub_hex.lower()) != pub_hex.lower():
        raise ValueError(f'{name} already has a different key; remove it from known_senders.json first if that is right')
    k[name] = pub_hex.lower()
    os.makedirs(home, exist_ok=True)
    with open(os.path.join(home, 'known_senders.json'), 'w', encoding='utf-8') as f:
        json.dump(k, f, indent=1)


# ---- files -------------------------------------------------------------------------------------
def _body(items):
    return anam.MAGIC + bytes([2]) + b''.join(t.encode() + struct.pack('<I', len(d)) + d for t, d in items)


def sign_file(path, secret):
    b = open(path, 'rb').read()
    if b[4:5] != b'\x02':
        raise ValueError('only version 2 files can be signed')
    items = [c for c in anam.chunks(b) if c[0] not in ('HASH', 'SIGN')]
    anam.save(path, 2, items + [('SIGN', public_key(secret) + sign_bytes(secret, CONTEXT + _body(items)))])


def verify_file(path, senders):
    """(status, detail). Status: 'verified' (a sender you know), 'unknown', 'unsigned' or 'invalid'."""
    try:
        items = [c for c in anam.chunks(open(path, 'rb').read()) if c[0] != 'HASH']
    except ValueError as e:
        return 'invalid', str(e)
    if not any(t == 'SIGN' for t, _ in items):
        return 'unsigned', 'the file carries no signature'
    (tag, d), items = items[-1], items[:-1]
    if tag != 'SIGN' or any(t == 'SIGN' for t, _ in items) or not check_bytes(d[:32], CONTEXT + _body(items), d[32:]):
        return 'invalid', 'the content was changed after signing'
    for name, pub in senders.items():
        if bytes.fromhex(pub) == d[:32]:
            return 'verified', name
    return 'unknown', 'intact, but signed with a key you do not know: ' + d[:32].hex()


if __name__ == '__main__':
    cmd, args = (sys.argv + [''])[1], sys.argv[2:]
    if cmd == 'keygen':
        print('your public key:', make_key().hex())
    elif cmd == 'public':
        print(public_key(my_key()).hex())
    elif cmd == 'sign' and args:
        sign_file(args[0], my_key())
        print('signed', args[0])
    elif cmd == 'trust' and len(args) == 2:
        trust(*args)
    elif cmd == 'verify' and args:
        status, detail = verify_file(args[0], known())
        print(f'{status}: {detail}')
        sys.exit(status != 'verified')
    else:
        sys.exit(__doc__)
