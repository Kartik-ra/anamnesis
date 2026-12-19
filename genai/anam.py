"""The .anam file: the whole semantic representation of a clip, and nothing else.
The decoder reads ONLY this file (the original video is never opened by it).

Layout:  b'ANAM' version(1)  then chunks:  tag(4) length(4, little-endian) payload
  META  JSON: fps, frame count, sample rate, codec ranges, models needed to decode
  PHOT  key photos (AV1 stills, ~5 kB each) with the frame each one starts at: who the person is,
        what the room looks like; Aletheia adds one only when appearance really changed
  MOTN  motion packets (see below) - how the head and face move, 69 numbers per frame
  VOIC  Mimi speech tokens, 11 bits each - the voice
  WORD  transcript with word times (zlib JSON) - what is said
  EVNT  derived events (zlib JSON) - speaking turns, nods, head turns, held expressions

Motion packet: 4-byte header [frames since last packet][kind][seq][count] + payload
  kind 0 = refresh (all 69 bytes), 1 = pairs (index, value), 2 = bitmask (9 bytes) + values.
  A frame with no packet means "nothing visibly changed" (DTX).

usage: python anam.py inspect <file.anam>"""
import json
import struct
import sys
import zlib

import numpy as np

import codec

MAGIC = b'ANAM'
VERSION = 1


# ---- motion bitstream ----------------------------------------------------------------------
def motion_encode(values, fps=25, dead=(1, 1, 2), refresh_s=3.0):
    th = np.array([dead[0]] * 3 + [dead[1]] * 3 + [dead[2]] * 63)
    out = bytearray()
    sent, last_refresh, last_pkt, seq = None, -1e9, -1, 0
    for i, v in enumerate(values):
        q = codec.quantize(v)
        if sent is None or i / fps - last_refresh >= refresh_s:
            sent = q.copy()
            last_refresh = i / fps
            kind, ch, body = 0, np.arange(codec.N), bytes(q.astype(np.uint8))
        else:
            ch = np.nonzero(np.abs(q - sent) >= th)[0]
            if len(ch) == 0:
                continue
            sent[ch] = q[ch]
            pairs = bytes(np.stack([ch, q[ch]], 1).astype(np.uint8).reshape(-1))
            mask = np.zeros(codec.N + 7, np.uint8)
            mask[ch] = 1
            bm = np.packbits(mask[: codec.MASK * 8]).tobytes() + bytes(q[ch].astype(np.uint8))
            kind, body = (1, pairs) if len(pairs) <= len(bm) else (2, bm)
        gap = i - last_pkt
        assert gap < 256
        out += bytes([gap, kind, seq & 255, len(ch) & 255]) + body
        last_pkt, seq = i, seq + 1
    return bytes(out)


def motion_decode(data, frames):
    vals = np.zeros((frames, codec.N), np.float32)
    q = np.zeros(codec.N, np.int32)
    pos, frame, cur = 0, -1, 0
    while pos < len(data):
        gap, kind, _seq, count = data[pos:pos + 4]
        pos += 4
        nxt = frame + gap
        if frame >= 0:
            vals[frame:nxt] = codec.dequantize(q)  # hold until the next packet
        frame = nxt
        if kind == 0:
            q = np.frombuffer(data[pos:pos + codec.N], np.uint8).astype(np.int32)
            pos += codec.N
        elif kind == 1:
            p = np.frombuffer(data[pos:pos + 2 * count], np.uint8).reshape(-1, 2)
            q = q.copy()
            q[p[:, 0]] = p[:, 1]
            pos += 2 * count
        else:
            mask = np.unpackbits(np.frombuffer(data[pos:pos + codec.MASK], np.uint8))[: codec.N].astype(bool)
            pos += codec.MASK
            q = q.copy()
            q[mask] = np.frombuffer(data[pos:pos + count], np.uint8)
            pos += count
    vals[frame:] = codec.dequantize(q)
    return vals


# ---- events: the human-readable layer -----------------------------------------------------
def derive_events(values, words, fps=25, expr=None):
    """Turn numbers into things a person would say about the clip.
    expr: optional (T, 4) blendshape scores (smile, brows_up, eyes_closed, mouth_open) from expressions.py."""
    ev = []
    yaw, pitch = values[:, 1], values[:, 0]
    sm = lambda x: np.convolve(x, np.ones(9) / 9, 'same')
    yaw, pitch = sm(yaw), sm(pitch)
    # head turns: yaw away from the clip's median by > 12 degrees for > 0.4 s
    med = np.median(yaw)
    side = np.where(yaw - med > 12, 1, np.where(yaw - med < -12, -1, 0))
    i = 0
    while i < len(side):
        j = i
        while j < len(side) and side[j] == side[i]:
            j += 1
        if side[i] and j - i > 0.4 * fps:
            ev.append({'t0': round(i / fps, 2), 't1': round(j / fps, 2), 'what': 'looks ' + ('right' if side[i] > 0 else 'left')})
        i = j
    # nods: pitch swings > 8 degrees within 0.8 s
    d = pitch - sm(sm(pitch))
    k = 0
    while k < len(d):
        w = d[k:k + int(0.8 * fps)]
        if len(w) and w.max() - w.min() > 10:
            ev.append({'t0': round(k / fps, 2), 't1': round((k + len(w)) / fps, 2), 'what': 'nods'})
            k += len(w)
        else:
            k += 3
    # expressions (FACS-like blendshapes read on the sender): held for at least 0.3 s.
    # The threshold adapts to the person (like automatic gain control): some people's brows move all the time while
    # they talk, so a raise must also clear this speaker's own 90th percentile by a margin.
    if expr is not None:
        for j, name, base in ((0, 'smiles', 0.35), (1, 'raises eyebrows', 0.5)):
            x = np.nan_to_num(np.convolve(np.nan_to_num(expr[:, j]), np.ones(5) / 5, 'same'))
            thr = max(base, float(np.percentile(x, 90)) + 0.15)
            on = x > thr
            i = 0
            while i < len(on):
                j2 = i
                while j2 < len(on) and on[j2] == on[i]:
                    j2 += 1
                if on[i] and j2 - i >= 0.3 * fps:
                    ev.append({'t0': round(i / fps, 2), 't1': round(j2 / fps, 2), 'what': name})
                i = j2
    # merge back-to-back events of the same kind (one long nod, not six)
    ev.sort(key=lambda e: e['t0'])
    merged = []
    for e in ev:
        if merged and merged[-1]['what'] == e['what'] and e['t0'] - merged[-1]['t1'] < 0.3:
            merged[-1]['t1'] = e['t1']
        else:
            merged.append(dict(e))
    ev = merged
    # speaking turns from the words: a pause > 0.7 s or a sentence end ends a turn; a turn longer than 6 s also ends at
    # a short pause, and at the latest after 8 s (Whisper sometimes drops punctuation for a whole window)
    if words:
        s = words[0]
        last = s
        txt = [s['w']]
        for w in words[1:]:
            pause, age = w['t0'] - last['t1'], w['t0'] - s['t0']
            if pause > 0.7 or last['w'].rstrip()[-1:] in '.?!' or (age > 6 and pause > 0.15) or age > 8:
                ev.append({'t0': s['t0'], 't1': last['t1'], 'what': 'says: ' + ' '.join(txt)})
                s, txt = w, []
            txt.append(w['w'])
            last = w
        ev.append({'t0': s['t0'], 't1': last['t1'], 'what': 'says: ' + ' '.join(txt)})
    return sorted(ev, key=lambda e: e['t0'])


# ---- container ----------------------------------------------------------------------------
def pack_photos(photos):
    """photos: list of (frame, bytes)"""
    return bytes([len(photos)]) + b''.join(struct.pack('<II', f, len(d)) + d for f, d in photos)


def unpack_photos(b):
    out, pos = [], 1
    for _ in range(b[0]):
        f, n = struct.unpack('<II', b[pos:pos + 8])
        out.append((f, b[pos + 8:pos + 8 + n]))
        pos += 8 + n
    return out


def pack_patches(eps):
    """PTCH: repair-layer patches. Per stretch: start, end (frames, u16), box x0 y0 x1 y1 (u16), patch size W H (u16),
    byte count (u32), then the AV1 stream of the region (repair.py)."""
    out = bytearray(struct.pack('<H', len(eps)))
    for e in eps:
        out += struct.pack('<8HI', e['start'], e['end'], *e['box'], *e['size'], len(e['data'])) + e['data']
    return bytes(out)


def unpack_patches(b):
    n, pos, eps = struct.unpack('<H', b[:2])[0], 2, []
    for _ in range(n):
        s, e, x0, y0, x1, y1, W, H, L = struct.unpack('<8HI', b[pos:pos + 20])
        pos += 20
        eps.append({'start': s, 'end': e, 'box': [x0, y0, x1, y1], 'size': [W, H], 'data': b[pos:pos + L]})
        pos += L
    return eps


def add_chunk(src, dst, tag, data):
    """Copy an .anam file and append one chunk (e.g. the repair layer) without touching the others."""
    b = open(src, 'rb').read()
    with open(dst, 'wb') as f:
        f.write(b + tag + struct.pack('<I', len(data)) + data)


def write(path, meta, photos, motion, voice=b'', words=None, events=None):
    chunks = [(b'META', json.dumps(meta, separators=(',', ':')).encode()), (b'PHOT', pack_photos(photos)), (b'MOTN', motion)]
    if voice:
        chunks.append((b'VOIC', voice))
    if words is not None:
        chunks.append((b'WORD', zlib.compress(json.dumps(words, ensure_ascii=False, separators=(',', ':')).encode(), 9)))
    if events is not None:
        chunks.append((b'EVNT', zlib.compress(json.dumps(events, ensure_ascii=False, separators=(',', ':')).encode(), 9)))
    with open(path, 'wb') as f:
        f.write(MAGIC + bytes([VERSION]))
        for tag, data in chunks:
            f.write(tag + struct.pack('<I', len(data)) + data)
    return {tag.decode(): len(data) + 8 for tag, data in chunks}


def read(path):
    b = open(path, 'rb').read()
    assert b[:4] == MAGIC, 'not an .anam file'
    pos, out = 5, {}
    while pos < len(b):
        tag, n = b[pos:pos + 4].decode(), struct.unpack('<I', b[pos + 4:pos + 8])[0]
        out[tag] = b[pos + 8:pos + 8 + n]
        pos += 8 + n
    out['META'] = json.loads(out['META'])
    if out['META'].get('motion', {}).get('entropy') == 'lzma':
        import lzma
        out['MOTN'] = lzma.decompress(out['MOTN'])
    out['PHOT'] = unpack_photos(out['PHOT'])
    for k in ('WORD', 'EVNT'):
        if k in out:
            out[k] = json.loads(zlib.decompress(out[k]))
    if 'PTCH' in out:
        out['PTCH'] = unpack_patches(out['PTCH'])
    return out


def chunk_sizes(path):
    """Bytes each chunk takes in the file, its 8-byte header included (walks the chunk list, never searches)."""
    b = open(path, 'rb').read()
    assert b[:4] == MAGIC, 'not an .anam file'
    pos, out = 5, {}
    while pos < len(b):
        tag, n = b[pos:pos + 4].decode(), struct.unpack('<I', b[pos + 4:pos + 8])[0]
        out[tag] = n + 8
        pos += 8 + n
    return out


def inspect(path):
    import os
    a = read(path)
    m = a['META']
    dur = m['frames'] / m['fps']
    size = os.path.getsize(path)
    print(f'{path}: {size:,} bytes for {dur:.1f} s  ->  {size * 8 / dur / 1000:.2f} kb/s including the photo')
    raw = open(path, 'rb').read()
    for tag in ('PHOT', 'MOTN', 'VOIC', 'WORD', 'EVNT', 'PTCH'):
        i = raw.find(tag.encode(), 5)
        if i > 0:
            n = struct.unpack('<I', raw[i + 4:i + 8])[0]
            print(f'  {tag}  {n:>7,} B  {n * 8 / dur / 1000:5.2f} kb/s')
    print('  key photos at', ', '.join(f'{f / m["fps"]:.1f} s ({len(d):,} B)' for f, d in a['PHOT']))
    print('  META ', json.dumps(m))
    if 'WORD' in a:
        print('  WORD  "' + a['WORD']['text'] + '"')
    if 'PTCH' in a:
        print('  PTCH  repair patches (hands):', ', '.join(f"{e['start'] / m['fps']:.1f}-{e['end'] / m['fps']:.1f} s" for e in a['PTCH']))
    if 'EVNT' in a:
        print('  EVNT')
        for e in a['EVNT']:
            print(f"    {e['t0']:6.2f}-{e['t1']:6.2f} s  {e['what']}")


if __name__ == '__main__':
    if sys.argv[1] == 'inspect':
        inspect(sys.argv[2])
