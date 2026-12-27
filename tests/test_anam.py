# Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
"""Tests of the .anam pipeline that need no video, GPU or network.
usage (audio venv, from the repository root): genai/.venv-audio/Scripts/python -m unittest discover -s tests -v"""
import lzma
import os
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GENAI = os.path.join(ROOT, 'genai')
sys.path.insert(0, GENAI)

import anam          # noqa: E402
import codec         # noqa: E402
import motion_coder  # noqa: E402
import sign          # noqa: E402
from entropy import Decoder, Encoder  # noqa: E402

WORDS = {'text': 'hello there. MOTN is a tag', 'words': [
    {'w': 'hello', 't0': 0.2, 't1': 0.5}, {'w': 'there.', 't0': 0.55, 't1': 0.9},
    {'w': 'MOTN', 't0': 1.8, 't1': 2.1}, {'w': 'is', 't0': 2.05, 't1': 2.2},  # overlaps, as Whisper sometimes does
    {'w': 'a', 't0': 2.2, 't1': 2.3}, {'w': 'tag', 't0': 2.3, 't1': 2.6}]}


def face(T=300, seed=0):
    r, t = np.random.default_rng(seed), np.arange(T) / 25
    v = np.zeros((T, codec.N), np.float32)
    v[:, 0], v[:, 1], v[:, 2], v[:, 5] = 6 * np.sin(.8 * t), 20 * np.sin(.5 * t), 2 * np.cos(.4 * t), 1.2
    for c in range(6, codec.N):
        v[:, c] = .03 * np.sin((.5 + .3 * (c % 7)) * t + c) + r.normal(0, .002, T)
    return v


class Entropy(unittest.TestCase):
    def test_round_trip_with_very_rare_and_very_common_symbols(self):
        r = np.random.default_rng(1)
        f = np.array([1, 1, 200000, 7, 3])
        cum = np.concatenate([[0], np.cumsum(f)])
        syms = r.choice(5, 3000, p=[.05, .05, .8, .05, .05])
        e = Encoder()
        for s in syms:
            e.encode(int(cum[s]), int(f[s]), int(cum[-1]))
            e.uniform(int(s) * 100, 2048)
        d = Decoder(e.finish())
        for s in syms:
            got = int(np.searchsorted(cum, d.target(int(cum[-1])), side='right')) - 1
            d.consume(int(cum[got]), int(f[got]), int(cum[-1]))
            self.assertEqual((got, d.uniform(2048)), (s, s * 100))


class Motion(unittest.TestCase):
    def check(self, v):
        q = motion_coder.quantize_track(v)
        data = motion_coder.encode(v)
        self.assertTrue((motion_coder.decode_track(data) == q).all())
        return data

    def test_exact_and_smaller_than_version_1(self):
        v = face()
        self.assertLess(len(self.check(v)), len(lzma.compress(anam.motion_encode(v), preset=9)))

    def test_edge_cases(self):
        self.check(face(1))
        self.check(face(2))
        self.check(np.repeat(face(1), 600, 0))                                         # nobody moves for 24 s
        self.check(np.random.default_rng(2).uniform(-60, 60, (60, codec.N)))           # every channel jumps, and clips

    def test_dead_band_bounds_the_error(self):
        v = face()
        err = np.abs(motion_coder.quantize_track(v) - codec.quantize(v))
        self.assertLessEqual(err[:, :6].max(), 1)
        self.assertLessEqual(err[:, 6:].max(), 1)

    def test_contexts_match_between_encoder_and_decoder_for_few_channels(self):
        q = motion_coder.quantize_track(face())[:, :6]
        self.assertTrue((motion_coder.decode_track(motion_coder.encode_track(q, np.arange(6)), np.arange(6)) == q).all())

    def test_version_1_packets_survive_a_long_still_stretch(self):
        v = np.repeat(face(1), 700, 0)
        v[650:, 0] += 5
        got = anam.motion_decode(anam.motion_encode(v, refresh_s=1e9), len(v))
        self.assertTrue(np.allclose(got, codec.dequantize(codec.quantize(v))))

    def test_clipping_is_reported(self):
        v = face(10)
        self.assertEqual(codec.clipped(v), 0)
        v[3, 1] = 70
        self.assertAlmostEqual(codec.clipped(v), .1)


class Container(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.dir.name, 'a.anam')
        self.v = face(100)
        self.meta = {'fps': 25, 'frames': 100, 'motion': {'entropy': 'context'}}
        self.events = anam.derive_events(self.v, WORDS['words'])
        anam.write(self.path, self.meta, [(0, b'PHOTO MOTN')], motion_coder.encode(self.v), b'voice', WORDS, self.events)

    def tearDown(self):
        self.dir.cleanup()

    def test_everything_comes_back(self):
        a = anam.read(self.path)
        self.assertEqual((a['META'], a['PHOT'], a['VOIC'], a['WORD']), (self.meta, [(0, b'PHOTO MOTN')], b'voice', WORDS))
        self.assertEqual(a['EVNT'], self.events)
        self.assertTrue(np.allclose(anam.motion_values(a), self.v, atol=.36))
        self.assertEqual(5 + sum(anam.chunk_sizes(self.path).values()), os.path.getsize(self.path))

    def test_any_damage_is_noticed(self):
        b = open(self.path, 'rb').read()
        for i in range(0, len(b), 7):
            bad = bytearray(b)
            bad[i] ^= 1
            open(self.path, 'wb').write(bad)
            with self.assertRaises(ValueError, msg=f'byte {i}'):
                anam.read(self.path)
        for n in (0, 4, 5, 9, len(b) // 2, len(b) - 24, len(b) - 1):
            open(self.path, 'wb').write(b[:n])
            with self.assertRaises(ValueError, msg=f'cut at {n}'):
                anam.read(self.path)

    def test_added_chunk_keeps_the_rest_and_the_checksum(self):
        out = os.path.join(self.dir.name, 'b.anam')
        ep = {'start': 1, 'end': 5, 'box': [0, 0, 16, 16], 'size': [16, 16], 'data': b'xyz'}
        anam.add_chunk(self.path, out, b'PTCH', anam.pack_patches([ep]))
        a = anam.read(out)
        self.assertEqual((a['PTCH'], a['WORD']), ([ep], WORDS))

    def test_version_1_files_still_open(self):
        import json
        import zlib
        z = lambda x: zlib.compress(json.dumps(x).encode())
        parts = [(b'META', json.dumps({'fps': 25, 'frames': 100, 'motion': {'entropy': 'lzma'}}).encode()),
                 (b'PHOT', anam.pack_photos([(0, b'p')])), (b'MOTN', lzma.compress(anam.motion_encode(self.v))),
                 (b'WORD', z(WORDS)), (b'EVNT', z(self.events))]
        open(self.path, 'wb').write(b'ANAM\x01' + b''.join(t + struct.pack('<I', len(d)) + d for t, d in parts))
        a = anam.read(self.path)
        self.assertEqual((a['WORD'], a['EVNT']), (WORDS, self.events))
        self.assertTrue(np.allclose(anam.motion_values(a), self.v, atol=.36))

    def test_search(self):
        self.assertEqual([h['t0'] for h in anam.search(self.path, 'motn is')], [1.8])
        self.assertEqual(anam.search(self.path, 'absent'), [])
        self.assertEqual(anam.search(self.path, ' '), [])


class Signing(unittest.TestCase):
    def test_rfc_8032_vectors(self):
        for secret, pub, msg, sig in (
            ('9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60', 'd75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a', '',
             'e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b'),
            ('4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb', '3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c', '72',
             '92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00')):
            secret, pub, msg, sig = map(bytes.fromhex, (secret, pub, msg, sig))
            self.assertEqual(sign.public_key(secret), pub)
            self.assertEqual(sign.sign_bytes(secret, msg), sig)
            self.assertTrue(sign.check_bytes(pub, msg, sig))
            self.assertFalse(sign.check_bytes(pub, msg + b'x', sig))

    def test_changed_resigned_and_unsigned_files_are_told_apart(self):
        with tempfile.TemporaryDirectory() as d:
            f, a, b = os.path.join(d, 'a.anam'), bytes(range(32)), bytes(range(1, 33))
            items = [('META', b'{}'), ('MOTN', b'motion'), ('WORD', b'words')]
            anam.save(f, 2, items)
            friends = {'Asha': sign.public_key(a).hex()}
            self.assertEqual(sign.verify_file(f, friends)[0], 'unsigned')
            sign.sign_file(f, a)
            self.assertEqual(sign.verify_file(f, friends), ('verified', 'Asha'))
            signature = dict(anam.chunks(open(f, 'rb').read()))['SIGN']
            for i in range(len(items)):  # every layer is covered, even when the checksum is made to fit again
                changed = list(items)
                changed[i] = (items[i][0], items[i][1] + b'!')
                anam.save(f, 2, changed + [('SIGN', signature)])
                self.assertEqual(sign.verify_file(f, friends)[0], 'invalid')
            anam.save(f, 2, items + [('SIGN', signature), ('EVNT', b'added')])
            self.assertEqual(sign.verify_file(f, friends)[0], 'invalid')
            anam.save(f, 2, changed)
            sign.sign_file(f, b)  # a forger's own key makes a valid signature, but not from anyone we know
            self.assertEqual(sign.verify_file(f, friends)[0], 'unknown')

    def test_key_is_kept_and_never_overwritten(self):
        with tempfile.TemporaryDirectory() as d:
            pub = sign.make_key(d)
            self.assertEqual(sign.public_key(sign.my_key(d)), pub)
            self.assertRaises(FileExistsError, sign.make_key, d)
            sign.trust('Asha', pub.hex(), d)
            self.assertRaises(ValueError, sign.trust, 'Asha', '00' * 32, d)


class Events(unittest.TestCase):
    def test_empty_words_do_not_split_sentences(self):
        w = [{'w': '', 't0': 0, 't1': .1}, {'w': 'good', 't0': .1, 't1': .3}, {'w': ' ', 't0': .3, 't1': .3},
             {'w': 'morning', 't0': .3, 't1': .6}]
        self.assertEqual([e['what'] for e in anam.speaking_turns(w)], ['says: good morning'])
        self.assertEqual(anam.speaking_turns([]), [])


class DemoFile(unittest.TestCase):
    def test_the_file_we_ship_reads_the_same_on_every_system(self):
        a = anam.read(os.path.join(ROOT, 'demo', 'anam_file', 'talk.anam'))
        v = anam.motion_values(a)
        self.assertEqual(v.shape, (1024, 69))
        # The coder adapts as it reads, so one wrong symbol anywhere would spoil the last frame.
        self.assertTrue(np.allclose(v[-1, :6], [2.294, 8.294, -1.941, -.129, .106, 1.265], atol=1e-3))
        self.assertTrue(np.allclose(v[:, :6].mean(0), [3.639, 3.128, -1.156, -.076, .115, 1.367], atol=1e-3))


class Photo(unittest.TestCase):
    def test_photo_round_trip(self):
        import cv2
        import photo
        img = cv2.GaussianBlur(np.random.default_rng(0).integers(0, 255, (512, 512, 3), np.uint8), (0, 0), 12)
        out = photo.decode_still(photo.encode_still(img))
        self.assertEqual(out.shape, (256, 256, 3))
        self.assertLess(np.abs(cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA).astype(int) - out).mean(), 3)


def model(name):
    return os.path.exists(os.path.join(GENAI, 'models', name))


class Models(unittest.TestCase):
    @unittest.skipUnless(all(model(f'voice_prior_q{q}.pt') for q in (4, 8, 16)), 'voice prior weights not downloaded')
    def test_voice_prior_is_lossless_and_notices_damage(self):
        import voice_prior
        for nq in (4, 8, 16):
            codes = np.random.default_rng(nq).integers(0, 2048, (nq, 6))
            data = voice_prior.encode(codes)
            self.assertTrue((voice_prior.decode(data, nq, 6) == codes).all())
        with self.assertRaises(ValueError):
            voice_prior.decode(data[:9] + bytes([data[9] ^ 64]) + data[10:], 16, 6)

    @unittest.skipUnless(model('face_tokens_v3.pt'), 'face token weights not downloaded')
    def test_face_tokens(self):
        import face_tokens_v3
        v = face(101)
        data = face_tokens_v3.encode(v, 8)
        got = face_tokens_v3.decode(data)
        self.assertEqual(got.shape, v.shape)
        self.assertLess(np.abs(got[:, :3] - v[:, :3]).max(), .36)
        with self.assertRaises(ValueError):
            face_tokens_v3.decode(data[:-20])

    @unittest.skipUnless(model('face_tokens_v3.pt'), 'face token weights not downloaded')
    def test_face_tokens_ignore_where_the_first_frame_falls_on_the_8_bit_grid(self):
        import face_tokens_v3
        v = face(100)
        moved = v.copy()
        moved[:, 6:] += .45 * codec.STEP[6:]  # the same movement from a slightly different start
        a, b = (face_tokens_v3.decode(face_tokens_v3.encode(x, 8))[:, 6:] for x in (v, moved))
        self.assertLess(np.abs((a - a[0]) - (b - b[0])).max(), .003)


class Extract(unittest.TestCase):
    """The camera's frame rate must not change the clip's length: 15, 25 and 30 frames/s all become 25."""

    @unittest.skipUnless(model('motion_extractor.onnx'), 'LivePortrait models not downloaded')
    def test_resampling(self):
        import cv2
        src = open(os.path.join(GENAI, 'extract.py'), encoding='utf-8').read()
        body = src[src.index('def frames_at'):src.index('# Face box')]
        with tempfile.TemporaryDirectory() as d:
            for fps in (15, 25, 30):
                p = os.path.join(d, f'{fps}.avi')
                w = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*'MJPG'), fps, (64, 64))
                for i in range(2 * fps):
                    w.write(np.full((64, 64, 3), i * 100 // fps, np.uint8))
                w.release()
                for limit, want in ((1e9, 50), (1.0, 25)):
                    ns = {'cv2': cv2, 'FPS': 25, 'seconds': limit}
                    exec(body, ns)
                    got = [int(f.mean()) for f in ns['frames_at'](p)]
                    self.assertEqual(len(got), want, f'{fps} frames/s')
                    self.assertLess(max(abs(g - i * 4) for i, g in enumerate(got)), 9)  # each frame shown at its own time


class Scripts(unittest.TestCase):
    def test_every_script_compiles(self):
        files = [os.path.join(b, f) for top in ('genai', 'kaggle', 'report') for b, ds, fs in os.walk(os.path.join(ROOT, top))
                 if '.venv' not in b and 'runs' not in b.split(os.sep) and 'film2' not in b for f in fs if f.endswith('.py')]
        code = 'import sys,ast\nfor p in sys.argv[1:]: ast.parse(open(p,encoding="utf-8").read(),p)'
        r = subprocess.run([sys.executable, '-c', code] + files, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr[-800:])


if __name__ == '__main__':
    unittest.main()
