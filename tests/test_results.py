# Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
"""The numbers we publish must be the numbers we measured: each table row in the READMEs is checked against results/."""
import json
import os
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def data(name):
    with open(os.path.join(ROOT, 'results', name), encoding='utf-8') as f:
        return json.load(f)


def cells(file, label, columns):
    """The cells after the label in the only table row that starts with it and has this many columns."""
    with open(os.path.join(ROOT, file), encoding='utf-8') as f:
        rows = [[c.replace('**', '').strip() for c in line.strip().strip('|').split('|')] for line in f if line.startswith('|')]
    rows = [r for r in rows if r[0].startswith(label) and len(r) == columns]
    assert len(rows) == 1, f'{len(rows)} rows start with {label!r} in {file}'
    return rows[0][1:]


class PublishedNumbers(unittest.TestCase):
    def test_public_benchmark(self):
        ours = data('public_benchmark/bench_summary_ours.json')['anamnesis_v1']
        other = data('public_benchmark/bench_summary_standard.json')
        lowest = lambda kind: min((v for k, v in other.items() if k.startswith(kind)), key=lambda v: v['kbps'])
        for label, m in (('Anamnesis', ours), ('AV1', lowest('av1')), ('H.265', lowest('h265')), ('H.264', lowest('h264'))):
            want = [f"{m['kbps']:.1f}"] + [f'{m[k]:.3f}' for k in ('lpips', 'dists', 'identity')]
            self.assertEqual(cells('results/README.md', label, 5), want, label)
        av1 = lowest('av1')
        text = ' '.join(cells('README.md', 'Public benchmark', 2) + cells('README.md', 'Where AV1 still wins', 2))
        for n in (f"{ours['kbps']:.1f} kb/s", f"{av1['kbps']:.1f} kb/s", f"{ours['identity']:.2f} vs {av1['identity']:.2f}",
                  f"{ours['dists']:.3f} vs {av1['dists']:.3f}", f"LPIPS {av1['lpips']:.3f} vs our {ours['lpips']:.3f}",
                  f"{av1['psnr']:.0f} vs {ours['psnr']:.1f} dB"):
            self.assertIn(n, text)

    def test_file_versions(self):
        files = data('codec_v2/talking_clip_v1_vs_v2.json')['files']
        for label, name in (('Version 1', 'version_1'), ('Version 2 with the voice prior', 'version_2_voice_prior')):
            m, c = files[name], cells('results/README.md', label, 8)
            self.assertEqual(c, [f"{m['bytes']:,} B", f"{m['kbps']:.2f}", f"{m['lpips']:.3f}", f"{m['dists']:.3f}",
                                 f"{m['identity']:.3f}", f"{m['pose_error_deg_median']:.2f}°", f"{m['expression_correlation']:.3f}"])
        m = files['version_2_voice_prior']
        self.assertIn(f"{m['bytes'] / 1000:.1f} kB", cells('README.md', '41 s talking clip', 2)[0])
        self.assertIn(f"{m['kbps']:.1f} kb/s", cells('README.md', '41 s talking clip', 2)[0])
        # The demo file in the repository is the one these numbers describe (it was signed later, so it is a little larger).
        size = os.path.getsize(os.path.join(ROOT, 'demo', 'anam_file', 'talk.anam'))
        self.assertLessEqual(abs(size - m['bytes']), 200)

    def test_viewers(self):
        d = data('viewer_test/answers.json')
        right = sum(a['outcome'] == 'right' for a in d['blind'])
        text = cells('README.md', 'What viewers said', 2)[0]
        self.assertIn(f"{right} of {len(d['blind'])}", text)
        mos = {k: v['mean'] for k, v in d['summary']['voice_mos'].items()}
        for n in (f"{mos['talk_anam.m4a']} of 5", f"{mos['talk_orig.m4a']} for the original", f"{mos['talk_opus6.m4a']:.1f} for Opus"):
            self.assertIn(n, text)

    def test_events_survive(self):
        clips = data('talking_clip/event_check.json')['clips']
        total = {k: sum(c[k] for c in clips) for k in ('camera_events', 'kept', 'missed', 'invented')}
        self.assertEqual(total['missed'], total['camera_events'] - total['kept'])
        text = cells('README.md', 'Do the events survive?', 2)[0]
        self.assertIn(f"{total['kept']} of {total['camera_events']} kept", text)
        self.assertIn(f"{total['invented']} extra", text)

    def test_ai_judge(self):
        d = data('ai_judge/ai_judge.json')
        text = cells('README.md', 'What an outside AI judge said', 2)[0]
        n = d['chosen_over_av1']['anamnesis_offline']['clearer_photograph']
        share = {k: f"{v['all']['share'] * 100:.0f} %" for k, v in d['same_answer_as_camera'].items()}
        for t in (f"{d['pictures']} pictures of {d['people']}", f"{round(n['share'] * n['answers'])} of {n['answers']}", share['anamnesis_offline'],
                  'AV1 ' + share['av1'], 'twice ' + share['camera_shown_twice']):
            self.assertIn(t, text)

    def test_lighter_face_stays_unused(self):
        r = data('training/live_face_light.json')
        self.assertEqual((r['new_0_bytes']['lpips'], r['first_stage']['lpips']), (0.1033, 0.0932))

    def test_gpu_hours(self):
        g = data('training/gpu_hours.json')
        self.assertAlmostEqual(sum(s['session_hours'] * s['gpus'] for s in g['sessions']), g['gpu_hours_total'], places=1)

    def test_speed(self):
        fps = data('compute/gpu_kaggle_t4.json')['pytorch_fp16_fps_one_t4']
        with open(os.path.join(ROOT, 'README.md'), encoding='utf-8') as f:
            self.assertIn(f'{fps} frames/s on a T4', f.read())


if __name__ == '__main__':
    unittest.main()
