# Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
"""Words-only rung: the receiver has the transcript (WORD layer, ~0.3 kb/s) but no voice tokens.
It speaks each sentence with an offline text-to-speech voice and places it at the time the sentence was said,
so captions, events and the face (Ditto, from this speech) stay on the original timeline.

The TTS here is the speech engine built into Windows (no download, no network). The voice (low or high) follows
the speaker's measured pitch, which the encoder can send as one number. A cloned voice would replace this step.

usage (audio venv): python tts_words.py <run> <out.wav>
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

import anam

SR = 24000


def sentences(words, gap=0.7, long_s=6.0, short_gap=0.15):
    """Phrases to speak: split at sentence ends and pauses; a phrase longer than long_s also splits at short pauses,
    so text without punctuation (Whisper sometimes drops it) still stays on the original timeline."""
    out, cur = [], []
    for w in words:
        pause = w['t0'] - cur[-1]['t1'] if cur else 0
        age = w['t0'] - cur[0]['t0'] if cur else 0
        too_long = cur and ((age > long_s and pause > short_gap) or age > long_s + 2)  # re-anchor at least every 8 s
        if cur and (pause > gap or too_long or cur[-1]['w'].rstrip().endswith(('.', '?', '!', ','))):
            out.append(cur)
            cur = []
        cur.append(w)
    if cur:
        out.append(cur)
    return [(s[0]['t0'], ' '.join(w['w'] for w in s)) for s in out]


def median_pitch(wav, sr):
    import librosa
    f0, voiced, _ = librosa.pyin(wav, fmin=60, fmax=400, sr=sr, frame_length=2048)
    f0 = f0[voiced & np.isfinite(f0)]
    return float(np.median(f0)) if len(f0) else 150.0


def speak(text, voice, path):
    ps = ("Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
          f"$s.SelectVoice('{voice}'); $s.Rate = 0; $s.SetOutputToWaveFile('{path}'); "
          "$s.Speak([Console]::In.ReadToEnd()); $s.Dispose()")
    subprocess.run(['powershell', '-NoProfile', '-Command', ps], input=text, text=True, check=True)
    x, sr = sf.read(path, dtype='float32')
    x = x.mean(1) if x.ndim > 1 else x
    from math import gcd
    g = gcd(SR, sr)
    return resample_poly(x, SR // g, sr // g).astype(np.float32)


def main():
    run, out = sys.argv[1], sys.argv[2]
    a = anam.read(os.path.join(run, 'clip.anam'))
    m = a['META']
    dur = m['frames'] / m['fps']
    words = a['WORD']['words']
    orig = os.path.join(run, 'audio_orig.wav')  # sender side: measure the pitch once
    f0 = median_pitch(*sf.read(orig, dtype='float32')) if os.path.exists(orig) else 150.0
    voice = 'Microsoft David Desktop' if f0 < 165 else 'Microsoft Zira Desktop'
    print(f'speaker pitch {f0:.0f} Hz -> {voice}')
    track = np.zeros(int(dur * SR) + SR, np.float32)
    free = 0
    with tempfile.TemporaryDirectory() as d:
        for k, (t0, text) in enumerate(sentences(words)):
            x = speak(text, voice, os.path.join(d, f'{k}.wav'))
            i = max(int(t0 * SR), free)  # never overlap the previous sentence
            if i >= len(track):
                print(f'{t0:5.1f} s  (no room left) {text}')
                break
            L = min(len(x), len(track) - i)
            track[i:i + L] += x[:L]
            free = i + len(x)
            print(f'{t0:5.1f} s  {text}')
    track = track[: int(dur * SR)]
    sf.write(out, track / max(1e-6, np.abs(track).max()) * 0.9, SR)
    print('wrote', out, f'({dur:.1f} s); words layer = {len(json.dumps(words).encode()) * 8 / dur:.0f} b/s before compression')


if __name__ == '__main__':
    main()
