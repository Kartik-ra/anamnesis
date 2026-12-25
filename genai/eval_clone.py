# Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
"""Test the words-only voices against the original microphone.

  speaker_sim  WavLM speaker-embedding cosine vs the original (0.86 = that model's same-speaker threshold).
               Scored only after the 8 s voice sample (10.4 s onward), so the clone is never judged on audio it saw.
  wer          word error vs the hand-typed reference (Whisper-small hears each track).
  timing       share of 100 ms steps where speech / silence agrees with the original (1 = same rhythm).

usage (audio venv): python eval_clone.py <run> name=file.wav ...
"""
import json
import os
import sys

import numpy as np
import soundfile as sf

import audio
from voice_sweep import Speaker

SR = 24000
FROM = 10.4


def active(w, step=0.1):
    n = int(len(w) / SR / step)
    e = np.array([np.sqrt((w[int(i * step * SR):int((i + 1) * step * SR)] ** 2).mean()) for i in range(n)])
    return e > max(1e-4, np.percentile(e, 95) * 10 ** (-30 / 20))


def main():
    run = sys.argv[1]
    orig, _ = sf.read(os.path.join(run, 'audio_orig.wav'), dtype='float32')
    ref = open(os.path.join(run, 'reference.txt'), encoding='utf-8').read()
    spk = Speaker()
    e0 = spk.emb(orig[int(FROM * SR):])
    a0 = active(orig)
    rows = {}
    for arg in sys.argv[2:]:
        name, path = arg.split('=', 1)
        w, sr = sf.read(path, dtype='float32')
        assert sr == SR, path
        w = w[: len(orig)]
        text, _ = audio.transcribe(w, 'openai/whisper-small')
        a = active(w)
        n = min(len(a), len(a0))
        rows[name] = {'speaker_sim': round(float((spk.emb(w[int(FROM * SR):]) * e0).sum()), 3),
                      'wer': round(audio.wer(ref, text), 3), 'timing': round(float((a[:n] == a0[:n]).mean()), 3),
                      'heard': text}
        print(name, {k: v for k, v in rows[name].items() if k != 'heard'}, flush=True)
    json.dump(rows, open(os.path.join(run, 'clone', 'eval.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
