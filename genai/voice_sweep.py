# Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
"""How many Mimi codebooks does a voice need to sound like the same human? (size vs quality for the voice layer)

For each number of codebooks the original voice is coded, decoded, and measured:
  kbps          bitstream size (11 bits per token, 12.5 token frames per second)
  wer           word error of Whisper on the decoded voice vs Whisper on the original (intelligibility)
  speaker_sim   cosine similarity of WavLM speaker embeddings, decoded vs original (does it sound like you?)
                (microsoft/wavlm-base-plus-sv; 0.86 is that model's same-speaker threshold)
  lsd_db        log-spectral distance in speech frames, lower is closer to the original timbre
usage (audio venv): python voice_sweep.py runs/<name> [nq ...]  -> runs/<name>/voice_sweep.json + voice_<nq>.wav"""
import json
import os
import sys
import time

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

import audio


def lsd(a, b, sr=audio.SR):
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    win, hop = 1024, 256
    w = np.hanning(win)
    fr = [(a[i:i + win] * w, b[i:i + win] * w) for i in range(0, n - win, hop)]
    out = []
    for x, y in fr:
        if np.sqrt((x ** 2).mean()) < 10 ** (-42 / 20):  # skip silence
            continue
        px, py = np.abs(np.fft.rfft(x)) ** 2 + 1e-10, np.abs(np.fft.rfft(y)) ** 2 + 1e-10
        out.append(np.sqrt(np.mean((10 * np.log10(px / py)) ** 2)))
    return float(np.mean(out))


class Speaker:
    def __init__(self):
        from transformers import AutoFeatureExtractor, WavLMForXVector
        self.fe = AutoFeatureExtractor.from_pretrained('microsoft/wavlm-base-plus-sv')
        self.m = WavLMForXVector.from_pretrained('microsoft/wavlm-base-plus-sv').eval()

    @torch.no_grad()
    def emb(self, wav):
        x = resample_poly(wav, 2, 3).astype(np.float32)  # 24 kHz -> 16 kHz
        e = self.m(**self.fe(x, sampling_rate=16000, return_tensors='pt')).embeddings[0]
        return torch.nn.functional.normalize(e, dim=-1)


def main():
    run = sys.argv[1]
    nqs = [int(x) for x in sys.argv[2:]] or [4, 8, 12, 16, 24, 32]
    wav, sr = sf.read(os.path.join(run, 'audio_orig.wav'), dtype='float32')
    dur = len(wav) / sr
    ref_text = json.load(open(os.path.join(run, 'words.json'), encoding='utf-8'))['text']
    v, spk = audio.Voice(), Speaker()
    e_orig = spk.emb(wav)
    rows = []
    for nq in nqs:
        t = time.time()
        codes = v.encode(wav, nq)
        t_enc = time.time() - t
        t = time.time()
        dec = v.decode(codes)[: len(wav)]
        t_dec = time.time() - t
        sf.write(os.path.join(run, f'voice_{nq}.wav'), dec, sr)
        text, _ = audio.transcribe(dec, 'openai/whisper-small')  # the sweep's numbers are Whisper-small's
        row = {'codebooks': nq, 'kbps': len(audio.pack(codes)) * 8 / dur / 1000, 'wer': audio.wer(ref_text, text),
               'speaker_sim': float((spk.emb(dec) * e_orig).sum()), 'lsd_db': lsd(wav, dec),
               'encode_s': t_enc, 'decode_s': t_dec, 'heard': text}
        rows.append(row)
        print(f"{nq:2d} codebooks {row['kbps']:.2f} kb/s  WER {row['wer']:.1%}  speaker {row['speaker_sim']:.3f}  "
              f"LSD {row['lsd_db']:.1f} dB", flush=True)
    json.dump(rows, open(os.path.join(run, 'voice_sweep.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)


if __name__ == '__main__':
    main()
