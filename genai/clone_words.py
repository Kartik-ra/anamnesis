# Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
"""Words-only rung with the speaker's own voice (zero-shot voice cloning).

The receiver has the transcript with word times (WORD), and once per call a short **voice sample**: 8 s of the
speaker's Mimi voice tokens (16 codebooks, 2.2 kB, sent once like the key photo). It decodes the sample with Mimi,
then Chatterbox (Resemble AI, MIT, 0.5B) speaks every phrase in that voice. Each phrase is placed at the time it was
said and gently time-fitted (0.8x-1.3x) to the slot the word times give, so captions, events and the face that Ditto
makes from this speech stay on the original timeline.

Safeguards (a voice clone can be misused, so these are not optional):
  1. Consent: it runs only if <run>/clone/CONSENT.txt exists, written by the speaker, for that clip only.
  2. Offline: the network is switched off for the model (HF_HUB_OFFLINE); the sample, the model and the output
     stay on this machine. Nothing is uploaded, and no cloud voice service is used.
  3. Watermark: Chatterbox marks everything it makes with an inaudible Perth watermark. The output is checked with
     the detector and is not written at all unless the mark is found.
  4. Same speaker only: the sample must be the clip's own voice (cut from its VOIC tokens), never another recording.

usage (TTS venv, .venv-tts): python clone_words.py <run> <voice_sample.wav> <out.wav>
"""
import os

os.environ['HF_HUB_OFFLINE'] = '1'  # never touch the network: model from the local cache, nothing sent anywhere
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
import sys
import time

import librosa
import numpy as np
import soundfile as sf
import torch

import anam
from tts_words import sentences

SR = 24000


def fit(x, sr, slot, said):
    """Trim silence, then stretch so the phrase fits its slot; never by more than 0.8x-1.3x (pitch is kept)."""
    x, _ = librosa.effects.trim(x, top_db=35)
    L = len(x) / sr
    rate = 1.0
    if L > slot:
        rate = min(1.3, L / slot)
    elif L < 0.8 * said:
        rate = max(0.8, L / said)
    if abs(rate - 1) > 0.02:
        x = librosa.effects.time_stretch(x, rate=rate)
    return x.astype(np.float32), rate


def main():
    run, sample, out = sys.argv[1:4]
    consent = os.path.join(run, 'clone', 'CONSENT.txt')
    if not os.path.exists(consent):
        sys.exit(f'refused: no {consent}. The speaker must agree, for this clip, before their voice is cloned.')
    if os.path.abspath(os.path.dirname(sample)) != os.path.abspath(os.path.join(run, 'clone')):
        sys.exit('refused: the voice sample must be this clip\'s own sample, in <run>/clone/')
    from chatterbox.tts import ChatterboxTTS
    torch.manual_seed(0)
    a = anam.read(os.path.join(run, 'clip.anam'))
    m = a['META']
    dur = m['frames'] / m['fps']
    words = a['WORD']['words']
    phrases = sentences(words)
    t = time.time()
    tts = ChatterboxTTS.from_pretrained(device='cpu')
    tts.prepare_conditionals(sample, exaggeration=0.5)  # the speaker, from the one-time voice sample
    print(f'model ready in {time.time() - t:.0f} s')
    track = np.zeros(int(dur * SR) + SR, np.float32)
    free, t_gen, spoken = 0, 0.0, 0.0
    for k, (t0, text) in enumerate(phrases):
        said_end = max(w['t1'] for w in words if t0 <= w['t0']
                       and (k + 1 == len(phrases) or w['t0'] < phrases[k + 1][0]))
        nxt = phrases[k + 1][0] if k + 1 < len(phrases) else dur
        t = time.time()
        with torch.no_grad():
            x = tts.generate(text, cfg_weight=0.5, temperature=0.7)[0].cpu().numpy()
        t_gen += time.time() - t
        x, rate = fit(x, tts.sr, slot=max(0.5, nxt - t0 - 0.05), said=said_end - t0)
        if tts.sr != SR:
            x = librosa.resample(x, orig_sr=tts.sr, target_sr=SR)
        i = max(int(t0 * SR), free)
        if i >= len(track):
            break
        L = min(len(x), len(track) - i)
        track[i:i + L] += x[:L]
        free = i + len(x)
        spoken += len(x) / SR
        print(f'{t0:5.1f} s  x{rate:.2f}  {text}', flush=True)
    track = track[: int(dur * SR)]
    import perth
    mark = perth.PerthImplicitWatermarker().get_watermark(track, sample_rate=SR)
    if mark < 0.5:
        sys.exit(f'refused: watermark not detected in the output ({mark:.2f}); nothing written')
    print(f'watermark detected: {mark:.2f}')
    sf.write(out, track / max(1e-6, np.abs(track).max()) * 0.9, SR)
    print(f'wrote {out}: {spoken:.1f} s of speech generated in {t_gen:.0f} s ({t_gen / spoken:.1f} s per second, CPU)')


if __name__ == '__main__':
    main()
