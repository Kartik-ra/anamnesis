# Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
"""Speech track of the semantic representation.

Two layers, both stored in the .anam file:
  1. words   - the transcript with a start/end time per word (Whisper).  ~0.05 kb/s.
               Used for captions, search, and to check that the meaning survived.
  2. voice   - Mimi neural speech codec tokens (Kyutai, CC-BY-4.0), 12.5 frames/s.
               Its first codebook is distilled from a speech-understanding model (WavLM),
               so it carries *what is said*; the next codebooks add *who says it and how*.
               16 codebooks x 11 bits x 12.5/s = 2.2 kb/s (chosen by voice_sweep.py). The decoder regenerates a
               human voice from these tokens with the original timing, so lips stay in sync.

usage (runs in the audio venv):
  .venv-audio/Scripts/python audio.py <video> <run_dir> [n_codebooks=16] [--keep-words] [--no-score]
  .venv-audio/Scripts/python audio.py <run_dir> --words-only      (re-transcribe; voice tokens untouched)
  --no-score skips transcribing the decoded voice again, which is only needed to measure word error (half the time)
  ANAM_WHISPER=openai/whisper-small picks a faster Whisper model (default whisper-large-v3-turbo, 5.0% vs 7.9% WER on the talk clip)
writes run_dir/audio_orig.wav, speech.bin, words.json, audio_decoded.wav, audio_info.json
If run_dir/reference.txt (what was really said, typed by a person) exists, word errors are also scored against it."""
import json
import os
import subprocess
import sys
import time

import imageio_ffmpeg
import numpy as np
import soundfile as sf
import torch

FF = imageio_ffmpeg.get_ffmpeg_exe()
SR = 24000
torch.set_num_threads(os.cpu_count())


def load_wav(video, seconds):
    p = subprocess.run([FF, '-hide_banner', '-loglevel', 'error', '-i', video, '-t', f'{seconds:.3f}',
                        '-vn', '-af', 'aresample=async=1:first_pts=0',  # pad if the sound starts after the picture
                        '-ac', '1', '-ar', str(SR), '-f', 'f32le', '-'], capture_output=True, check=True)
    return np.frombuffer(p.stdout, np.float32).copy()


def pack(codes):
    """codes: (nq, T) ints < 2048 -> bytes, 11 bits each."""
    bits = np.unpackbits(codes.astype('>u2').view(np.uint8).reshape(-1, 2), axis=1)[:, 5:]
    return np.packbits(bits.reshape(-1)).tobytes()


def unpack(data, nq, T):
    bits = np.unpackbits(np.frombuffer(data, np.uint8))[: nq * T * 11].reshape(-1, 11)
    bits = np.concatenate([np.zeros((len(bits), 5), np.uint8), bits], 1)
    return np.packbits(bits, axis=1).view('>u2').astype(np.int64).reshape(nq, T)


class Voice:
    def __init__(self):
        from transformers import MimiModel
        self.model = MimiModel.from_pretrained('kyutai/mimi').eval()

    @torch.no_grad()
    def encode(self, wav, nq):
        x = torch.from_numpy(wav)[None, None]
        return self.model.encode(x, num_quantizers=nq).audio_codes[0].numpy()

    @torch.no_grad()
    def decode(self, codes):
        return self.model.decode(torch.from_numpy(codes)[None]).audio_values[0, 0].numpy()


def speech_spans(wav, sr=SR, floor_db=-42, hang=0.4, min_len=0.3):
    """Voice activity: spans louder than floor_db, merged across short gaps. Whisper invents
    sentences in silence, so it only ever hears these spans."""
    hop = sr // 50
    rms = np.sqrt(np.convolve(wav ** 2, np.ones(hop) / hop, 'same')[::hop])
    on = 20 * np.log10(rms + 1e-9) > floor_db
    spans, i = [], 0
    while i < len(on):
        if on[i]:
            j = i
            while j < len(on) and (on[j] or on[j:j + int(hang * 50)].any()):
                j += 1
            if (j - i) / 50 >= min_len:
                spans.append((max(0, i / 50 - 0.15), min(len(wav) / sr, j / 50 + 0.15)))
            i = j
        else:
            i += 1
    return spans


def windows(spans, max_len=28.0, max_gap=2.0):
    """Group speech spans into windows that fit Whisper's 30 s input. Each call pads its input to 30 s, so
    transcribing 12 short spans one by one costs 12 full windows; grouping them costs 2. Gaps longer than
    max_gap start a new window, so long silences are still never heard."""
    out = []
    for a, b in spans:
        if out and b - out[-1][0] <= max_len and a - out[-1][1] <= max_gap:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


_asr = None


def transcribe(wav, model=None):
    global _asr
    model = model or os.environ.get('ANAM_WHISPER', 'openai/whisper-large-v3-turbo')
    from transformers import pipeline
    from scipy.signal import resample_poly
    if _asr is None:
        _asr = pipeline('automatic-speech-recognition', model=model, device='cpu')
    text, words = [], []
    for t0, t1 in windows(speech_spans(wav)):
        seg = resample_poly(wav[int(t0 * SR):int(t1 * SR)], 2, 3).astype(np.float32)  # Whisper listens at 16 kHz
        long = {'chunk_length_s': 30} if len(seg) > 30 * 16000 else {}  # chunking only when Whisper's 30 s window is too short
        out = _asr({'raw': seg, 'sampling_rate': 16000}, return_timestamps='word',
                   generate_kwargs={'task': 'transcribe', 'language': 'en'}, **long)
        text.append(out['text'].strip())
        for c in out['chunks']:
            a, b = c['timestamp']
            a = a or 0
            words.append({'w': c['text'].strip(), 't0': round(t0 + a, 2), 't1': round(t0 + (b if b is not None else a), 2)})
    return ' '.join(text).strip(), words


def wer(ref, hyp):
    import re
    r = re.findall(r"[\w']+", ref.lower())
    h = re.findall(r"[\w']+", hyp.lower())
    d = np.arange(len(h) + 1)
    for i in range(1, len(r) + 1):
        prev, d[0] = d.copy(), i
        for j in range(1, len(h) + 1):
            d[j] = min(prev[j] + 1, d[j - 1] + 1, prev[j - 1] + (r[i - 1] != h[j - 1]))
    return d[-1] / max(1, len(r))


if __name__ == '__main__':
    keep = '--keep-words' in sys.argv  # reuse words.json (e.g. when only the voice rate changes)
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    if '--words-only' in sys.argv:  # re-transcribe audio_orig.wav only; voice tokens untouched (Mimi's encoder is not bit-exact)
        run = args[0]
        wav, _ = sf.read(os.path.join(run, 'audio_orig.wav'), dtype='float32')
        t = time.time()
        text, words = transcribe(wav)
        t_asr = time.time() - t
        json.dump({'text': text, 'words': words}, open(os.path.join(run, 'words.json'), 'w', encoding='utf-8'),
                  ensure_ascii=False, indent=1)
        info = json.load(open(os.path.join(run, 'audio_info.json')))
        info.update(asr_s=t_asr, asr_model=os.environ.get('ANAM_WHISPER', 'openai/whisper-large-v3-turbo'),
                    words_bytes=len(json.dumps(words, ensure_ascii=False).encode()))
        ref = os.path.join(run, 'reference.txt')
        if os.path.exists(ref):
            info['wer_transcript_vs_reference'] = wer(open(ref, encoding='utf-8').read(), text)
        if info.get('text_decoded') is not None:
            info['wer_decoded'] = wer(text, info['text_decoded'])
        json.dump(info, open(os.path.join(run, 'audio_info.json'), 'w'), indent=1)
        print('transcript:', text)
        print(f"ASR {t_asr:.1f} s; vs reference {info.get('wer_transcript_vs_reference', float('nan')):.1%}")
        sys.exit(0)
    video, run = args[0], args[1]
    nq = int(args[2]) if len(args) > 2 else 16
    frames = len(os.listdir(os.path.join(run, 'orig')))
    dur = frames / 25
    wav = load_wav(video, dur)
    wav = np.pad(wav, (0, max(0, int(dur * SR) - len(wav))))
    sf.write(os.path.join(run, 'audio_orig.wav'), wav, SR)

    v = Voice()
    t = time.time()
    codes = v.encode(wav, nq)
    t_enc = time.time() - t
    data = pack(codes)
    assert (unpack(data, *codes.shape) == codes).all()
    open(os.path.join(run, 'speech.bin'), 'wb').write(data)
    t = time.time()
    dec = v.decode(codes)[: len(wav)]
    t_dec = time.time() - t
    sf.write(os.path.join(run, 'audio_decoded.wav'), dec, SR)
    print(f'voice: {codes.shape} -> {len(data)} B = {len(data) * 8 / dur / 1000:.2f} kb/s; '
          f'encode {t_enc:.1f} s, decode {t_dec:.1f} s for {dur:.1f} s of audio')

    wpath = os.path.join(run, 'words.json')
    t = time.time()
    if keep and os.path.exists(wpath):
        d = json.load(open(wpath, encoding='utf-8'))
        text, words = d['text'], d['words']
    else:
        text, words = transcribe(wav)
        json.dump({'text': text, 'words': words}, open(wpath, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    t_asr = time.time() - t
    score = '--no-score' not in sys.argv
    print('transcript:', text)
    text_dec, e = None, None
    if score:
        text_dec, _ = transcribe(dec)
        e = wer(text, text_dec)
        print('heard from decoded voice:', text_dec)
        print(f'word error (decoded vs original transcript): {e:.1%}; ASR {t_asr:.1f} s')
    info = {'codebooks': nq, 'frames': int(codes.shape[1]), 'bytes': len(data), 'bps': len(data) * 8 / dur,
            'encode_s': t_enc, 'decode_s': t_dec, 'asr_s': t_asr, 'asr_model': os.environ.get('ANAM_WHISPER', 'openai/whisper-large-v3-turbo'),
            'wer_decoded': e, 'text_decoded': text_dec,
            'words_bytes': len(json.dumps(words, ensure_ascii=False).encode())}
    ref = os.path.join(run, 'reference.txt')  # what was really said, typed by a person
    if os.path.exists(ref):
        r = open(ref, encoding='utf-8').read()
        info['wer_transcript_vs_reference'] = wer(r, text)
        print(f"vs reference: transcript {info['wer_transcript_vs_reference']:.1%}")
        if score:
            info['wer_decoded_vs_reference'] = wer(r, text_dec)
            print(f"vs reference: decoded voice {info['wer_decoded_vs_reference']:.1%}")
    json.dump(info, open(os.path.join(run, 'audio_info.json'), 'w'), indent=1)
