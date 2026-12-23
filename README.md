# Anamnesis: send the story, not the pixels

A semantic codec for talking-person video. The sender describes the person (one key photo, 69 motion numbers per
frame, voice tokens, the words and events such as "smiles"), and a generative decoder rebuilds the face, the
expressions and the voice from that description alone.

Samsung Innovation Campus Hackathon 2026 · AI/GenAI track · Problem Statement 3, *Semantic Media Codec* · Round 2,
Design & Prototype

**Team Sacred_coders:** Khushi (1DS23EI028) · Inchara Swamy (1DS23EI022) · Kartik Mishra (1DS24EI026)

| | |
|---|---|
| **Demo video** (2 min 10 s) | [demo/demo_video.mp4](demo/demo_video.mp4) · every demo in [demo/](demo/README.md) |
| **Report** (26 pages) | [report/REPORT.pdf](report/REPORT.pdf) · [Markdown version](report/REPORT.md) |
| **Slides** (12 slides) | [presentation/Anamnesis_Sacred_coders.pptx](presentation/Anamnesis_Sacred_coders.pptx) |
| **Results** (all measured numbers) | [results/](results/README.md) |
| **Live prototype** (runs in a browser) | [live/](live/README.md) |
| **GenAI pipeline** (encoder, `.anam` file, decoder) | [genai/](genai/README.md) |
| **Training notebooks** (Kaggle) | [kaggle/](kaggle/) · [colab/](colab/) |

## Watch it work

[![Anamnesis: send the story, not the pixels](demo/screens/demo_video_poster.jpg)](demo/demo_video.mp4)

[demo/demo_video.mp4](demo/demo_video.mp4): one valley, one weak tower, and a call that will not go through. The valley, the
falling pixel blocks and the logo are 3D, simulated and rendered from our own Python code in Blender; the music and effects are
synthesised in Python. The faces on the screens, the moving face points, the caller's rebuilt voice and every number are the
project's real outputs. How it was made: [demo/film3d/](demo/film3d/README.md). The [demo folder](demo/README.md) also has the
full side-by-side decode, the three ladder rungs, the voice comparison and the real 24 kB `.anam` file.

## What it looks like

**The same moment, three ways.** At 4.7 kb/s with the voice included, Anamnesis keeps the face. AV1 was asked for
5.8 kb/s, could not go that low, used 21.4 kb/s for the picture alone, and still breaks into blocks.

[![The camera, Anamnesis at 4.7 kb/s, AV1 at 21.4 kb/s](demo/screens/compare_camera_anamnesis_av1.jpg)](demo/genai_decoder/talking_with_voice.mp4)

**The same motion numbers can drive a cartoon.** The film-style cartoon is repainted from the key photo by a 4.4 M-parameter
network we distilled from SD-Turbo. It follows the speaker's mouth, eyes and brows, and the real face never leaves the sender.

![Camera frames beside the film-style cartoon](presentation/assets/toon_pairs.jpg)
![The cartoon's expressions](presentation/assets/toon_expressions.jpg)

**Or a 3D character, from 14 bytes.** The receiver picks one of our painted characters, recolours it to the caller's hair, skin
and clothes, and moves it with the received expressions. No picture of the caller is sent.

![Film-style characters for the live avatar](presentation/assets/avatars_film.jpg)

**The live call in a browser, squeezed to 4 kb/s.** Our own prototype, no GPU and no server: the sender, the Anamnesis
receiver and an ordinary VP8 call over the same link. Anamnesis keeps moving at 3.4 kb/s; the ordinary call freezes.

![The live call on a 4 kb/s link](demo/screens/2_link_4kbps.jpg)

**Four ways to use it.** On a faster link the real face spends the spare bits on detail (21–29 kb/s here); the cartoon modes
need 2–3 kb/s.

![Live call modes: 40 % packet loss, background blur, film-style cartoon, 3D character](demo/screens/live_modes.jpg)

## Results at a glance

| | Result |
|---|---|
| 41 s talking clip, voice included | 92.9 MB camera file → **23.9 kB** `.anam` file (**4.7 kb/s**). Our first version needed 40.9 kB (8.0 kb/s) for the same measured picture quality ([report, section 11.6](report/REPORT.md)) |
| Public benchmark, 4 unseen speakers | **3.8 kb/s**, against 17.2 kb/s, the lowest AV1 could reach; identity 0.93 vs 0.91; DISTS 0.061 vs 0.103 |
| Where AV1 still wins | LPIPS 0.115 vs our 0.149; PSNR 32 vs 17.6 dB (a generator redraws, it does not copy pixels) |
| Lowest rung of the same file | the words alone, **0.18 kb/s** once a key photo and an 8 s voice sample have arrived (2.47 kb/s over the 41 s clip with them), spoken in the speaker's own voice (consent, offline, watermarked) |
| What viewers said | voice rated 3.75 of 5, against 4.25 for the original and 2.0 for Opus at 6 kb/s; the picture is still told apart side by side (14 of 15). A small test: 4 voice ratings, 15 picture answers |
| Live browser call | about 4 kb/s for the real face, 1–4 kb/s for the cartoon modes, no GPU, no server |

![Rate against quality on the public benchmark](results/public_benchmark/bench_public.png)

## How it works

```
SENDER (Mneme)                                     sent in the .anam file
camera ─► face crop ─► LivePortrait motion ──────► 69 numbers per frame    MOTN
       ├─► Aletheia (runs the decoder) ──────────► 1–3 key photos          PHOT
       ├─► Mimi speech codec ────────────────────► voice tokens            VOIC
       ├─► Whisper + voice detector ─────────────► words with times        WORD
       ├─► pose + expressions + words ───────────► events                  EVNT
       └─► MediaPipe hands ──────────────────────► hand patches, if any    PTCH

RECEIVER (Eikon)
LivePortrait generator (photo + motion) ─► frames ─┐
Mimi decoder (voice tokens) ─────────────► voice ──┼─► video with captions
words ───────────────────────────────────► text ───┘
```

One file plays at three levels (the semantic ladder): everything at 4.7 kb/s; voice only at 3.6 kb/s, with the face
animated from the voice; words only at 0.18 kb/s after a one-time photo and voice sample. Aletheia borrows analysis by synthesis from speech coding: the
encoder runs the decoder and sends a new key photo only when the viewer would see drift (12 key photos → 3 on our
hardest clip).

## Three things pixels cannot do

- **A video message inside one QR code.** Face, mood and words fit in one printed square (under 150 bytes for the default
  message). A phone opens it and the character speaks.
- **Search and proof.** Find a word or a smile in the file without decoding a frame. Every file can be signed; flip one bit and it is rejected.
- **Break the network.** One button drags the live link down to about 5 kb/s with a third of the packets lost, next to an ordinary call.

## What we trained

17 training runs in all; five models earned a place. All on free Kaggle T4 GPUs, with public data only (RAVDESS, HDTF, CelebV-HQ, LibriSpeech, LibriTTS, FFHQ; several allow research use only). No recording of the team was uploaded.

| Model | Result | Used? |
|---|---|---|
| **Motion entropy model**: adaptive arithmetic coder with tables trained on public faces | face motion 2.5–3.3 → 0.9–1.2 kb/s on unseen people, same dead band | **yes, in every file** |
| Face tokens v1: motion tokenizer (residual vector quantiser) + transformer prior | motion 0.12–0.5 kb/s instead of 2.09; works on unseen people; expressions less accurate | replaced by v3 (still the one in the public benchmark) |
| Face tokens v2: pose kept in the classic codec, bigger model | head angle fixed; expressions got worse | no; a loader bug left it only a handful of clips, replaced by v3 |
| Face tokens v3: finite scalar quantiser, 4.9 h of public video | the design scores expression correlation 0.87 on 49 unseen people or videos when trained again without them; the weights in use reach 0.94 re-read from the painted face on our own clip | optional, for very thin links |
| Voice-token prior: two small transformers (LibriSpeech, LibriTTS) | voice layer 28 % smaller on our clip, 17 % with the newer model alone on 1,000 public clips of unseen speakers; decoded voice bit-for-bit the same | optional |
| Dropped or research only: priors for FocalCodec (3 runs), a voice-decoder tuning (2), picture refiners (2), a bigger face-token model | FocalCodec with our prior is level with P2PSynCodec at 42 % less data; the other three gave no gain | no, reported in [results/](results/README.md) |
| Cartoon network: 4.4 M U-Net distilled from SD-Turbo | film-style cartoon in 2.6 s in the browser instead of 9 s plus a helper | yes, live app |

The open models we build on: LivePortrait, Mimi, Whisper, Ditto, Chatterbox, SD-Turbo (teacher only), MediaPipe.

## Try it

Live call (Node.js 18+, Chrome or Edge):

```powershell
cd live
npm install
npm run dev
```

Then open http://localhost:5173 and press **Start call**. Details in [live/README.md](live/README.md).

The offline GenAI pipeline (Python 3.12, about 3 GB of models downloaded on first run) is described in
[genai/README.md](genai/README.md).

## Repository map

| Folder | What is in it |
|---|---|
| `demo/` | demo videos, the live-call walkthrough, ladder rungs, voice samples, the `.anam` file |
| `report/` | technical report (Markdown and PDF), `make_pdf.py` to rebuild the PDF |
| `presentation/` | the slides and `build.js` that generates them (`npm install`, `node build.js`) |
| `results/` | measured numbers: public benchmark, trained models, talking clip, hard clips, compute |
| `live/` | Anamnesis Live, the real-time browser prototype |
| `genai/` | the GenAI codec: `encode.py`, `anam.py` (file format), `aletheia.py`, `decode.py`, `ladder.py`, `metrics.py`, benchmarks |
| `tests/` | tests of the file format and coders |
| `kaggle/`, `colab/` | GPU notebooks: face tokens v1 to v3, voice prior, cartoon network, public benchmark |

## Privacy and limits

- The voice clone runs only on the sender's own machine, needs a consent file, uses only the clip's own voice sample
  and refuses to write audio unless its watermark is detected.
- The demo videos show a team member, with consent. Raw camera recordings and voice-clone material stay on the
  laptop.
- The photoreal decoder is not real time on our laptop (2.7 s per frame; 7.9 frames/s on a T4). Large head turns
  smear, hands are softer than the face, and side by side viewers still tell the picture from the camera (14 of 15 answers).
  The report's section 13 lists every known failure.
