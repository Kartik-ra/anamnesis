# Anamnesis: send the story, not the pixels

A semantic codec for talking-person video. The sender describes the person (one key photo, 69 motion numbers per
frame, voice tokens, the words and events such as "smiles"), and a generative decoder rebuilds the face, the
expressions and the voice from that description alone.

Samsung Innovation Campus Hackathon 2026 · AI/GenAI track · Problem Statement 3, *Semantic Media Codec* · Round 2,
Design & Prototype

**Team Sacred_coders:** Khushi (1DS23EI028) · Inchara Swamy (1DS23EI022) · Kartik Mishra (1DS24EI026)

| | |
|---|---|
| **Cinematic film** (1 min 54 s) | [demo/anamnesis_cinematic_film.mp4](demo/anamnesis_cinematic_film.mp4) · how it was made: [demo/film2/](demo/film2/PRODUCTION_REPORT.md) |
| **Demo film** (2 min 41 s, narrated walkthrough) | [demo/anamnesis_film.mp4](demo/anamnesis_film.mp4) · every demo in [demo/](demo/README.md) |
| **Report** (22 pages) | [report/REPORT.pdf](report/REPORT.pdf) · [Markdown version](report/REPORT.md) |
| **Slides** (16 slides) | [presentation/Anamnesis_Sacred_coders.pptx](presentation/Anamnesis_Sacred_coders.pptx) |
| **Results** (all measured numbers) | [results/](results/README.md) |
| **Live prototype** (runs in a browser) | [live/](live/README.md) |
| **GenAI pipeline** (encoder, `.anam` file, decoder) | [genai/](genai/README.md) |
| **Training notebooks** (Kaggle) | [kaggle/](kaggle/) · [colab/](colab/) |

## Watch it work

[![Anamnesis: when connection is everything](demo/film2/assets/poster.png)](demo/anamnesis_cinematic_film.mp4)

[demo/anamnesis_cinematic_film.mp4](demo/anamnesis_cinematic_film.mp4) (1 min 54 s, Hindi dialogue with English
subtitles, English narration): during a monsoon, a health worker in a remote village calls a district doctor and the
ordinary call collapses. The village, clinic and hospital are dramatised, AI-generated scenes, letterboxed and labelled on
screen; every frame of the codec working is a real recording, and every number comes from `results/`, including the one
AV1 wins. Screenplay, models, hardware and upscaling: [demo/film2/](demo/film2/PRODUCTION_REPORT.md).

[demo/anamnesis_film.mp4](demo/anamnesis_film.mp4) opens on a field engineer at a remote wind farm (dramatised, AI-generated
scenes, labelled on screen), then shows the real thing: what the `.anam` file carries, the photoreal GenAI decoder, the
film-style cartoon, the benchmark, the ladder and the live call: start, a 4 kb/s link,
40 % packet loss, background blur, the cartoon from our trained network, the 3D avatar and end call. It closes on
what held us back: no NVIDIA GPU on our laptop. The
[demo folder](demo/README.md) also has the photoreal GenAI decoder, the three ladder rungs, the voice comparison and
the real 40.9 kB `.anam` file.

## What it looks like

**The same moment, three ways.** At 8.0 kb/s with the voice included, Anamnesis keeps the face. AV1 was asked for
5.8 kb/s, could not go that low, used 21.4 kb/s for the picture alone, and still breaks into blocks.

[![The camera, Anamnesis at 8.0 kb/s, AV1 at 21.4 kb/s](demo/screens/compare_camera_anamnesis_av1.jpg)](demo/anamnesis_demo.mp4)

**The same motion numbers can drive a cartoon.** The film-style cartoon is repainted from the key photo by a 4.4 M-parameter
network we distilled from SD-Turbo. It follows the speaker's mouth, eyes and brows, and the real face never leaves the sender.

![Camera frames beside the film-style cartoon](presentation/assets/toon_pairs.jpg)
![The cartoon's expressions](presentation/assets/toon_expressions.jpg)

**The live call in a browser, on a 4 kb/s link.** Our own prototype, no GPU and no server. Each mode shows the sender,
the Anamnesis receiver and an ordinary VP8 call over the same link (VP8 cannot stay inside 4 kb/s; its real rate is shown).

[![Live call modes: 40 % packet loss, background blur, film-style cartoon, 3D avatar](demo/screens/live_modes.jpg)](demo/how_it_works.mp4)

## Results at a glance

| | Result |
|---|---|
| 41 s talking clip, voice included | 92.9 MB camera file → **40.9 kB** `.anam` file (**8.0 kb/s**) |
| Public benchmark, 4 unseen speakers | **3.8 kb/s**, against 17.2 kb/s, the lowest AV1 could reach; identity 0.93 vs 0.91; DISTS 0.061 vs 0.103 |
| Where AV1 still wins | LPIPS 0.115 vs our 0.149; PSNR 32 vs 17.6 dB (a generator redraws, it does not copy pixels) |
| Lowest rung of the same file | the words alone, **0.43 kb/s** once a key photo and an 8 s voice sample have arrived (3.41 kb/s over the 41 s clip with them), spoken in the speaker's own voice (consent, offline, watermarked) |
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

One file plays at three levels (the semantic ladder): everything at 8.0 kb/s; voice only at 5.2 kb/s, with the face
animated from the voice; words only at 0.43 kb/s after a one-time photo and voice sample. Aletheia borrows analysis by synthesis from speech coding: the
encoder runs the decoder and sends a new key photo only when the viewer would see drift (12 key photos → 3 on our
hardest clip).

## What we trained

All on free Kaggle T4 GPUs, with public data only (RAVDESS, FFHQ). No recording of the team was uploaded.

| Model | Result | Used? |
|---|---|---|
| Face tokens v1: motion tokenizer (residual vector quantiser) + transformer prior | motion 0.12–0.5 kb/s instead of 2.09; works on unseen people; expressions less accurate | yes, lowest-bandwidth rung |
| Face tokens v2: pose kept in the classic codec, bigger model | head angle fixed; expressions got worse | no, reported as a negative result |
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
| `kaggle/`, `colab/` | GPU notebooks: face tokens v1 and v2, cartoon network, public benchmark |

## Privacy and limits

- The voice clone runs only on the sender's own machine, needs a consent file, uses only the clip's own voice sample
  and refuses to write audio unless its watermark is detected.
- The demo videos show a team member, with consent. Raw camera recordings and voice-clone material stay on the
  laptop.
- The photoreal decoder is not real time on our laptop (2.7 s per frame; 7.9 frames/s on a T4). Large head turns
  smear, hands are softer than the face, and in our first blind test the viewer spotted the reconstruction every time.
  The report's section 13 lists every known failure.
