# Anamnesis: send the story, not the pixels

[![tests](https://github.com/Kartik-ra/anamnesis/actions/workflows/tests.yml/badge.svg)](https://github.com/Kartik-ra/anamnesis/actions/workflows/tests.yml)

**A video call for links too weak for video.** Ordinary calls send pixels, and freeze when the signal drops. Anamnesis
sends a photo and a running description of the person: how they move, how they sound and what they say. On the other
side, generative models redraw the face and speak the voice again.

**A 41-second clip of 92.9 MB becomes 23.9 kB, voice included.** That is 4.7 kb/s; a normal phone call
uses about 12 kb/s for the sound alone.

![Event, track and problem statement](report/event_banner.png)

**Team Sacred_coders:** Khushi (1DS23EI028) · Inchara Swamy (1DS23EI022) · Kartik Mishra (1DS24EI026)

| | |
|---|---|
| **Demo video** (2 min 10 s) | **[Watch on YouTube](https://youtu.be/aiRtYhPGnEg)** · [MP4 file](demo/demo_video.mp4?raw=true) · every demo in [demo/](demo/README.md) |
| **Report** (30 pages) | [report/REPORT.pdf](report/REPORT.pdf) · [Markdown version](report/REPORT.md) |
| **Slides** (17 slides) | [presentation/Anamnesis_Sacred_coders.pptx](presentation/Anamnesis_Sacred_coders.pptx) |
| **System architecture** | [report/architecture.png](report/architecture.png) |
| **Results** (all measured numbers) | [results/](results/README.md) |
| **Live prototype** (runs in a browser) | [live/](live/README.md) |
| **GenAI pipeline** (encoder, `.anam` file, decoder) | [genai/](genai/README.md) |
| **Training notebooks** (Kaggle) | [kaggle/](kaggle/) · [colab/](colab/) |

## Watch it work

[![Anamnesis demo video, moving preview](demo/screens/demo_video_preview.webp)](https://youtu.be/aiRtYhPGnEg)

**[▶ Watch the demo video on YouTube](https://youtu.be/aiRtYhPGnEg)** (2 min 10 s, with sound), or [download the MP4](demo/demo_video.mp4?raw=true) (1080p, 46 MB). Produced by the team in Blender and Python; the faces, the rebuilt voice and every number are real project outputs.
More clips, voice samples and the real 24 kB `.anam` file are in the [demo folder](demo/README.md).

## What it looks like

**The same moment, three ways.** At 4.7 kb/s with the voice included, Anamnesis keeps the face. AV1 was asked for
5.8 kb/s, could not go that low, used 21.4 kb/s for the picture alone, and still breaks into blocks.

[![The camera, Anamnesis at 4.7 kb/s, AV1 at 21.4 kb/s](demo/screens/compare_camera_anamnesis_av1.jpg)](demo/genai_decoder/talking_with_voice.mp4?raw=true)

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

**The realistic face of the live call, drawn by a network we trained.** Top: the camera. Bottom: what the network draws from one photo
and the motion (made offline with the call's network). Five moments spread evenly over the clip, not picked for quality. Teeth and fast lip shapes are still softer than the camera.

![Camera frames above the faces drawn by our own network](demo/screens/live_face_camera_ours.jpg)

## Results at a glance

| | Result |
|---|---|
| 41 s talking clip, voice included | 92.9 MB camera file → **23.9 kB** `.anam` file (**4.7 kb/s**). Our first version needed 40.9 kB (8.0 kb/s) for the same measured picture quality ([report, section 11.6](report/REPORT.md)) |
| Public benchmark, 4 unseen speakers | **3.8 kb/s**, against 17.2 kb/s, the lowest AV1 could reach; identity 0.93 vs 0.91; DISTS 0.061 vs 0.103 |
| Where AV1 still wins | LPIPS 0.115 vs our 0.149; PSNR 32 vs 17.6 dB (a generator redraws, it does not copy pixels) |
| Lowest rung of the same file | the words alone, **0.18 kb/s** once a key photo and an 8 s voice sample have arrived (2.47 kb/s over the 41 s clip with them), spoken in the speaker's own voice (consent, offline, watermarked) |
| What viewers said | voice rated 3.75 of 5, against 4.25 for the original and 2.0 for Opus at 6 kb/s; the picture is still told apart side by side (14 of 15). A small test: 4 voice ratings, 15 picture answers |
| Live browser call | about 2–4 kb/s for the real face, 1–4 kb/s for the cartoon modes, on a laptop without a graphics card |

**First version and now**

| | First version | Now |
|---|---|---|
| 41 s talking clip, voice included | 40.9 kB (8.0 kb/s) | **23.9 kB (4.7 kb/s)**, same measured picture quality |
| Face motion on unseen people | 2.5–3.3 kb/s | **0.9–1.2 kb/s** |
| Calls | sender and receiver on one page | **two devices, joined by a meeting link**, encrypted |
| Realistic face in a call | a photo bent by a mesh | **drawn by our own network**: picture error in the call (LPIPS) 0.218 → 0.062 |
| Is the drawn face true? | checked offline by the encoder | **checked during the call** by the truth meter |
| Under attack | – | **about 460,000 hostile messages** in the automatic tests: none crashes the call |
| Automatic tests | – | **83**, run on Linux and Windows after every push |

![Rate against quality on the public benchmark](results/public_benchmark/bench_public.png)

## How it works

[![Anamnesis system architecture: sender, .anam file, receiver, three levels and the live call](report/architecture.png)](report/architecture.png)

1. **Mneme, the encoder**, takes one key photo and reads 69 motion numbers from every frame. A coder we trained packs them into
   about 1 kb/s. It also writes the voice as tokens, the words with their times, and events such as "smiles".
2. **Aletheia, the verifier**, runs the decoder inside the encoder and sends a new photo only when the viewer would see drift.
3. **Eikon, the decoder**, sees only that file and rebuilds the face, the expressions and the voice.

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

**23 finished training runs; 7 models are in use.** The newest networks alone took about 39 hours of training on pairs of T4 GPUs. All of it ran
on free Kaggle GPUs, with public data only (RAVDESS, HDTF, CelebV-HQ, LibriSpeech, LibriTTS, FFHQ; several allow research use only). No recording of the team was uploaded.

| Model | Result | Used? |
|---|---|---|
| **Motion entropy model**: adaptive arithmetic coder with tables trained on public faces | face motion 2.5–3.3 → 0.9–1.2 kb/s on unseen people, same dead band | **yes, in every file** |
| **Live face network** (5.0 M parameters, 20.0 h, 142,554 steps) | draws the realistic face in the browser. 600 pictures of unseen people: LPIPS 0.0919, against 0.0876 for LivePortrait and 0.1178 for a still photo, with a drawer of 15 MB instead of 421 MB. It learned by copying LivePortrait | **yes, live call** |
| **Live motion reader** (5.5 M parameters) | reads the motion from the camera: head angle within 0.83°, lip correlation 0.84 on unseen people; 22 MB instead of 113 MB | **yes, live call** |
| Detail code (8.0 h, 52,881 steps): 2 extra bytes per picture | public video of unseen people: LPIPS 0.0765, better than LivePortrait's 0.0840. On our own webcam clip the mouth got softer (0.215 against 0.182) | optional, off by default |
| Voice to face: three networks | lip correlation 0.27 live, 0.36 offline: too weak | no |
| Face tokens v1: motion tokenizer (residual vector quantiser) + transformer prior | motion 0.12–0.5 kb/s instead of 2.09; works on unseen people; expressions less accurate | replaced by v3 (still the one in the public benchmark) |
| Face tokens v2: pose kept in the classic codec, bigger model | head angle fixed; expressions got worse | no; a loader bug left it only a handful of clips, replaced by v3 |
| Face tokens v3: finite scalar quantiser, 4.9 h of public video | the design scores expression correlation 0.87 on 49 unseen people or videos when trained again without them; the weights in use reach 0.94 re-read from the painted face on our own clip | optional, for very thin links |
| Voice-token prior: two small transformers (LibriSpeech, LibriTTS) | voice layer 28 % smaller on our clip, 17 % with the newer model alone on 1,000 public clips of unseen speakers; decoded voice bit-for-bit the same | optional |
| Dropped or research only: priors for FocalCodec (3 runs), a voice-decoder tuning (2), picture refiners (2), a bigger face-token model | FocalCodec with our prior is level with P2PSynCodec at 42 % less data; the other three gave no gain | no, reported in [results/](results/README.md) |
| Cartoon network: 4.4 M U-Net distilled from SD-Turbo | film-style cartoon in 2.6 s in the browser instead of 9 s plus a helper | yes, live app |

One more run failed: a lighter face network broke down after 1,841 steps because of number overflow. We found the cause and
fixed the training code.

The open models we build on: LivePortrait, Mimi, Whisper, Ditto, Chatterbox, SD-Turbo (teacher only), MediaPipe.

## Try it

Live call (Node.js 18+, Chrome or Edge). On Windows, double-click `start.bat`. Anywhere else:

```powershell
cd live
npm install
npm run dev
```

Then open http://localhost:5173 and press **Start call**. **Call another device** on the same page makes a
meeting link for a call between two people. The call itself goes straight between them; public services only introduce
the two devices, with sealed messages they cannot read. Details in [live/README.md](live/README.md).

The offline GenAI pipeline (Python 3.12, about 3 GB of models downloaded on first run) is described in
[genai/README.md](genai/README.md).

Tests: `npm test` in `live/` (56) and `genai/.venv-audio/Scripts/python -m unittest discover -s tests` (27; the 4 that need
downloaded or trained models are skipped when those are absent). GitHub runs them on Linux and Windows after every push.

## Repository map

| Folder | What is in it |
|---|---|
| `demo/` | demo videos, the live-call walkthrough, ladder rungs, voice samples, the `.anam` file |
| `report/` | technical report (Markdown and PDF), `make_pdf.py` to rebuild the PDF |
| `presentation/` | the slides and `build.js` that generates them (`npm install`, `node build.js`) |
| `results/` | measured numbers: public benchmark, trained models, talking clip, hard clips, compute |
| `live/` | Anamnesis Live, the real-time browser prototype, and the two-device call |
| `genai/` | the GenAI codec: `encode.py`, `anam.py` (file format), `aletheia.py`, `decode.py`, `ladder.py`, `metrics.py`, benchmarks |
| `tests/` | tests of the file format and coders |
| `.github/workflows/` | automatic tests, and the build of the demo site |
| `kaggle/`, `colab/` | GPU notebooks: face tokens v1 to v3, voice prior, cartoon network, live face networks, public benchmark |

## What is live and what is recorded

| Part | Live in the browser | Recorded or simulated |
|---|---|---|
| Face reading, motion packets, loss repair | yes, on the device | |
| Call between two devices | yes, a real encrypted connection | tested so far between two pages on one computer |
| Realistic face in a call | yes, drawn by our own network: 4 to 6 pictures/s with both ends on one laptop | the weights are not in the repository; without them the call bends the key photo |
| Truth meter in a call | yes: every few seconds the sender's device redraws the face from the bytes it sent and compares it with the camera; it says "not sure yet" when its checks disagree | |
| Fault buttons in a call | yes: cut the link, send random bytes, or freeze the checked face to see whether the truth meter notices | |
| Weak link | the brake on the data is real: packets are held back and dropped | its speed and loss are chosen in a menu, not measured on a mobile network |
| Photoreal face in the demo video | no: made offline, 2.7 s per frame on our laptop | recorded |
| Our voice codec | no: offline pipeline; live calls use the browser's Opus | recorded |
| Film-style cartoon | yes, with our trained network | |
| Ordinary-video comparison (VP8) | yes, encoded live under the same limit | |

## Privacy and limits

- The voice clone runs only on the sender's own machine, needs a consent file, uses only the clip's own voice sample
  and refuses to write audio unless its watermark is detected.
- The demo videos show a team member, with consent. Raw camera recordings and voice-clone files are not published.
- The offline photoreal decoder takes 2.7 s per frame on our laptop (7.9 frames/s on a T4). Our own live face network manages 4 to 6
  pictures a second, still far from smooth video, and shows the caller 0.5 to 0.8 s late. Large head turns
  smear, hands are softer than the face, and side by side viewers still tell the picture from the camera (14 of 15 answers).
  The report's section 13 lists every known failure.

## Trained weights and licence

Trained weights for the voice prior, face tokens and the live face are withheld until publication. The jury can request them or a live
demonstration. The live app includes the trained cartoon network.

© 2026 Team Sacred_coders. All rights reserved. The hackathon jury and organisers may view and run this project to evaluate
it; any other use needs the team's written permission. See [LICENSE](LICENSE). Third-party models, libraries and data keep
their own licences.
