# Anamnesis: send the story, not the pixels

[![The Anamnesis website: try a live call, or watch it run on test clips](demo/screens/website_home.jpg)](https://kartik-ra.github.io/anamnesis/)

[![tests](https://github.com/Kartik-ra/anamnesis/actions/workflows/tests.yml/badge.svg)](https://github.com/Kartik-ra/anamnesis/actions/workflows/tests.yml)

**A video call for links too weak for video.** Ordinary calls send pixels, and freeze when the signal drops. Anamnesis
sends one photo and a running description of the person: how they move, how they sound and what they say. On the other
side, generative models redraw the face and speak the voice again.

**A 41-second clip of 92.9 MB becomes 23.9 kB, voice included.** That is 4.7 kb/s; a normal phone call
uses about 12 kb/s for the sound alone.

![Event, track, problem statement, team and members](report/event_banner.png)

| | |
|---|---|
| **Live demo** (Chrome or Edge) | **[Open the website](https://kartik-ra.github.io/anamnesis/)**: test clips and a live call by link |
| **Demo video** (2 min 10 s) | **[Watch on YouTube](https://youtu.be/aiRtYhPGnEg)** · [MP4 file](demo/demo_video.mp4?raw=true) · [all demos](demo/README.md) |
| **Report** (34 pages) | [PDF](report/REPORT.pdf) · [Markdown](report/REPORT.md) |
| **Slides** (21 slides) | [Anamnesis_slides.pptx](presentation/Anamnesis_slides.pptx) |
| **System architecture** | [architecture.png](report/architecture.png) |
| **Results** (all measured numbers) | [results/](results/README.md) |
| **Live prototype** (runs in a browser) | [live/](live/README.md) |
| **GenAI pipeline** (encoder, `.anam` file, decoder) | [genai/](genai/README.md) |
| **Training notebooks** (Kaggle and Colab) | [kaggle/](kaggle/) |

## Watch it work

[![Anamnesis demo video, moving preview](demo/screens/demo_video_preview.webp)](https://youtu.be/aiRtYhPGnEg)

2 min 10 s with sound, also as an [MP4 file](demo/demo_video.mp4?raw=true). Produced by the team in Blender and Python; the
faces, the rebuilt voice and every number are real project outputs.

## A call that survives a weak link

On a strong link this is an ordinary video call. **Pull the internet lever down** and, within a second, a network we trained draws
the face from one photo and a stream of small numbers, about 1 to 4 kb/s. The same happens by itself when the video stops
arriving. The truth meter keeps checking the drawing against the sender's camera: here it matches 88 %. Both ends ran on one
laptop with a test clip.

![Anamnesis Call: the face drawn by our network, 88 % match with the camera, 1.1 kb/s](demo/screens/live_call.jpg)

**Share a slide in the call.** It is sent once, and again only when it changes, and always waits behind the face.

**Shrink a talking video.** Another page turns a video of one person talking into one small file and plays it beside the original.
Our 41 s clip goes from 9.7 MB to 86.7 kB: 112 times smaller, voice included. It works for one face, not for a match or a landscape.

![The shrinker: the 9.7 MB video and the face redrawn from 86.7 kB](demo/screens/shrink.jpg)

**On a 4 kb/s link an ordinary call freezes; Anamnesis keeps moving.** The demo page runs both side by side. It bends the
photo instead of using the network, so the edges are softer here.

![The demo page on a 4 kb/s link: camera, Anamnesis at 2.3 kb/s, and a frozen ordinary call](demo/screens/2_link_4kbps.jpg)

**The same numbers can drive a cartoon or a 3D character**, so the real face never leaves the sender.

| Film-style cartoon, painted by our network | 3D character, from 14 bytes |
|---|---|
| ![Film-style cartoon in the demo](demo/screens/film_style_cartoon_face.jpg) | ![3D character in the demo](demo/screens/3d_cartoon_avatar_face.jpg) |

More, with packet loss and a blurred background: [all demos, clips and voice samples](demo/README.md).

## Results

**The same moment, three ways.** At 4.7 kb/s with the voice included, Anamnesis keeps the face. AV1 was asked for
5.8 kb/s, could not go that low, used 21.4 kb/s for the picture alone, and still breaks into blocks.

[![The camera, Anamnesis at 4.7 kb/s, AV1 at 21.4 kb/s](demo/screens/compare_camera_anamnesis_av1.jpg)](demo/genai_decoder/talking_with_voice.mp4?raw=true)

| | Result |
|---|---|
| 41 s talking clip, voice included | 92.9 MB camera file → **23.9 kB** `.anam` file (**4.7 kb/s**). Our first version needed 40.9 kB (8.0 kb/s) for the same measured picture quality ([report, section 11.6](report/REPORT.md)) |
| Public benchmark, 4 unseen speakers | **3.8 kb/s**, against 17.2 kb/s, the lowest AV1 could reach; identity 0.93 vs 0.91; DISTS 0.061 vs 0.103 |
| Where AV1 still wins | LPIPS 0.115 vs our 0.149; PSNR 32 vs 17.6 dB (a generator redraws, it does not copy pixels) |
| Lowest rung of the same file | the words alone, **0.18 kb/s** once a key photo and an 8 s voice sample have arrived (2.47 kb/s over the 41 s clip with them), spoken in the speaker's own voice (consent, offline, watermarked) |
| What an outside AI judge said | GPT 6.3 Astra, blind, 212 pictures of 21 unseen people: our picture was the clearer one in **422 of 422** comparisons with AV1, which had 25 % more bytes. Head, eyes, mouth and expression were read as from the camera in 91 % of answers (AV1 88 %, camera shown twice 98 %) |
| Do the events survive? | Smiles, raised eyebrows, nods and head turns found on the camera frames and again on the rebuilt frames of three clips: **13 of 13 kept**, none missed, starting within 0.06 s (median per clip); 4 extra ones were found |
| What viewers said | voice rated 3.75 of 5, against 4.25 for the original and 2.0 for Opus at 6 kb/s; the picture is still told apart side by side (14 of 15). A small test: 4 voice ratings, 15 picture answers. In a later informal test with 10 people, 9 preferred our voice to Opus, and 4 could not tell our video from the camera; the others noticed the neck |
| Live browser call | about 2–4 kb/s for the real face, 1–4 kb/s for the cartoon modes, on a laptop without a graphics card |

<details>
<summary><b>What improved since our first version</b></summary>

| | First version | Now |
|---|---|---|
| 41 s talking clip, voice included | 40.9 kB (8.0 kb/s) | **23.9 kB (4.7 kb/s)**, same measured picture quality |
| Face motion on unseen people | 2.5–3.3 kb/s | **0.9–1.2 kb/s** |
| Calls | sender and receiver on one page | **two devices, joined by a meeting link**, encrypted; ordinary video on a strong link, the drawn face on a weak one; shared slides |
| Realistic face in a call | a photo bent by a mesh | **drawn by our own network**: picture error in the call (LPIPS) 0.218 → 0.062 |
| Is the drawn face true? | checked offline by the encoder | **checked during the call** by the truth meter |
| Under attack | – | **about 460,000 hostile messages** in the automatic tests: none crashes the call |
| Automatic tests | – | **111**, run on Linux and Windows after every push |

</details>

All measured numbers are in [results/](results/README.md).

## How it works

[![Anamnesis system architecture: sender, .anam file, receiver, three levels and the live call](report/architecture.png)](report/architecture.png)

1. **Mneme, the encoder**, takes one key photo and reads 69 motion numbers from every frame. A coder we trained packs them into
   about 1 kb/s. It also writes the voice as tokens, the words with their times, and events such as "smiles".
2. **Aletheia, the verifier**, runs the decoder inside the encoder and sends a new photo only when the viewer would see drift
   (12 key photos → 3 on our hardest clip).
3. **Eikon, the decoder**, sees only that file and rebuilds the face, the expressions and the voice.

**What must the encoder keep, and what does the decoder do with it?** Measured on the 41 s clip:

| Kept | Size | The decoder uses it to | Without it |
|---|---|---|---|
| Who: one photo | 9.5 kB | draw the face, hair and room of every frame | there is no face to draw |
| How they move: 69 numbers per frame | 5.3 kB | bend and repaint the photo | movement is guessed from the voice, and the real lips are missed (match 0.05 of 1) |
| How they sound: voice tokens | 8.1 kB | speak in the same voice (similarity 0.99) | a cloned voice: the same person (0.88), but its own rhythm |
| What they say: words with times | 0.5 kB | write captions, search, and speak when nothing else arrives | the lowest level is gone |
| What happens: smiles, nods, turns | 0.1 kB | find a moment without decoding video | the picture is the same, search by event is lost |

Everything else is left out: the pixels of 1,023 of 1,024 frames, wall texture, camera noise, movement too small to see.

One file plays at three levels: everything at 4.7 kb/s; voice only at 3.6 kb/s, with the face animated from the voice;
words only at 0.18 kb/s after a one-time photo and voice sample.

Three things pixels cannot do:

- **A video message inside one QR code.** Face, mood and words fit in one printed square (under 150 bytes for the default
  message). A phone opens it and the character speaks.
- **Search and proof.** Find a word or a smile in the file without decoding a frame. Every file can be signed; flip one bit and it is rejected.
- **Break the network.** One button drags the live link down to about 5 kb/s with a third of the packets lost, next to an ordinary call.

## What we trained

**24 finished training runs, about 187 GPU hours, 7 models in use.** All on free Kaggle and Colab GPUs, with public data only;
no recording of the team was uploaded. The hours count each GPU of a pair and include data preparation, tests and failed
runs ([how they add up](results/training/gpu_hours.json)).

| In use | What it does |
|---|---|
| **Motion entropy model** | packs the face motion: 2.5–3.3 → 0.9–1.2 kb/s on unseen people |
| **Live face network** (two parts, 5.0 M parameters) | draws the realistic face in the browser; 15 MB instead of 421 MB |
| **Live motion reader** (5.5 M) | reads the motion from the camera; 22 MB instead of 113 MB |
| **Cartoon network** (4.4 M) | film-style cartoon in 2.6 s in the browser |
| **Voice-token priors, face tokens** | optional layers for even thinner links |

<details>
<summary><b>Every model and how well it did, including the ones we dropped</b></summary>

| Model | Result | Used? |
|---|---|---|
| **Motion entropy model**: adaptive arithmetic coder with tables trained on public faces | face motion 2.5–3.3 → 0.9–1.2 kb/s on unseen people, same dead band | **yes, in every file** |
| **Live face network** (5.0 M parameters, 20.0 h, 142,554 steps) | draws the realistic face in the browser. 600 pictures of unseen people: LPIPS 0.0919, against 0.0876 for LivePortrait and 0.1178 for a still photo, with a drawer of 15 MB instead of 421 MB. It learned by copying LivePortrait | **yes, live call** |
| **Live motion reader** (5.5 M parameters) | reads the motion from the camera: head angle within 0.83°, lip correlation 0.84 on unseen people; 22 MB instead of 113 MB | **yes, live call** |
| Detail code (8.0 h, 52,881 steps): 2 extra bytes per picture | public video of unseen people: LPIPS 0.0765, better than LivePortrait's 0.0840. On our own webcam clip the mouth got softer (0.215 against 0.182) | optional, off by default |
| Lighter live face (5.5 h, 26,732 steps): a drawer of 6.4 MB instead of 15 MB | on unseen people LPIPS 0.1033, against 0.0932 for the network in use on the same pictures; softer mouth | no |
| Voice to face: three networks | lip correlation 0.27 live, 0.36 offline: too weak | no |
| Face tokens v1: motion tokenizer (residual vector quantiser) + transformer prior | motion 0.12–0.5 kb/s instead of 2.09; works on unseen people; expressions less accurate | replaced by v3 (still the one in the public benchmark) |
| Face tokens v2: pose kept in the classic codec, bigger model | head angle fixed; expressions got worse | no; a loader bug left it only a handful of clips, replaced by v3 |
| Face tokens v3: finite scalar quantiser, 4.9 h of public video | the design scores expression correlation 0.87 on 49 unseen people or videos when trained again without them; the weights in use reach 0.94 re-read from the painted face on our own clip | optional, for very thin links |
| Voice-token prior: two small transformers (LibriSpeech, LibriTTS) | voice layer 28 % smaller on our clip, 17 % with the newer model alone on 1,000 public clips of unseen speakers; decoded voice bit-for-bit the same | optional |
| Dropped or research only: priors for FocalCodec (3 runs), a voice-decoder tuning (2), picture refiners (2), a bigger face-token model | FocalCodec with our prior is level with P2PSynCodec at 42 % less data; the other three gave no gain | no, reported in [results/](results/README.md) |
| Cartoon network: 4.4 M U-Net distilled from SD-Turbo | film-style cartoon in 2.6 s in the browser instead of 9 s plus a helper | yes, live app |

The first attempt at the lighter face failed after 1,841 steps because of number overflow. We found the cause, fixed the
training code and ran it again.

</details>

The open models we build on: LivePortrait, Mimi, Whisper, Ditto, Chatterbox, SD-Turbo (teacher only), MediaPipe.

## Try it

**In the browser:** [open the website](https://kartik-ra.github.io/anamnesis/) in Chrome or Edge. **Try a live call** makes a meeting
link for two people; the call goes straight between them, encrypted. If a network blocks that, it goes through an encrypted relay.

**On your computer** (Node.js 18+): double-click `start.bat` on Windows, or

```powershell
cd live
npm install
npm run dev
```

and open http://localhost:5173. The offline pipeline (Python 3.12) is described in [genai/README.md](genai/README.md).
111 automatic tests run on Linux and Windows after every push.

**About speed.** Our own machine is a laptop without an NVIDIA graphics card (Intel Iris Xe); only the training ran on free cloud GPUs. On the laptop our live face network
draws 3 to 6 pictures a second with both ends of the call on that one laptop, and the photoreal decoder needs 2.7 s per picture. On a free
NVIDIA T4 the photoreal decoder is about 21 times faster (0.13 s, 7.9 pictures a second); we estimate that an RTX 3060-class card would make it
real time. We have not measured the live call on an NVIDIA card.

## What is live and what is recorded

The live call, the realistic face, the truth meter and the cartoon run in the browser. The photoreal face in the demo
video and our voice codec are made offline.

<details>
<summary><b>Part by part</b></summary>

| Part | Live in the browser | Recorded or simulated |
|---|---|---|
| Face reading, motion packets, loss repair | yes, on the device | |
| Call between two devices | yes, a real encrypted connection | tried between a laptop and a real phone with their own cameras, and between this laptop and a computer in another network with a recorded clip; a network that blocks direct calls uses an encrypted relay, without ordinary video |
| Realistic face in a call | yes, drawn by our own network: 3 to 6 pictures/s with both ends on one laptop | the networks are published encrypted: our website opens them, a copy of this repository bends the key photo instead |
| A call that keeps moving | yes: between two drawn faces the head follows the motion numbers. Longest standstill 0.8 s at every lever position; a dropped connection came back within 3 s | both ends on one laptop; the phone was an emulated one |
| Truth meter in a call | yes: every few seconds the sender's device redraws the face from the bytes it sent and compares it with the camera; it says "not sure yet" when its checks disagree | |
| Fault buttons in a call | yes: cut the link, send random bytes, or freeze the checked face to see whether the truth meter notices | |
| Weak link | the brake on the data is real: packets are held back and dropped. The takeover by the drawn face also starts by itself when video stops arriving | the lever chooses speed and loss; not yet measured on a mobile network |
| Shared slides | yes: a small version first, then a sharp one | |
| Video shrinker | yes, on the device; it takes as long as the video lasts | its voice is Opus at 8 kb/s, not our own codec |
| Photoreal face in the demo video | no: made offline, 2.7 s per frame on our laptop | recorded |
| Our voice codec | no: offline pipeline; live calls use the browser's Opus | recorded |
| Film-style cartoon | yes, with our trained network | |
| Ordinary-video comparison (VP8) | yes, encoded live under the same limit | |

</details>

## What comes next

Two new uses of the same idea. Both are **early experiments**: they work on test recordings on our laptop, and their code is not in this
repository yet.

| | The idea | Where we are today | Still to do |
|---|---|---|---|
| **Lecture mode** | Send each slide once, then only the speaker's motion and voice | Works from start to finish on recorded talks. On the two talks compared so far, AV1 needed about three times our bytes for slides as sharp; at that size its speaker looked better than ours. | A sharper speaker, the blind test, live use |
| **Flight mode**, for drones on a weak link | Send a clear view every few seconds and numbers for how the view moves; the receiver rebuilds the pictures between | A first version rebuilt 24 s of a real 720p flood flight (no sound) from about 32 kb/s, or 29 kb/s using only past views, as a live link must. AV1, pushed as low as it would go at the same size and speed, used 57 kb/s: against our 34 kb/s version it looked worse on a perceptual score (LPIPS 0.45 against 0.40) and slightly better on raw pixel error (PSNR 28.6 against 27.8 dB). | Moving cars and people are not followed yet, forest turns soft, and it has run on one recording and never on a drone |

![A flood filmed by a drone: original on the left, rebuilt on the right](report/flight_mode.jpg)

*Left: the camera. Right: rebuilt from our file (past and next view, 34 kb/s). The road, the houses and the water line stay readable. Footage: Larry Epling, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0),
scaled down; the right half is our reconstruction.*

## Privacy and limits

- The voice clone runs only on the sender's own machine, needs a consent file, uses only the clip's own voice sample
  and refuses to write audio unless its watermark is detected.
- The demo videos show a team member, with consent. Raw camera recordings and voice-clone files are not published.
- The offline photoreal decoder takes 2.7 s per frame on our laptop (7.9 frames/s on a T4). Our own live face network manages 3 to 6
  pictures a second, still far from smooth video, and shows the caller 0.5 to 1.0 s late. Large head turns
  are drawn smaller than they are (the offline decoder smears them), hands are softer than the face, and most viewers still tell the picture from the camera side by side, often by the neck, because the shoulders stay still while the head moves.
  The report's section 13 lists every known failure.

<details>
<summary><b>What is in each folder</b></summary>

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
| `kaggle/` | GPU notebooks: face tokens v1 to v3, voice prior, cartoon network, live face networks, public benchmark |

</details>

## Trained weights and licence

The networks of the live face are in the repository as encrypted files (`*.onnx.locked`, AES-128-GCM). Our website opens them;
a copy of the repository runs the call with the bent photo. [How models, calls and files are protected](report/REPORT.md#119-how-the-models-calls-and-files-are-protected). Trained weights for the voice prior and face tokens are withheld until publication. The jury can request them or a live
demonstration. The live app includes the trained cartoon network.

© 2026 the Anamnesis team, named in the banner above. All rights reserved. The competition jury and organisers may view and run this project to evaluate
it; any other use needs the team's written permission. See [LICENSE](LICENSE). Third-party models, libraries and data keep
their own licences.
