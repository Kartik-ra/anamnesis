# Anamnesis Live: the real-time semantic call in the browser

No GPU and no server: the sender and the receiver both run in one browser tab, joined by a simulated network link, with
an ordinary VP8 video call beside them on the same link for comparison.

## Run

Node.js 18 or newer, Chrome or Edge.

```powershell
cd live
npm install
npm run dev
```

Open http://localhost:5173, choose **Webcam** (or a test clip) and press **Start call**. The same button becomes
**End call**, which turns off the camera, microphone and both streams.

Tests: `npm test` (9 codec tests).

## What the panels show

| Panel | What it shows |
|---|---|
| Sender | The camera. It never leaves the device. Below it, the expression values read from the face. |
| Anamnesis receiver | What the other side rebuilds from one key photo plus motion, with the live bit rate. |
| Ordinary video call | VP8 on the same link. Its resolution follows the bit rate, as in WebRTC: sharp at ~700 kb/s, blurred or frozen on a thin link. |

**Receiver shows** picks how the caller is seen:

| Mode | What is sent | Notes |
|---|---|---|
| Your real face | key photo (10–25 kB once) + about 3–4 kb/s of motion | real face samples (mouth open, smile, eyes closed) are learned in spare bandwidth |
| Film-style cartoon | cartoon key photo + motion | made on the sender by our trained cartoon network (`public/models/toon_student.onnx`, WebGPU, about 2.6 s); falls back to `genai/toon.py serve` if the file is missing |
| 3D cartoon avatar | 14 bytes about the look + about 1 kb/s of expressions | skin, hair, eyes, top, beard, face shape and a male/female estimate from one frame; the estimate is local, never stored, and **Avatar look** overrides it |
| 3D head | motion only | full privacy |

**Blur background** blurs the room before encoding, for both calls (key photo 20–41 % smaller; see
`genai/blur_bench.py`). The app takes a new key photo by itself after a big move, and sends the part of the room the
caller uncovers once, in spare bandwidth.

Recorded panels further down: the blind "which one is real?" test, the voice listening test (Original, Anamnesis
2.2 kb/s, Opus 6 kb/s), the GenAI decoder side by side with AV1, and the semantic ladder. Their media files are kept
out of the public repository because they show team members.

## Demo moves

1. **Bandwidth** at 4 kb/s: the ordinary call freezes and Anamnesis keeps moving.
2. **Packet loss** at 40 %: dead reckoning keeps the face alive; set **Prediction** to "Hold last value" to compare.
3. **Auto rate**: a PI controller holds the stream at the target bit rate.
4. **Captions** in Hindi: speech travels as text and is translated on the device (Chrome 138+).

## Ideas borrowed from other fields

| Idea | Borrowed from | Where |
|---|---|---|
| Send a channel only when the receiver's prediction would be visibly wrong | dead reckoning in multiplayer games (IEEE 1278) | `src/codec/predictor.js`, `encoder.js` |
| Thresholds at the just-noticeable difference | psychophysics | `src/codec/schema.js` |
| Face as expression units, not pixels | FACS (Ekman), ARKit blendshapes | `src/codec/schema.js` |
| Nothing sent when nothing changes; periodic I-packets | telephony DTX; video I-frames | `encoder.js` |
| Corrections glide instead of snapping | critically damped spring | `src/codec/decoder.js` |
| Head pose from point clouds | Horn's absolute orientation (1987) | `src/codec/photoModel.js` |
| Face-sample dictionary, learn only what is new | music samplers; LZ77 dictionaries | `src/codec/samples.js` |
| Samples sent only in spare capacity | LEDBAT background transfer | `src/net/sampleTransfer.js` |
| Person masks computed by the receiver, so they cost no bytes | decoder-side information (Wyner–Ziv) | `src/render/compose.js` |
| Hole behind the person filled from the surroundings | push-pull inpainting | `src/render/compose.js` |
| Photos only from still, neutral frames | camera "smile shutter" | `src/main.js` |
| Photo re-posed by a triangle mesh | image morphing (Beier–Neely) | `src/render/photoRenderer.js` |
| Back off when delay rises | delay-based congestion control (WebRTC GCC) | `encoder.js` |
| Rate control | PI controller | `encoder.js` |
| Bursty loss model | Gilbert–Elliott channel | `src/net/channel.js` |
| Honest header accounting | ROHC header compression | `src/net/channel.js` |
| Cartoon network in the browser | knowledge distillation (teacher SD-Turbo) | `src/render/toonNet.js` |

## Assets and licences

| Asset | Source | Licence |
|---|---|---|
| Face tracking, person segmentation | Google MediaPipe (`face_landmarker.task`, `selfie_segmenter.tflite`) | Apache 2.0 |
| Age/gender estimate for the avatar | face-api.js models | MIT |
| Avatar head `facecap.glb` | three.js examples | see the three.js repository |
| Cartoon network `toon_student.onnx` | trained by us, teacher SD-Turbo, data FFHQ | research/prototype use (SD-Turbo and FFHQ licences) |
| Libraries | three.js, Vite, onnxruntime-web | MIT |
