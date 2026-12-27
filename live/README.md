# Anamnesis Live: the real-time semantic call in the browser

No GPU and no server. The main page runs the sender and the receiver in one browser tab, joined by a simulated network
link, with an ordinary VP8 video call beside them on the same link for comparison. A second page, `call.html`, runs the
same codec between two devices over a real connection.

## Run

Node.js 18 or newer, Chrome or Edge.

```powershell
cd live
npm install
npm run dev
```

Open http://localhost:5173, choose a test clip (or your webcam) and press **Start the demo**. The same button becomes
**Stop the demo**, which turns off the camera, microphone and both streams.

On Windows, double-clicking `start.bat` in the main folder does all of this.

Tests: `npm test` (80 tests).

## Call between two devices

1. Press **Try a live call** (`/call.html`) and press **Start a meeting**. Send the link to one person.
2. They open the link and press **Join the call**. While the app runs on `localhost`, a link only opens on the same
   computer: on a second computer, run the app there too and paste the link into **Paste a meeting link**.

Without internet, on one Wi-Fi or phone hotspot: **Swap codes by hand** connects the two devices with an invite code
and a reply code sent in any chat.

Each side sends one picture (or 15 bytes for the 3D character), then motion packets of about 2 to 4 kb/s. A new picture
is used only after the other side confirms it.

**The internet lever** starts at Strong: an ordinary video call (VP8, up to 700 kb/s). The photo and the motion travel beside it, so
the drawn face is ready. Pull the lever down and both directions are really limited: video stops and the drawn face takes over.
This also happens by itself when no video arrives for 1.2 s; after 3.5 s the sender stops trying for 15 s. **Show ordinary video on this link**
puts a VP8 call under the same limit beside the drawn face. Data rates are shown only when the lever is down. With the blur or
a cartoon on, ordinary video is never sent.

**Share a slide** takes a window or picture files. Each slide leaves once, first small, then sharp (up to 1,280 pixels wide), and
again only when it has changed and stands still. Key photos and motion go first. In two test calls at 100 kb/s the small version was
visible after 0.8 and 1.3 s, the sharp one after 4.2 and 6.6 s.

If the picture needs longer than 1.5 s, a drawn character moves in the caller's place until it arrives. Motion packets the
other side reports as lost are repaired with the current values.

| | |
|---|---|
| Connection | WebRTC data channels, encrypted, straight between the browsers |
| Meeting links | the part after `#` holds a 128-bit secret that browsers never send to a website. Two public message services (EMQX, HiveMQ) pass on the introduction, sealed with AES-256-GCM under a key made from that secret; either one is enough. They see each device's address, not what is said |
| Different networks | meeting links ask a public Google server for the device's address; if a network blocks the direct way, after 9 s the call goes through an encrypted relay (`relay.js`): drawn face, voice and slides, no ordinary video. Measured between this laptop and a cloud computer: 0.3 to 1.6 s of delay, 82 to 88 % match, about 45 to 55 kb/s in all with voice and packaging |
| Internet headers | shown separately: at about 11 packets a second they add about 8 to 10 kb/s to the codec data |
| Safety code | 30 digits from both devices' encryption keys. Read them aloud: the same digits mean nobody sits in between |
| Voice | the browser's Opus at up to 16 kb/s, off until switched on; our own voice codec runs only in the offline pipeline |
| Privacy | in the cartoon modes the camera picture is never sent; with blur on, neither the key photo nor the face samples show the room; the codes contain network addresses, so share them only with the other caller |
| Truth meter | a second receiver on the sender's device gets the same bytes that leave for the other side. About every 4 s it draws one face, and the face tracker, which has no part in drawing, compares 478 points with the camera frame. 100 % is every point in place; 0 % is a mean error of a tenth of the eye distance. A sideways shift of the whole face is shown separately. On the talking clip (17 checks in one call): 89 % on average with the realistic face, 84 % at 8 kb/s with 20 % loss; 80 % with the bent photo in a shorter call. The key photo alone, never moving, gets about 60 to 75 %. It checks the drawing, not who sits at the camera, and a changed program could report a false score. It runs on the device and is off for cartoons |
| Not sure | with fewer than three checks, or when the last five differ by more than 40 points, the truth meter says "not sure yet" instead of a number |
| Realistic face | where the device can run them, two networks trained by us replace the bent photo: one reads the motion from the camera, one draws the face at 512 × 512. On one laptop doing both ends: 4 to 6 pictures/s, 0.5 to 0.8 s from camera to screen, about 3 kb/s. The networks are published encrypted (AES-128-GCM, `scripts/lock-models.mjs`): only our website's build gets the key, from a repository secret, mixed with the site's address. A copy of the repository uses the bent photo. Encryption stops copying from the repository; an expert could still take the networks out of the running page. `call.html?mesh` turns it off |
| No standing still | between two drawn faces the last picture is bent to follow the newest motion numbers (`carry.js`): longest standstill 0.64 s at every lever position, both ends on one laptop. Under four faces in 4 s, the bent photo takes over for a while |
| Hand-held phones | the square that is read goes along with the face, so a shaking hand does not move the drawn head (`follow.js`). The truth meter compares after the same correction: it judges expression and head angle, not the place in the picture |
| Head turns | the drawn head follows up to about 9° from the photo, then less and less, 17° at most; beyond that one photo is not enough and the picture would smear. After 2.5 s turned away a new photo is taken, on links of 30 kb/s or more |
| First visit | the networks load while the page is open, not in the call; a guest waits for them in the lobby, 20 s at most |
| Dropped connection | the call goes on through the relay, within 3 s in our test. Calls started with codes swapped by hand cannot do this |
| Phones | the networks run in their own threads, so the page keeps answering; upright pictures are shown whole. Tested on an emulated phone with a processor four times slower than the laptop's |
| Detail code | an experiment, on with `call.html?detail`: two bytes up to five times a second describe what the motion numbers cannot, such as teeth and creases. It is closer to the camera on public studio video, but softer around the mouth on our own webcam clip, so it is off by default (report, section 6.8) |
| Try a fault | three buttons under Details break the call on purpose. Measured in test calls: link cut for 3 s, 31 messages lost, match 85 % before and after; 6,960 random messages, all refused; checked face frozen, the truth meter fell from 84 % to 64 %, said "not sure yet", and recovered to 90 % |
| Last minute | **Details** draws the data sent, the limit of the link and the match score over the last minute |
| Hostile callers | `attack.test.js` sends about 460,000 random, damaged and crafted messages at every input of the call. All are refused or shown as an ordinary face; none crashes it or fills the memory |
| Tested | between two separate pages on one computer, with recorded clips as cameras; one call between a laptop and a real phone |

## Shrink a talking video

`/shrink.html` plays a video once through the call's own sender and writes what it would send into a `.story` file: the key photo, the
motion packets, and the voice as Opus at 8 kb/s. The call's receiver plays the file again, beside the original. Nothing is uploaded.
One person facing the camera, up to 10 minutes; anything else is refused with an explanation. The format is described at the top of
`src/codec/storyFile.js`; damaged files are rejected by a checksum. The offline pipeline in `genai/` is smaller and sharper.

`ANAMNESIS_BASE=/some/folder/ npm run build` builds the app for a site where it does not sit at the root.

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
| 3D cartoon avatar | 14 bytes about the look + about 2 kb/s of expressions (2.2 kb/s average over 24 s of speech) | a painted film-style character, chosen and recoloured from skin, hair, top, beard and a male/female estimate; the estimate is local, never stored, and **Avatar look** overrides it |
| 3D head | motion only | full privacy |

**Blur background** blurs the room before encoding, for both calls (key photo 20–41 % smaller; see
`genai/blur_bench.py`). The app takes a new key photo by itself after a big move, and sends the part of the room the
caller uncovers once, in spare bandwidth.

Recorded panels further down: the blind "which one is real?" test, the voice listening test (Original, Anamnesis
2.2 kb/s, Opus 6 kb/s), the GenAI decoder side by side with AV1, and the semantic ladder. The same videos are
in [`demo/`](../demo/README.md).

**A video message in one QR code**: type a message, pick a mood, and the code itself carries the character's look, the
mood and the words. For a phone to open it, start the page with `npm run share` and use the same Wi-Fi.

**Inside the file**: opens the real `talk.anam`, searches its words and expression events, and checks its signature;
"Change one bit of the voice" shows a forged file being rejected.

**Viewer test** for a group: open `/viewer-test.html` on this computer. It takes one person about five minutes, asks
for no name, shows no answers before the end, and saves complete tests in the browser. "Download results" gives one file
with averages per person and 95 % ranges.

**Prediction setting**: `tools/predictorBench.js` replays recorded face motion through the real encoder and decoder. On
two clips, at 1 and 2 kb/s, a 30 ms prediction window gave a lower error than the earlier 140 ms in 11 of 12 comparisons
(4 to 10 % lower at 40 % packet loss) and 0.01 higher in one (`results/codec_v2/live_predictor.json`). `compareRepair` in the same file measures the repair of lost
packets (`results/codec_v2/live_loss_repair.json`).

## Demo moves

0. **Break the network (30 s)**: one button runs weak, village and nearly dead links in turn, beside the ordinary call.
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
