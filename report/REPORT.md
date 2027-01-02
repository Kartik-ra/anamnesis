# Anamnesis: a semantic codec for talking-person video

![Event, track, problem statement, team and members](event_banner.png)

> *"You are not trying to reproduce the original video. You are trying to reproduce the experience."* (problem statement, section 22)

**In one line:** a 40-second talking clip that a phone records at about 18 Mb/s becomes a file of **23.9 kB
(4.7 kb/s, about 3,880× smaller)**. Our first version needed 40.9 kB (8.0 kb/s) for the same measured picture quality
(section 11.6); the benchmark sections say which version they used. The file holds photos, motion numbers, voice tokens, words and events.
A generative decoder that sees only that file rebuilds the person, their face movements and their voice.

---

## 1. Problem definition and motivation

**Problem.** A video call sends pixels: every frame, every hair, every patch of wall. Even modern codecs (H.264, VP8, AV1)
need about 300–700 kb/s for a watchable face. Below about 30 kb/s they freeze or turn into blocks. Yet much of the
world's mobile time is spent on links that cannot hold that: rural 2G/EDGE, crowded cells, trains, disaster zones, and
satellite messaging at a few kb/s.

**Observation.** In a conversation, the viewer cares about **who** is speaking, **what** they say, **how** they say it
(tone and expression) and **when** things happen (nods, glances, turns). Almost none of that is in the pixels that
change from frame to frame. It sits in a few dozen numbers.

**Goal.** Send the meaning and let the receiver regenerate the experience:

| Kept (sent) | Discarded (regenerated or dropped) |
|---|---|
| Identity: one to three key photos for a whole clip | Every other frame's pixels |
| Head pose, position, scale, 63 expression values per frame | Hair strands, wall texture, camera noise |
| Voice as neural codec tokens (timbre, prosody, words) | The waveform itself |
| Transcript with word times; events (nods, glances, turns) | n/a: these are extra, for search and captions |

**Scope.** As the problem statement allows (section 9), we pick one constrained domain: **one person talking to a
camera** (calls, interviews, video messages, lectures). It is the most common video on phones and the one where a weak
link hurts most.

**Two decoders, one representation.** The same idea runs in two places:

1. **Anamnesis Live** (`live/`): a call in the browser at about 2 to 7 kb/s, between two devices, on a laptop without a
   graphics card. The face is drawn by a network we trained (section 6.8) or from real face samples bent by the motion stream, or, for privacy, as a cartoon character chosen and coloured from 14 bytes
   measured from the caller's face (section 6.4) or a 3D head.
2. **Anamnesis GenAI** (`genai/`): the photoreal generative codec described in most of this report. It runs offline on
   our laptop; running this large generator live needs an RTX 3060-class GPU (a free T4 reaches 7.9 frames/s, section 12.3). Its file can be
   decoded at three rungs, from everything down to the words alone (section 6.1).

## 2. Related concepts and existing approaches

| Area | Work | What we take, and what we do differently |
|---|---|---|
| Pixel codecs | H.264, VP8, AV1 (AOMedia, 2018) | Baseline. We use AV1 still-picture coding for key photos (4.9 kB at 41 dB vs JPEG 25.8 kB). |
| Model-based coding | MPEG-4 Part 2 Face Animation Parameters (ISO/IEC 14496-2, 1999) | The same idea 25 years ago: send face parameters, not pixels. It failed for lack of a renderer that looked real. Neural generators now fill that gap. |
| Neural talking-head codecs | Wang, Mallya, Liu, *One-shot free-view neural talking-head synthesis for video conferencing*, CVPR 2021 (basis of NVIDIA Maxine) | Same family. Ours is open (MIT models), its representation is readable, it has a verifier that sends a new key photo on drift, and it includes voice. |
| Portrait animation | Guo et al., *LivePortrait*, 2024 | Our generator: implicit 3D keypoints, warping, SPADE decoder. Used as ONNX, unmodified apart from an operator rewrite. |
| Neural speech codecs | SoundStream (2021), EnCodec (2022), **Mimi** (Kyutai, *Moshi*, 2024) | Voice layer. Mimi's first codebook is distilled from WavLM, so it is semantic. The rest add timbre. |
| Speech recognition | Whisper (Radford et al., 2022) | Transcript layer, with word timestamps. |
| Analysis by synthesis | CELP speech coding (Schroeder and Atal, 1985) | **Aletheia**: the encoder runs the decoder and only sends what the decoder would get wrong. CELP does this for speech; we do it for key-photo choice. |
| Companding | ITU-T G.711 μ-law (1972) | Analysed for expression values in section 11 (future work, section 14). |
| Facial action coding | FACS (Ekman and Friesen, 1978) | The live codec writes the face as expression units. |
| Optical flow | DIS flow (Kroeger et al., ECCV 2016) | Morph between key photos without ghosting (section 7). |
| Semantic communication | Shannon and Weaver's three levels (1949) | Level B, "does the meaning arrive?", is what we evaluate, not level A (bits). |
| Generative face video coding (GFVC) | FOMM, FV2V, CFTE, DAC; JVET ad-hoc group on GFVC and its SEI message (Chen et al., arXiv 2311.02649, 2410.15105; survey 2506.07369) | The closest family, now being standardised. Its benchmarks work below ~10 kb/s and beat VVC there, but are **video only** and one fixed mode. Our numbers include the voice, and one file decodes at several levels (section 6.1). We score our public benchmark (section 10.4) with the same measures (LPIPS, DISTS). |
| Text-driven video calls | **Txt2Vid** (Tandon et al., Stanford, arXiv 2106.14014, 2021; patented) | Sends only the transcript (~100 b/s); a cloned voice and a lip-sync model rebuild the call; 242 viewers rated it equal in experience. **This is our words rung, five years earlier.** We add the levels above it (the real person's voice, then their real motion) in the same file, with fallback between them, and safety locks on the clone. |
| Audio-visual generative codecs | AVCC (arXiv 2512.15262, Dec 2025); audio-visual talking-head codec (ICMR 2025, arXiv 2506.13419) | Joint coding of voice and face with a large diffusion model, 8–22 % fewer bits than VVC. Confirms that voice and face share information; our ladder uses the same fact with off-the-shelf parts, and a light learned version is future work. |
| Neural upsampling for calls | Gemino (MIT + Microsoft, NSDI 2024) | Works from ~15 kb/s up and survives big motions; points out that keypoint codecs fail with occlusions. Our **repair layer** (section 6.2) answers exactly that failure, sending pixels only where the generator cannot draw. |
| Diffusion-based video codecs | ReGenVC (arXiv 2607.28144, July 2026) | A key frame and pose keypoints, decoded by a distilled video diffusion model. About 26 kB for 77 frames of video, near 65 kb/s by our arithmetic (a short clip, so the first frame weighs heavily), at 24 frames/s on **eight GPUs**. Sharper pictures from a far heavier decoder. |
| Scalable generative coding | Pleno-Generation (arXiv 2502.17085) | Extends GFVC from <10 kb/s up to 10–50 kb/s with "bandwidth intelligence". Our ladder goes the other way, down to words only. |
| Learned discrete tokens | SoundStream / Mimi residual vector quantisation | We apply the same idea to facial motion: **face tokens** (section 6.3), trained by us on public data. |

**Where Anamnesis sits.** Each work above covers one point or one band of the range. Anamnesis covers the whole range in
one file, from words alone (0.18 kb/s after one-time items) through the real voice (3.6 kb/s) to the real motion (4.7 kb/s).
Every level is decoded from the same file (the level is chosen by hand today). It has a repair layer for what the generator cannot draw, and adds a learned token layer, a
public benchmark and safeguards against misuse of the cloned voice.

### 2.1 Is there a better face generator now?

We looked again on 25 December 2026. A generator for a codec has to do more than draw well: it must be driven by a few
numbers per frame, rebuild the caller from one picture, and be cheap to run.

| Generator | Picture quality (published) | Numbers per frame | Speed (published) | For this codec |
|---|---|---|---|---|
| **LivePortrait** (2024), ours | LPIPS 0.137, SSIM 0.821, identity 0.723 | **69** | 12.8 ms on an RTX 4090 | in use; MIT |
| PersonaLive (CVPR 2026) | LPIPS **0.129**, SSIM 0.807, identity 0.698 | 512 for the expression, plus 3D keypoints | 15.8 frames/s on an H100 | slightly closer picture, weaker identity, a larger signal and a much larger GPU; its authors say research use only |
| PerformRecast (CVPR 2026) | LPIPS 0.159 against 0.165 for LivePortrait, on its own test | keypoints like ours | not given | made to edit an existing video, frame by frame; a codec has only the key photo |
| ReGenVC (2026) | no shared test | pose keypoints | 24 frames/s on eight GPUs | too heavy for a call |
| LeapTalk (2026) | driven by sound only | none | up to 200 frames/s (Lite) | a candidate for the voice rung, where Ditto works today; it would not follow the real expression |

The first two rows come from one table (PersonaLive, arXiv 2512.11253: self-reenactment for LPIPS and SSIM,
cross-reenactment for identity). The other figures come from each paper or project page; we have not run these models
ourselves. **We keep LivePortrait**: the gain on offer is about 0.01 LPIPS, and the price is several times more data per
frame or a data-centre GPU. The `.anam` file names its decoder, so a better generator can replace it later.

## 3. System architecture

```
                         SENDER (Mneme, the encoder)                           RECEIVER (Eikon, the decoder)
 camera clip ──► face crop ──► LivePortrait motion extractor ──► 69 numbers/frame ─┐
            │                                                                       │
            ├──► Aletheia: renders 1 frame in 10 with the decoder,  ──► key photos ─┤      .anam file
            │    compares with the camera, sends a new photo on drift    (AV1 still)├──►  (only this    ──► LivePortrait generator ──► frames ─┐
            │                                                                       │     crosses the      + optical-flow morph                  ├─► mp4 with
            ├──► Mimi neural codec ──────────────────────────────► voice tokens ────┤     link)          ──► Mimi decoder ──────────► voice ───┤   captions
            ├──► Whisper (gated by a voice detector) ──────────────► words + times ──┤                    ──► subtitle track ──────────────────┘
            └──► event finder (pose + words) ──────────────────────► events ────────┘
```

- **Mneme (encoder)**: `extract.py`, `audio.py`, `aletheia.py`, `encode.py`.
- **Aletheia (verifier)**: `aletheia.py`. It is the decoder running inside the encoder.
- **Eikon (decoder)**: `decode.py`. It opens only the `.anam` file and the public model weights.
- **The representation is readable on its own**: `python anam.py inspect clip.anam` (section 4).
- **The same motion representation feeds two different reconstruction methods** (problem statement, section 20, last
  question): the photoreal generator here, and the browser's mesh and 3D-avatar renderers in `live/`.

### 3.1 Where the generative AI is

A semantic codec is GenAI by construction: the receiver never gets the pixels or the waveform, so a generative model
must create them from a description. Every model below runs on the receiver except the encoder-side ones (marked).

| What is generated | Model | From what (sent) | Ours or off the shelf |
|---|---|---|---|
| Every video frame | LivePortrait (warping + SPADE decoder) | one key photo + 69 motion numbers per frame | off the shelf, ONNX, operator rewrite |
| The voice waveform | Mimi neural codec decoder | 16 codebooks of speech tokens (2.2 kb/s) | off the shelf |
| Motion when only voice arrives | Ditto (audio → face motion diffusion) | the voice | off the shelf |
| The voice when only words arrive | Chatterbox (zero-shot voice clone, watermarked) | transcript + one 8 s voice sample | off the shelf, our safety locks |
| The realistic face in a live call | two networks of 5.0 M and 5.5 M parameters (section 6.8) | one key photo + 69 motion numbers per frame | **trained by us** on public data; the drawer learned by copying LivePortrait |
| A learned vocabulary of facial motion | **face tokens**: residual-VQ tokenizer + causal transformer prior | 8 tokens × 10 bits per 160 ms | **trained by us** on public data (RAVDESS, actors 1–20) |
| Lost packets (tested) | the same transformer prior predicts the missing tokens | past tokens | **trained by us**; lost to holding the last frame (section 6.3) |
| Encoder side: what to send | Whisper (words), MediaPipe (hands), Aletheia (analysis by synthesis) | the camera | off the shelf + our control logic |

**What an "AI track" version would lack.** A classifier or detector only labels what it sees. Here the AI *makes*
the media the viewer watches and hears, and the bit rate is set by how little it needs to be told.

## 4. Semantic representation design

A `.anam` file is a magic number and version, then chunks of `tag (4 bytes) · length (4 bytes) · payload`. This section
describes version 1, which every video in `demo/` was made from. Version 2 keeps the same layers and stores them in
fewer bytes (section 11.6).

| Chunk | Meaning | Encoding | Typical rate |
|---|---|---|---|
| `META` | Frame rate, frame count, key-photo times, codec names, quantiser ranges, decoder names | JSON | ~0.4 kB once |
| `PHOT` | Who and where: 1–3 key photos | AV1 still picture, 512×512, CRF 28 | 4–9 kB each |
| `MOTN` | How the face moves: per frame, pitch/yaw/roll, x/y, scale, 63 expression offsets | 8-bit quantiser, dead band, changed channels only, DTX, refresh every 3 s, lzma | 2–5 kb/s |
| `VOIC` | What is said and how it sounds | Mimi tokens, 11 bits each, 12.5 frames/s × 16 codebooks (4–32 possible) | 2.2 kb/s (0.55–4.4) |
| `WORD` | The words with start and end times | Whisper output, zlib JSON | ~0.1 kb/s |
| `EVNT` | "looks left 15.0–15.9 s", "raises eyebrows", "smiles", "nods", "says: …" | Derived from motion, face blendshapes and words, zlib JSON | ~0.1 kb/s |

**Motion packet** (`anam.py`): a 4-byte header `[gap since last packet][kind][sequence][count]`, then either all 69
values (kind 0, refresh), (channel, value) pairs (kind 1), or a 9-byte bitmask plus values (kind 2), whichever is
smaller. A channel is re-sent only if it moved by at least the dead band (1 step for pose and position, 2 for
expression). If nothing moved, nothing is sent (DTX).

**Inspecting a file** (real output for test clip 2):

```
runs/me2/clip.anam: 17,199 bytes for 32.0 s  ->  4.30 kb/s including the photo
  PHOT    8,844 B   2.21 kb/s
  MOTN    7,852 B   1.96 kb/s
  EVNT       82 B   0.02 kb/s
  key photos at 0.0 s (8,835 B)
  EVNT
     17.56- 18.08 s  looks right
     21.76- 23.08 s  looks right
     24.16- 25.12 s  looks left
```

**The talking clip** (`python anam.py inspect talk.anam`, 41 s; long lines shortened here, the file itself is `live/public/demo/talk.anam`):

```text
talk.anam: 40,921 bytes for 41.0 s  ->  7.99 kb/s including the photo
  PHOT   13,059 B   2.55 kb/s
  MOTN   14,388 B   2.81 kb/s
  VOIC   11,264 B   2.20 kb/s
  WORD    1,254 B   0.24 kb/s
  EVNT      454 B   0.09 kb/s
  key photos at 0.0 s (13,050 B)
  META  {"fps": 25, "frames": 1024, "size": 512, "key_frames": [21], "photo_codec": "av1-still", "motion": {"codec": " …}
  WORD  "Hi, I am calling you from a video call that uses almost no internet at all. Right now my camera isn't sending a video, sending a…
  EVNT
      2.57-  8.55 s  says: Hi, I am calling you from a video call that uses almost no internet at all.
      9.19- 14.49 s  says: Right now my camera isn't sending a video, sending a description of me where my head is turning
     15.04- 15.92 s  looks left
     16.99- 23.87 s  says: when i smile and when i raise my eyebrows and what i'm saying on your side ai reveals my face
     19.44- 20.04 s  raises eyebrows
     24.09- 32.13 s  says: and my voice from that description the whole call fits in about 5 kilobits per second that's less than a singl…
     32.13- 39.93 s  says: weak nuji signal uh in a village or on a train we can still see each other pretty cool right bye
     38.68- 39.36 s  smiles
     39.80- 40.92 s  smiles
```

## 5. Encoder methodology (Mneme)

1. **Face crop** (`extract.py`): YuNet finds the face. A square crop about the head and shoulders is fixed for the
   clip and smoothed, then resampled to 25 fps.
2. **Motion** (`lp.py`): LivePortrait's motion extractor gives, per frame, head pitch/yaw/roll, translation, scale
   and 21 implicit 3D keypoint offsets (63 expression values).
3. **Voice** (`audio.py`): mono 24 kHz audio goes into Mimi, giving N codebooks of 11-bit tokens at 12.5 Hz. The audio
   is padded to the video's first frame (our test clip's sound starts 0.19 s after its picture).
4. **Words** (`audio.py`): an energy voice detector (−42 dB floor, 0.4 s hang) cuts silence away before Whisper,
   because Whisper invents sentences on silence. On one clip it produced "Thank you" 30 times before we added the
   detector. Speech spans less than 2 s apart are grouped into windows of up to 28 s, because Whisper pads every input
   to 30 s: transcribing 10 short spans one by one cost 10 full windows, grouping them costs 2.
   Against a hand-typed reference of the talking clip (101 words), **Whisper large-v3-turbo makes 5.0 % word errors
   and Whisper-small 7.9 %**. Turbo is the default for recorded clips; it takes 9.5 min on the laptop CPU with word
   timings, so a live call would use Whisper-small or a streaming recogniser. What still goes wrong: "rebuilds" heard
   as "reveals", and "2G" as "nuji".
5. **Key photos, Aletheia** (`aletheia.py`): see section 7. A calm clip keeps one photo; a clip with hair flips and
   hands got three.
6. **Expression events** (`expressions.py`): MediaPipe's face blendshapes give smile, raised brows, closed eyes and
   open mouth per frame; runs of at least 0.3 s become "smiles" and "raises eyebrows" events (FACS action units 12
   and 1+2).
7. **Events** (`anam.py derive_events`): runs of yaw beyond ±12° become "looks left/right", pitch dips become nods,
   expression runs from step 6 become "smiles" / "raises eyebrows", and the words become "says: …", split at
   sentence ends and pauses over 0.7 s. Back-to-back events are merged.
8. **Write** (`encode.py`): chunks are packed, and the motion bitstream is entropy-coded with lzma.

## 6. Decoder / reconstruction methodology (Eikon)

1. Read the `.anam`. For each key photo, decode the AV1 still and compute LivePortrait's appearance features and
   source keypoints once.
2. For each frame: dequantise the 69 values, hold each channel until its next update, and build driving keypoints.
   The stitching network keeps the face inside the photo's head outline, and the warping and SPADE generator paints
   the 512×512 frame.
3. When a new key photo starts, morph from the old render into the new one over 0.5 s (section 7).
4. Decode the voice tokens with Mimi, write the words as a subtitle track, and mux to H.264 + AAC + captions.

The decoder never opens the camera clip. A check mode (`decode.py --check N`) re-renders random frames and confirms
they are identical to the stored output (mean pixel difference 0.0).

### 6.1 One representation, three decoders (the semantic ladder)

The problem statement asks whether one semantic representation can support different reconstruction methods. In
Anamnesis it can, because the layers are independent and every decoder works in the same space: LivePortrait's
69-number motion space.

| Rung | Layers used | Size on the test clip | How the receiver rebuilds the face | How it rebuilds the voice |
|---|---|---|---|---|
| Everything | PHOT + MOTN + VOIC + WORD + EVNT | 4.68 kb/s | Paints the sent motion (section 6) | Mimi from voice tokens |
| Voice | PHOT + VOIC + WORD + EVNT | 3.63 kb/s | **Generates** motion from the voice with Ditto (Ant Group, Apache-2.0), a diffusion transformer that outputs LivePortrait motion from HuBERT speech features | Mimi from voice tokens |
| Words | PHOT + WORD + EVNT + one 8 s voice sample | 2.47 kb/s (0.18 after the one-time photo and sample) | Generates motion from the cloned speech with Ditto | **Clones the speaker's voice** (Chatterbox, Resemble AI, MIT) from the sample and speaks the transcript, each phrase placed and time-fitted to when it was said |

Ditto's motion is mixed with the key photo's own pose and expression (its "relative" mode), so the face stays the person
in the photo and only the movement is invented. Its generated motion has realistic statistics (head-pose spread
2.5°, 2.4°, 0.5° vs 2.1°, 5.7°, 1.3° in the real clip) but, as expected, does not match the real movement
(lip-channel correlation with the sent motion: median 0.05). The lower rungs therefore keep **who** and **what**,
and lose **how this person really moved and sounded**. This is the honest boundary of semantic compression, and it
is measured, not assumed.

**The words rung still sounds like the speaker.** The receiver gets one 8 s **voice sample** (8 s of the speaker's
Mimi tokens, 2.2 kB, sent once like the key photo) and clones the voice from it with Chatterbox, a 0.5B zero-shot
text-to-speech model. We scored three voices only on audio after the sample (10.4 s onward), so the clone is never
judged on what it heard (`genai/eval_clone.py`, raw numbers are not published because they include the speaker's words):

| Voice in the words rung | Speaker similarity (WavLM, 0.86 = same person) | Word error vs what was said | Speech/silence rhythm match |
|---|---|---|---|
| Mimi at 2.2 kb/s (the full rung, for reference) | 0.99 | 11.9 % | 100 % |
| Windows built-in voice (first version) | 0.51: a different person | 11.9 % | 74 % |
| **Cloned voice, from the 8 s sample** | **0.88: the same person** | **6.9 %** | 79 % |

Its remaining word errors are the transcript's own ("reveals" for "rebuilds", "nuji" for "2G"): the clone says the
words it is given. It runs on the laptop CPU at about 9 s per second of speech. Every cloned phrase carries
Resemble's inaudible Perth watermark: its detector reads 1.0 on the cloned track and 0.0 on the real microphone, so
synthetic speech can always be told apart, an important safeguard for a codec that can make anyone say anything
that is typed.

A rung can be chosen per call, or a receiver could fall to a lower rung when a layer stops arriving (chosen by hand today): if the motion
stream is lost, the picture keeps talking from the voice; if the voice is lost, the words still arrive.
`genai/ladder.py` renders any rung; the live app has a slider that switches rungs while the clip plays.

### 6.2 Repair layer: pixels only where the generator cannot draw (`PTCH`)

LivePortrait knows faces, not hands. In test clip 1, hands cover the face for 13.1 of 33.0 s, and
in the generated video they simply vanish: a hand detector (MediaPipe) finds hands in 56 % of the
real frames and in 1.5 % of the generated ones.

The repair layer (`genai/repair.py`, chunk `PTCH`):
1. **Sender.** MediaPipe marks the stretches with hands. For each one, only the region the hands move through is sent:
   a small AV1 video (256 px on the long side, 12.5 frames/s, 20 kb/s while hands are visible). No hands, no bits.
2. **Receiver.** It upsamples the patch and pastes only the pixels that differ from the generated frame
   (difference-gated, feathered at the edges). The sharp generated face stays and the real hands appear on top; when the
   hands cover most of the region, the whole region is real, so two heads never mix. The mask costs no bits.

| On the hand frames of test clip 1 | Generated only | With repair layer | Real camera |
|---|---|---|---|
| LPIPS to the real frame (lower is better) | 0.375 | **0.264** | 0 |
| Frames where a hand detector finds hands | 1.5 % | **37.9 %** | 56.1 % |
| Added bit rate, averaged over the clip | 0 | 10.5 kb/s | n/a |

The cost is honest: hands are on screen 40 % of this clip, so the layer adds 10.5 kb/s on average; on the
talking clip it adds nothing. Remaining flaws: at 256 px the hands are softer than the face, and fast motion shows a
pale edge where the hair moved. The decoder reproduces the repair exactly from the file (0.0 mean pixel difference).

### 6.3 Face tokens: a motion vocabulary we trained (`face_tokens.py`)

The motion stream of section 5 is 69 numbers per frame, quantised and compressed (about 2 kb/s). Speech codecs went
further by *learning* a vocabulary: Mimi and SoundStream turn audio into a few discrete tokens with residual vector
quantisation (RVQ). We did the same for faces.

- **Tokenizer.** A 1-D convolutional encoder turns 4 frames (160 ms) of LivePortrait motion into one vector, and an RVQ
  with up to 8 levels of 1,024 entries turns that into 1–8 tokens of 10 bits. A matching decoder turns tokens back into
  motion. The receiver keeps using the same LivePortrait generator.
- **Prior.** A small causal transformer predicts the next token from the past ones. It is used to price tokens (entropy
  coding) and to guess tokens of lost packets.
- **Data and training.** Public data only: RAVDESS actors 1–20 for training; actors 21–24 (240 clips, 22,735 frames,
  15.2 min) only for testing. Trained on a free Kaggle T4 (32,000 steps in all). No team recording was used.

**Results on the four unseen speakers** (motion stream only, before the key photo):

| Motion code | Bit rate | Expression correlation | Pose error (yaw, pitch, roll) |
|---|---|---|---|
| Anamnesis motion (69 numbers, section 5) | 2.09 kb/s | **0.943** | **0.09°** |
| Face tokens, 1 level | **0.06 kb/s** | 0.571 | 3.8°, 3.7°, 1.7° |
| Face tokens, 2 levels | 0.13 kb/s | 0.638 | 3.3°, 3.5°, 1.5° |
| Face tokens, 4 levels | 0.25 kb/s | 0.681 | 3.2°, 3.3°, 1.5° |
| Face tokens, 8 levels | 0.50 kb/s | 0.697 | 3.1°, 3.2°, 1.5° |

**What this shows, honestly.** Tokens cut the motion stream 8–35×, and the trained model works on people it has never
seen. But it is a **lower rung, not a replacement**: expression accuracy stops near 0.70 however many levels are sent,
so the limit is the tokenizer's size and training data (20 actors, about 1.2 h of video), not the bit budget. Rendered, the face is
still recognisably the same person (identity 0.88 vs 0.93, section 10.4). Two more findings:

- **The prior does not save bits yet.** Its measured cost is *higher* than the raw 10 bits per token (for 4 levels,
  0.56 kb/s against 0.25), so we send tokens raw. On this little data the prior overfits.
- **Packet-loss concealment lost to the simple baseline.** With 10 % and 20 % of packets dropped, guessing the
  missing tokens with the prior scored *worse* than holding the last received frame (expression correlation 0.641 vs
  0.669 at 10 %; 0.603 vs 0.656 at 20 %). The codec therefore conceals loss by holding the last frame.

Next steps that follow from this: more training data (VoxCeleb-scale), a larger tokenizer, and training the prior on
token *sequences* from many speakers before using it for concealment.

**Face tokens v2 (`kaggle/face_tokens_v2/`).** v1's weak spots were expressions and head angle, so v2 sent
head pose through our classic codec, coded expressions relative to the key photo, and used a bigger model (40,000
steps, 4.5 h on a Kaggle T4, same 20 training and 4 unseen test speakers). Results (`results/training/face_tokens_v2_eval.json`):

| | Motion kb/s | Head angle error | Expression correlation |
|---|---|---|---|
| Hand-made codec (in use) | 2.09 | 0.09° | 0.94 |
| Face tokens v1 | 0.12–0.5 | about 3° | 0.68 |
| Face tokens v2, 1–8 tokens | 0.95–1.32 (pose 0.86 + tokens) | 0.09° | 0.45–0.48 |

Head angle is fixed, but expressions got **worse** than v1, and they stay flat whether 1 or 8 tokens are sent, while
the training error fell almost to zero. We later found the cause: the training loader skipped every clip
shorter than its 128-frame window, and only 4 of the 2,760 RAVDESS speech clips we extracted are that long, so v2 memorised a handful
of clips. The loader is fixed (64-frame windows, and it now prints how many clips it uses). v2 is not used; v3 below replaces it.

**Face tokens v3 (`genai/face_tokens_v3.py`, notebooks in `kaggle/codec_v2/`).** v3 replaces the learned codebooks
with residual finite scalar quantisation and trains on four times the data: 4,748 clips, 4.94 h, from RAVDESS, HDTF and
CelebV-HQ. On three RAVDESS actors kept out of training, expression correlation is 0.885 at 8 levels and 0.786 at 4
(`results/training/face_tokens_v3_eval.json`). Two cautions: the best checkpoint was chosen on those same three
actors, and v1 and v2 were scored on other speakers with clips joined together, so the versions are not directly
comparable. Rendered on our own clip, which no version was trained on (expression correlation re-read from the
painted face), tokens reach 0.94 at 8 levels and 0.89 at 4, against 0.98 for the normal motion layer
(section 11.6). v3 is therefore an option for very thin links (`encode.py --tokens 4`), not the default.

**A stricter test, with people kept apart (`kaggle/codec_v2/face_job.py`).** To remove the first caution we trained the
same design again with every person or source video in only one group: 242 to train (3.76 h), 28 to choose the checkpoint,
and 49 for one final test. The test scored 371 clips, studio and real-world video together
(`results/training/face_tokens_held_out_people.json`). Rates are real arithmetic-coded bytes, without head pose:

| 49 unseen people or videos | Rate | Expression corr. ↑ | Lip corr. ↑ | Expression corr.: RAVDESS / HDTF / CelebV-HQ |
|---|---|---|---|---|
| **8 levels** | 0.41 kb/s | **0.872** | **0.947** | 0.891 / 0.882 / 0.810 |
| 4 levels | 0.21 kb/s | 0.772 | 0.894 | 0.790 / 0.792 / 0.690 |
| Bigger network, 8 levels | 0.42 kb/s | 0.821 | 0.936 | 0.836 / 0.843 / 0.744 |

So the earlier score holds up on people the model has never met, and real-world video is harder than studio video. A
trained entropy model saves about 14 to 17 % of the raw token bits here. The bigger network (wider, longer memory, more
augmentation, nearly twice the training time) was worse at every size from 2 levels up, so we dropped it.

**The codec keeps the first v3 weights.** The retrained ones saw a quarter fewer hours of training video, and on our own
talking clip, which neither saw, they do worse once painted: expression correlation 0.75 against 0.94 at 8 levels and 0.76
against 0.89 at 4, identity 0.79 against 0.85 at 8 levels (`results/codec_v2/face_tokens_old_vs_retrained.json`). The table above therefore
measures how the design does on strangers, not the exact weights we ship, and results on a single person can move a lot.

### 6.4 Live app: a painted 3D character from 14 bytes (`live/src/render/film.js`)

For callers who do not want their face sent at all, the live app shows a 3D cartoon character in an animated-film
style instead. No picture of the caller is sent:

1. **On the sender, once per call**, from one still, frontal frame: skin, hair, eye and top colours (after a
   grey-world white balance, so room light cannot give green skin), hair length, a beard measure, the face's
   width-to-height ratio, and a **male/female look estimate** from a small age/gender network (face-api, MIT licence,
   420 kB, run in the browser) nudged by beard and hair length.
2. These are packed into **14 bytes** (`live/src/capture/faceLook.js`): four RGB colours, one byte of flags, one byte of face
   shape. They are sent three times for safety (42 bytes per call), then never again.
3. **The receiver picks a character and recolours it.** Our first version sculpted a head from simple shapes in the
   browser and looked like a clay toy. The new characters were drawn once, from text prompts only, by an open image
   model on a free cloud GPU (`kaggle/avatar_characters`); no photo of a real person was used. The same LivePortrait
   generator that decodes our video then painted each of them with 20 mouths (five openings, with neutral, half smile,
   smile and rounded lips), four blinks, four gaze directions and two brow positions. The browser chooses the
   character nearest to the 14 bytes and shifts its hair, skin and clothes towards the caller's colours.
4. **Animation costs one textured mesh.** The 51 expression values and the head pose that drive the photoreal head also
   drive the character: the shader blends the painted mouths and eyes, and the head turns by moving a depth grid. The
   expensive generation was done once, offline, so the live part needs no neural network on the receiver.
5. **Making it act.** With the raw expression values the character hardly spoke: the tracker's jaw score stays near
   zero in normal speech, because the lips part while the jaw barely drops. Two changes fixed it without a new field in
   the stream. The sender measures the lip gap from the tracked points and sends the larger of the two values in the jaw
   channel, and the receiver scales the mouth to the widest opening it has seen from this speaker, as animators
   exaggerate for the screen.

Measured on the 41 s talking clip in the browser: 2.2 kb/s on average over 24 s (1.4 to 2.9).

The picture used for the measurement never leaves the sender, and the estimate is never stored. It is shown with its
confidence, and the receiver's menu overrides it. Honest limits: it is a character chosen from a small cast, not a
likeness; turns are eased off beyond about 25 degrees, because a painted front view cannot show the side of the head;
and both eyes blink together.

### 6.5 Film-style cartoon: an image model repaints the key photo (`genai/toon.py`, `genai/toon_video.py`)

The character of 6.4 comes from a small cast, so it is never a portrait of the caller. For that we
use generative AI in a way that fits the codec without changing it: **the cartoon replaces the key photo, and
nothing else changes.**

1. **On the sender, once per call**, the person is cut out of the key photo (MediaPipe selfie segmenter) and put on a
   plain backdrop, then a local image model (SD-Turbo, image-to-image, 4 steps, strength 0.62, on the laptop CPU)
   repaints it as a 3D animated-film character. A few words from the measured look (male/female, beard) go into the
   prompt. Strength 0.62 keeps the face's layout, so eyes, nose and mouth stay roughly where they were.
2. **Only the cartoon is sent** (about 15 kB, once); the real photo never leaves the sender.
3. **Motion is unchanged.** Offline, LivePortrait animates the cartoon with the same motion numbers the `.anam` file
   carries for the real face, applied relative to the real key frame (a cartoon face has its own rest shape). In the
   live app, the receiver finds the cartoon's own face points in the picture it received (no extra bytes) and builds
   its mesh on them. The stream already carries head pose plus how far each key point moved from its rest place, in
   eye-distance units, so the same numbers move the cartoon's bigger eyes and smaller mouth from their own places.
   (A first version kept the real face's mesh and only took the texture from the cartoon; the nose and mouth were
   stretched.)

| | Offline (LivePortrait) | Live app (browser mesh) |
|---|---|---|
| Making the cartoon | about 60 s once, on the laptop CPU | 9–11 s once, at call start (2 steps, tiny TAESD decoder) |
| Animating | 2.8 s per frame (not real time) | real time |
| Expressions | full: lips, jaw, blinks, brows, head | lips, jaw, brows, head; teeth are approximate |
| Bit rate after the picture | same as the real-face mode | 1.3–2.5 kb/s measured |

The live helper uses SD-Turbo with a tiny picture decoder (TAESD, 10 MB): one cartoon in about 9 s instead of
35 s with the full decoder, with almost the same look. If the ideal first picture (still, facing the camera, mouth
closed) does not come, the app accepts a looser one after 3 s and any face after 6 s, and the receiver shows
"making your cartoon" with a timer instead of a black screen.

Honest limits: the image model needs a 2.6 GB download and about 3 GB of memory on the sender, and its result varies
with the random seed; the hair and clothes are repainted, so they are the model's idea of the caller, not an exact
copy. The model is SD-Turbo (Stability AI Community Licence: fine for research and a prototype, not free for
large-scale commercial use).

**The trained cartoon network (`kaggle/toon_student/`, `live/src/render/toonNet.js`).** To drop the 9 s wait
and the helper window, we distilled SD-Turbo into a small network of our own. SD-Turbo cartoonised 10,000 public
faces (FFHQ, 256 px) on a Kaggle T4; a 4.4 M-parameter U-Net then learned to copy it in one pass (L1 + LPIPS, inputs
degraded like webcam frames, 120 min). On 300 held-out faces its cartoons look very close to SD-Turbo's
(`results/training/cartoon_network_student_vs_teacher.jpg`), and open mouths, smiles with teeth and head turns survive.
It runs in the browser with onnxruntime-web on the laptop's graphics chip (WebGPU): the whole cartoon of the key
photo takes about 2.6 s including warm-up, against 9 s plus a Python helper before; 165 ms per 256 px frame on the
CPU. Live test on the talking clip: cartoon on the receiver after the first picture (25 kB), then 1.2–3.9 kb/s,
following the caller's mouth and smile. The helper stays as a fallback when the network file is missing.

What did not work: we planned to restyle every face sample too, so the receiver would learn cartoon mouths. It does
arrive, but each frame's cartoon differs a little (hair, shading), so pasted samples left visible seams. Cartoon
calls therefore send only the cartoon key photo and the motion. Limits of the student itself: it smooths beards away
and tends to give blue eyes, both habits of the teacher on this prompt.

### 6.6 Live call: when the caller moves away from the key photo

In the live call a caller who leans or sits back far from where the key photo was taken showed two faults: the part
of the room they had hidden appeared as an invented, smeared patch (brown and skin-coloured), and the warped face
looked wrong. Two fixes, both borrowed from video coding:

1. **Uncovered background** (like the long-term reference frames of H.264/H.265). The sender keeps a 64×48 map of
   which parts of the room the receiver has really seen. About every 0.7 s it segments the current frame; room that
   is visible now but was hidden in the key photo is cut out, JPEG-coded and sent **once**, in spare bandwidth, with a
   bit mask of its cells. The receiver paints it into its background. On our test clips: one or two pieces of
   3–6 kB each, then nothing. The invented fill is also grown further from the person's edge, so less skin colour
   leaks into it.
2. **Live Aletheia.** If the head stays far from its key-photo position (more than half an eye-distance sideways,
   0.45 up or down, or 20 % nearer or further) for 1.5 s, a new key photo is taken automatically the next time the
   caller is still, facing the camera and not talking, at most once every 8 s (15–30 kB each). With lowered limits
   it fired twice on a test clip; at the normal limits our calm test clips never moved far enough to need it.

These run only for the real-face view. The cartoon view keeps its own plain backdrop.

### 6.7 What a description can do that pixels cannot

Three features in the live app exist only because the file holds meaning instead of pictures.

- **A video message inside one QR code** (`live/src/message/`). The 14 look bytes, a mood, a language and the
  compressed text make a complete video message. The default message, face included, is under 150 bytes; the QR
  encoder is our own (ISO/IEC 18004, byte mode) and codes with 10 to 1,200 characters were read back exactly by
  OpenCV's reader. A phone opens the code and the character speaks the words with the phone's own voice, never a copy
  of the sender's.
- **Search and proof** (`live/src/codec/anamFile.js`). The page opens the real `.anam` file, finds any word or
  expression event in it ("video", "smiles") without decoding a frame (0.5 ms for our 41 s clip), and checks its
  Ed25519 signature. A button flips one bit of the voice and repairs the ordinary checksum, as a forger would; the
  signature still rejects the file.
- **Break the network.** One button takes the live link through 30 seconds of weak, village and nearly dead conditions
  (down to about 5 kb/s with a third of the packets lost) next to an ordinary VP8 call on the same link.

### 6.8 The realistic face in a live call: our own networks (`kaggle/realtime/`, `live/src/render/faceNet.js`)

LivePortrait's generator is 421 MB and takes 2.7 s per frame on our laptop, so a live call cannot use it. We trained smaller
networks that run in the browser on ordinary laptop graphics:

- **The drawer** (5.0 M parameters, 15 MB) paints 512 × 512 pictures from the key photo and the motion. It learned by copying
  LivePortrait on public HDTF video: 142,554 steps, 20.0 hours on two T4 GPUs, in two sessions.
- **The motion reader** (5.5 M parameters, 22 MB) reads the 69 numbers from the camera. LivePortrait's own reader is 113 MB.
- **The detail code** (8.0 hours, 52,881 steps) is an experiment: a third network at the sender describes in 2 bytes what the motion
  numbers cannot, such as teeth and creases. This stage learned from real camera frames, not from LivePortrait.

**On 600 pictures of people never seen in training** (`results/training/live_face_*.json`). The two stages were scored on different sets of
600 pictures, so compare each only with the LivePortrait column beside it:

| | LPIPS ↓ | LivePortrait, same pictures | Still photo, same pictures |
|---|---|---|---|
| **Live drawer** | 0.0919 | 0.0876 | 0.1178 |
| Detail stage, 2 bytes per picture | **0.0765** | 0.0840 | 0.1126 |
| Detail stage, mouth only | **0.0742** | 0.0909 | 0.1861 |

More bytes did not help (4 and 6 bytes: 0.0764). The motion reader is within 0.83° in head angle, with a lip correlation of 0.84.

**On our own webcam the detail code lost.** We drew 30 evenly spaced moments of our talking clip, which no network had seen.
This test ran offline, with LivePortrait's motion reader, so it judges the drawing alone:

| Our webcam clip | LPIPS ↓ | LPIPS, mouth ↓ | PSNR ↑ |
|---|---|---|---|
| Still photo | 0.239 | 0.362 | 16.5 dB |
| **Live drawer (in use)** | **0.193** | **0.182** | 17.9 dB |
| With the detail code | 0.195 | 0.215 | 18.8 dB |

The detail stage is closer in plain pixel error but softer, and it often loses the teeth; the drawer had the better mouth in 80 % of the
moments. HDTF is well-lit studio-like video, a webcam is not, and that is the likely reason. So the live call uses the drawer, and the detail code stays an option
(`call.html?detail`).

![Top: our camera. Bottom: the live drawer, at five evenly spaced moments](../demo/screens/live_face_camera_ours.jpg)

**A lighter drawer was not good enough.** To cut the delay we trained one with 1.6 M parameters (6.4 MB instead of 15 MB) for 5.5 hours. On its own 600
pictures of unseen people it scored LPIPS 0.1033, against 0.0932 for the drawer in use and 0.0876 for LivePortrait; the mouth was
0.119 against 0.100. Its plain pixel error was lower (26.6 against 25.5 dB PSNR), so its pictures are smoother but less sharp. The detail code did not
rescue it (0.1037). We kept the drawer in use (`results/training/live_face_light.json`).

**In a real call**, with both ends on our one laptop: 3 to 6 pictures a second, 0.5 to 1.0 s from camera to screen, about 2 to 3 kb/s.
Against the earlier bent photo, on 14 pairs with the same crop, LPIPS fell from 0.218 to 0.062 (face only: 0.265 to 0.192).

### 6.9 A call between two devices that checks itself (`live/call.html`)

- **Meeting links.** One person starts a meeting and sends a link. The part after `#` holds a 128-bit secret that a browser never sends to a website.
  Two public message services pass on the introduction, sealed with AES-256-GCM; after that the call runs straight between the
  devices over WebRTC. Joining took 3.3 and 3.6 s in our tests. Both people can read out a 30-digit safety code to rule out a listener in between.
- **The internet lever.** On a strong link the call is ordinary video (VP8, up to 700 kb/s), because nothing beats real pixels when there is room for them.
  The key photo and the motion travel beside it. When the lever is pulled down, both directions are limited for real, the video stops, and the drawn face is
  on the screen within 0.9 s. The same takeover starts by itself after 1.2 s without video.
- **Shared slides.** A slide stands still, so it is sent once, first small and then sharp, and again only when it changes. It waits behind motion and key
  photos. At 100 kb/s, in two test calls, the small version was visible after 0.8 and 1.3 s and the sharp one after 4.2 and 6.6 s.
- **The truth meter** brings Aletheia into the call. The sender's device feeds a second receiver with the very bytes that leave. About every 4 s it
  draws one face from them, and the face tracker compares 478 points with the camera frame. On our clip the match is about 84 to 90 %;
  a photo that never moves gets 60 to 75 %. With fewer than three checks, or when they disagree by more than 40 points, it says "not sure yet".
- **Faults on demand.** Three buttons break the call on purpose. In test calls a link cut for 3 s lost 31 messages, and the match was
  85 % before and after; 6,960 random messages were all refused; and when the checked face was frozen for 24 s, the truth meter fell from 84 % to 64 %, said
  "not sure yet", and was back at 90 % within 20 s of the end.
- **Hostile callers.** The automatic tests send about 460,000 random, damaged and crafted messages to every input. All are refused or shown as an
  ordinary face; none crashes the call.

- **A way round blocked networks.** Some networks give every connection a new outside port, and then two devices cannot reach each other. After 9 s
  the call goes through the message services that introduced the two people (`relay.js`), encrypted end to end with a key from the meeting link and
  fresh random numbers from both sides. There is no ordinary video there; the drawn face, the voice and the slides fit.
- **The drawn face does not stand still.** A normal graphics chip draws a few faces a second. Between two of them the last picture is bent, as one piece, to
  where the newest motion numbers say the head is, at every screen refresh (`carry.js`). If fewer than four faces arrive in 4 s, the bent photo takes over and the realistic face is tried
  again later. Measured with both ends on one laptop: at every lever position, down to 5 kb/s with 35 % loss, the longest standstill of the picture was 0.8 s.
  In these runs a camera frame took 0.7 to 1.4 s to the other screen.
- **The heavy start is over before the call.** Preparing the networks keeps a graphics chip busy for seconds; during a call the picture stood still for up to 8 s.
  They now load while the page is open, and a guest joins when they are ready, or after 20 s at most. On a first visit, with both ends on one laptop, the longest standstill was then
  1.05 s while ordinary video was shown and 0.34 s on the very weak link.
- **A dropped connection comes back.** When the direct connection was closed in the middle of a call, the call went on through the relay within 3 s,
  with the photo and the networks still in place.
- **Hand-held cameras.** The first call with a real phone showed a pale second outline behind the head as soon as the drawn face took over. A shaking hand moved
  the face far from its place in the key photo. The square that is read now goes along with the face, like video stabilisation (`follow.js`); small head movements stay.
  The price: leaning in or stepping aside is shown only a little. With a simulated shaking phone the outline is gone, also when the lever drops at once from strong to 5 kb/s.
- **Big head turns.** One photo does not show the far side of a head. The drawn head follows fully up to about 9 degrees from the photo, then less and less, up to 17.
  Somebody who stays turned for 2.5 s gets a new key photo from that side, if the link carries 30 kb/s or more.
- **Phones.** All networks run in threads of their own. On an emulated phone with a processor four times slower than the laptop's, the page used to block for up to
  6.8 s while they loaded; now the longest block is about 1 s, before the face is drawn, and the longest standstill on the weak link was 0.58 s. Upright
  pictures are shown whole. An emulated phone still uses the laptop's graphics chip, so a real phone may draw more slowly.

**Tested between two computers** in different networks: this laptop in India and a cloud computer, with a recorded clip as the camera and a test tone
as the voice. The direct connection failed, as described above, and the relay carried the call: key photo, motion, slide and voice arrived, the truth meter said
82 to 88 %, and a camera frame took 0.3 to 1.6 s to reach the other screen. The laptop sent about 45 to 55 kb/s in all, most of it packaging around small messages. The other computer
has no graphics chip, so both sides showed the bent photo. The first try also showed that one of the two services drops everything above 10 messages a second, so small messages
now travel together. A call between a laptop and a real phone, both with their own cameras, also worked; it led to the changes for hand-held cameras above, which have been tested with a simulated phone only.

**A video as a call to yourself.** `live/shrink.html` feeds a recorded video to the call's sender and stores what it would send, with the voice as Opus at 8 kb/s,
in one `.story` file; the call's receiver plays it again. Our 41 s clip goes from 9.7 MB to 86.7 kB: photo 37.8 kB, motion 15.6 kB, voice 33.2 kB; 16.9 kb/s in all, 112 times smaller. It works for one person facing the camera, and says so when it finds no
such face. The offline pipeline of sections 5 and 6 is smaller and sharper, but takes far longer.

### 6.10 Every training run

24 training runs finished and one failed. Seven models are in use.

| Model | Runs | Result | Used? |
|---|---|---|---|
| Motion entropy model | 1 | face motion 2.5–3.3 → 0.9–1.2 kb/s on unseen people | yes, in every file |
| Voice priors (4, 8 and 16 codebooks) | 3 | voice layer 28 % smaller, voice identical | two in the file |
| Face tokens v3 | 1 | motion in 0.2 to 0.4 kb/s | very thin links |
| Cartoon network | 1 | 2.6 s instead of 9 s | live app |
| **Live face drawer** | 1 | LPIPS 0.0919 on unseen people (LivePortrait 0.0876) | live call |
| **Live motion reader** | 1 | head angle within 0.83°, lip correlation 0.84 | live call |
| Detail code | 1 | better than LivePortrait on public video, softer mouth on our webcam | option, off |
| Voice to face (live, offline, smallest) | 3 | lip correlation 0.27, 0.36 and 0.22: too weak | no |
| FocalCodec priors | 3 | 0.29 kb/s voice, level with P2PSynCodec | research |
| Face tokens v3 on 49 held-out people | 1 | expression correlation 0.87 | research |
| Face tokens v1, v2 and a bigger model | 3 | replaced by v3 | no |
| Voice decoder fine-tuning | 2 | no gain | no |
| Picture refiners | 2 | slightly worse | no |
| Lighter face drawer | 1, after 1 failed | first try: 16-bit numbers overflowed at step 1,841; with full precision it finished, but LPIPS 0.1033 is worse than 0.0932 for the drawer in use | no |

The networks of section 6.8 and the voice-to-face networks took about 45 hours of training: 20.0, 8.0 and 5.5 hours measured, 6.3 and 4.8 hours as set in the notebooks. All GPU work of the project,
with data preparation, rendering, tests and failed runs, adds up to about 95 hours of sessions. Most sessions had two T4 GPUs; counting
each GPU, that is about 187 GPU hours (`results/training/gpu_hours.json` lists every part and its source). All
runs used free Kaggle and Colab GPUs and public data. No recording of the team was used for training.

## 7. Temporal consistency approach

| Glitch (section 14) | What we do | Measured by |
|---|---|---|
| Identity change | One identity source per stretch. A new key photo is allowed only if it is sharp, has no hands, no skin outside the head and a similar background to the first photo. | SFace similarity per frame vs the camera |
| Jumps at key-photo changes | **Optical-flow morph**: dense DIS flow pulls the old render onto the new one before the blend. A plain cross-fade gave a visible double face (ghosting). | Jump count; frame-to-frame change |
| Flicker | The generator is deterministic and the motion is held between updates (no noise injection). | Flicker ratio (generated vs camera frame change) |
| Drift (hair moves, light changes) | **Aletheia, analysis by synthesis.** The encoder renders 1 frame in 10 and compares the blurred head region with the camera. If the error stays above 25 for 1 s while the face is clearly seen, the best candidate in the next 3 s becomes a key photo. Keys are at least 4 s apart and never in the last 2 s. | Error trace in `keys.json` |
| Motion discontinuity | The dead band never lets a channel lag more than one just-noticeable step. A full refresh every 3 s bounds error after loss. | Pose and expression error re-read from the output |

**Why analysis by synthesis.** Our first verifier compared aligned photos directly and chose 12 key photos for a 33 s
clip. Comparing what the decoder would actually paint against the camera cut that to 3. Only drift the viewer would see
now triggers a key. This is how CELP chooses its excitation: try the decoder, keep what sounds closest.

## 8. Audio–video synchronisation approach

- **One clock.** Frame *i* is at *i*/25 s and voice token frame *j* is at *j*/12.5 s, both counted from the first
  video frame. The file stores no timestamps per packet; position is time.
- **Start alignment.** Phone recordings often start sound and picture at different times (ours: 0.19 s). The encoder
  resamples the sound onto the picture's clock (`aresample=async=1:first_pts=0`) before tokenising.
- **Measurement.** `metrics.py` reads mouth opening from the generated frames (LivePortrait lip keypoints, re-extracted
  from the output) and cross-correlates it with the loudness envelope of the decoded voice. The lag at peak
  correlation is the A/V offset.

**Result on the talking clip.** The decoded mouth leads the decoded voice by **+40 ms (one frame)**. That is inside
the range viewers do not notice (ITU-R BT.1359: about 45 ms sound-early to 125 ms sound-late). The correlation itself
is weak (0.07), but it is also weak on the camera recording (0.11): mouth opening explains only part of loudness
for this speaker (beard, small jaw movement, consonants made with the tongue). We report the offset, not a lip-reading
score; a SyncNet-style learned measure is future work.

## 9. Experimental setup

**Hardware**: HP Envy x360 laptop, Intel Core i5-1335U (10 cores, 12 threads), 16 GB RAM, Intel Iris Xe integrated
graphics. No NVIDIA GPU; zero budget.
**Software**: Python 3.12, onnxruntime-directml 1.x (GPU through DirectML), PyTorch 2.x CPU, transformers, OpenCV,
MediaPipe, FFmpeg (libaom AV1, libopus, libx264).

**Test set** (team members, recorded on the laptop webcam, consent given; location metadata removed from every copy):

| Clip | Length | What happens | Why it is in the set |
|---|---|---|---|
| `talk` | 41.0 s | Talks to camera, explaining the project; smiles, raised eyebrows, head turns, nods | Main case: a video message or call |
| `me2` | 32 s | Silent; talks and looks around, calm | Easy case, one key photo |
| `me` | 33 s | Hands over face, hair flips, arms up, head down | Stress test: what breaks |

**Baseline**: AV1 (libaom, real-time mode) at the same total bytes as the `.anam` file, and Opus at 6 kb/s for voice
(the codec used by WhatsApp and Zoom at low rates).

## 10. Quality and perceptual evaluation

### 10.1 Objective measures (`metrics.py`)

| Measure | `talk` | `me2` (calm) | `me` (stress) |
|---|---|---|---|
| Size | 7.99 kb/s | 4.30 kb/s | 9.34 kb/s |
| Key photos | 1 | 1 | 3 |
| Identity similarity (SFace cosine, mean / min) | 0.85 / 0.60 | 0.92 / 0.81 | 0.68 / 0.23 |
| Frames below same-person threshold (0.363) | 0.0 % | 0.0 % | 3.7 % |
| Head-pose error, median (pitch, yaw, roll) | 0.3°, 0.6°, 0.2° | 1.0°, 0.3°, 0.2° | 0.9°, 0.7°, 0.9° |
| Expression correlation (re-read from output) | 0.97 | 0.96 | 0.80 |
| Yaw / pitch correlation | 0.997 / 0.97 | 0.999 / 0.95 | 0.96 / 0.94 |
| Flicker ratio (1 = as steady as the camera) | 0.83 | 0.99 | 0.56 |
| Sudden jumps | 0 | 0 | 0 |
| Lip-sync offset / correlation | +40 ms (one frame) / 0.06 (camera itself: 0.12) | no sound | unclear speech |
| Word error of decoded voice (Whisper) | 14.9 % (original microphone: 7.9 %) | no sound | unclear speech |

**Do the events survive?** The brief asks for meaning and events, so we checked them directly (`genai/event_check.py`). The finder that names events for
the sender ran on the camera frames and, separately, on the rebuilt frames, read again from the pixels. An event counts as kept if the same kind
appears at the same time, with 0.4 s of tolerance.

| Clip | Events on camera | Kept | Missed | Extra in the rebuilt video | Start time off by (median) |
|---|---|---|---|---|---|
| `talk` | 4 | 4 | 0 | 2 (raised eyebrows) | 0.04 s |
| `me2` (calm) | 3 | 3 | 0 | 0 | 0.00 s |
| `me` (stress) | 6 | 6 | 0 | 2 (raised eyebrows, a head turn) | 0.06 s |
| **Together** | **13** | **13** | **0** | **4** | |

Thirteen events are few, and the finder knows only head turns, nods, smiles and raised eyebrows. Three of the four extra events are raised eyebrows:
the drawn brows cross the finder's threshold a little more often than the real ones.

### 10.2 Blind human evaluation

The demo app has a **"Which one is real?"** test: two players, one with the camera recording and its own sound, the
other with the Anamnesis reconstruction decoded from the `.anam` file alone. Sides are randomised per round. The viewer
answers "A is real", "B is real" or "can't tell", and only then sees the bitrate. Votes stay in the browser.

**Protocol.** Six 5-second rounds: three from the talking clip (with sound: 9–14 s, 26–31 s, 35.5–40.5 s) and three
from the earlier clips. Segments were chosen before anyone watched them, avoiding only moments where a hand covers the
face, because hands are a known failure (section 13) and would give the answer away rather than measure quality. Each
viewer also rates the three voices (original, Anamnesis 2.2 kb/s, Opus 6 kb/s) from 1 (bad) to 5 (excellent) for
naturalness, the ITU-T P.800 absolute category rating. The voices appear as "Sample 1–3" in a random order, and their
names and bit rates are shown only after the listener has rated all three.
"Download results" exports every answer (no names) as `anamnesis_human_eval.json`.

**Reading the result.** If viewers cannot tell, the "picked the real one" rate sits near 50 %. A rate near 100 % means
the reconstruction is easy to spot. We report the rate with its 95 % binomial confidence interval, because with a few
dozen answers the interval is wide.

**Results so far** (`results/viewer_test/answers.json`; no names). Two exported rounds of answers:

| Picture: "which one is real?" | Answers | Picked the real one | Fooled |
|---|---|---|---|
| Pilot, 18 Dec: most likely one viewer who knew the clips | 10 | 10 | 0 |
| New viewers | 5 | 4 | 1 |
| **Together** | **15** | **14** | **1 (7 %, 95 % Wilson interval 1–30 %)** |

| Voice: naturalness from 1 to 5 | Original | Anamnesis (tokens, 2.2 kb/s) | Opus, 6 kb/s |
|---|---|---|---|
| Pilot, 18 Dec (2 ratings, most likely one listener) | 5.0 | 4.0 | 2.0 |
| New listeners (2 ratings) | 3.5 | 3.5 | 2.0 |
| **Mean of the 4 ratings** | **4.25** | **3.75** | **2.0** |

**An informal test with 10 people** (team members asked them in person and noted the totals; single answers were not recorded, so this stays apart
from the table above). 9 of 10 found our voice better than the Opus version, the codec family used by common call apps. 4 of 10 could
not tell our video from the camera. The others could, and named the same place: the neck. The cause is in the method, not in the computer: the
generator moves the head, while the shoulders stay as they were in the key photo, so the neck stretches. A faster graphics card would draw the same picture sooner.
We have a fix in a prototype that is not in this repository yet: a net of 6 × 3 points says how the shoulders moved, for about 0.4 kb/s more. On two of our clips
it cut the pixel error around the shoulders from 31.5 to 15.6 and from 15.6 to 11.5 (of 255). Viewers have not judged it yet.

**What it means.** The two halves of the codec come out differently. **The picture can still be told apart** from the
camera when both play side by side; we do not claim it passes for the camera. **The voice does much better**: the new
listeners rated it equal to the original recording, and every rating put it well above Opus at nearly three times the
bits. The viewers said the same in words: from the sound they could not tell, from the picture they could. This agrees
with the measurements (speaker similarity 0.99, section 10.3).

**Cautions.** This is a small sample, and the app stores no identities, so we cannot prove that every session was a
different person. The mean of four ratings is an indication, not a mean opinion score. A side-by-side test is also the
hardest setting: in a call nobody sees the original next to the reconstruction. Besides the neck, the softer hair and
background and the 512×512 crop probably give the picture away. The test used version 1 of the file; the voice tokens in
version 2 are bit-for-bit the same.

**An outside AI as a blind judge** (27 December 2026, `results/ai_judge/ai_judge.json`). People are few, so we also asked a model
that has never seen the project, GPT 6.3 Astra: 212 pictures of 21 public speakers our networks never trained on, 1,908 questions,
without saying which system drew which picture. Every picture comes from a 3.2 s clip sent through the real bytes, key photo
included; AV1 always got at least as many bytes as we used, 25 % more on average.

*First*, one picture at a time: which way is the head turned, how open are the mouth and the eyes, what is the expression? The
score is how often the answer equals the answer for the camera picture. In brackets: 95 % range, found by drawing whole people again.

| Shown to the judge | All four | Head | Eyes | Mouth | Expression |
|---|---|---|---|---|---|
| The camera a second time (the best possible) | 98.3 % (97.5–99.2) | 97.6 | 99.1 | 98.6 | 98.1 |
| **Anamnesis, offline decoder** | **91.1 %** (88.8–93.5) | 94.3 | 96.2 | 88.6 | 85.3 |
| **Anamnesis, live-call network** | **90.9 %** (88.2–93.6) | 97.6 | 91.9 | 89.1 | 84.8 |
| AV1, 25 % more bytes | 88.0 % (85.0–91.2) | 96.2 | 87.2 | 83.9 | 84.8 |

*Second*, side by side with the camera picture, ours against AV1, each pair in both orders:

| Chosen over AV1 | Clearer photograph | Same moment as the camera |
|---|---|---|
| **Anamnesis, offline decoder** | **100 %** (422 of 422) | **76.1 %** (68.5–82.6) |
| **Anamnesis, live-call network** | **99.5 %** (98.6–100) | 58.9 % (51.3–66.3) |

**What it means.** The meaning survives about as well as in AV1 with more bytes: our lead of 3 points is within the ranges, so we do
not claim it as a win. The picture is a different matter: the judge called ours the clearer one practically every time. The live
network keeps the moment less exactly than the offline decoder. An AI judge is not a person, and it sees still pictures, not motion.
The run used 8.55 dollars of free Kaggle credit; 4 questions stayed without an answer.

### 10.3 Voice

Mimi has 32 codebooks; using the first N trades bits for clarity. We swept N on the talking clip and scored each
decoded voice three ways: **words** (Whisper-small word error rate against what was really said, typed by hand),
**speaker** (WavLM speaker-verification cosine with the original recording) and **spectrum** (log-spectral distance).

| Codebooks | kb/s | Word error | Same speaker (cosine) | Log-spectral distance |
|---|---|---|---|---|
| 4 | 0.55 | 54.5 % | 0.907 | 14.4 dB |
| 8 | 1.10 | 20.8 % | 0.974 | 13.3 dB |
| 12 | 1.65 | 20.8 % | 0.990 | 12.8 dB |
| 16 | 2.20 | 10.9 % | 0.992 | 12.5 dB |
| 24 | 3.30 | 9.9 % | 0.997 | 12.3 dB |
| 32 | 4.40 | 11.9 % | 0.997 | 12.1 dB |

For reference, the same Whisper on the **original** microphone recording makes 7.9 % word errors. At 16 codebooks
(2.2 kb/s) the decoded voice makes 10.9 % in the sweep and 14.9 % in the final file, i.e. 3 to 7 points worse than the
original, and the speaker check scores 0.992. The two numbers differ because Mimi's *encoder* is not bit-exact on a
CPU: encoding the same recording twice chose the same token for 82 % of positions, and the rest are near-equal
alternatives. The *decoder* is exact (the same file always gives the same waveform, maximum difference 0.0), so a
`.anam` file always plays back identically. On 101 words, ±4 words is within this run-to-run spread.
Below 16 codebooks, consonants go first: at 8 codebooks "turning" is heard as "still burning". Above 16, words
barely improve. We use **16 codebooks**. Opus, the codec in WhatsApp, Zoom and WebRTC, cannot go below 6 kb/s
(2.7× the bits); the app's voice panel plays all three for listening.

### 10.4 Public benchmark against H.264, H.265 and AV1 (RAVDESS)

So that others can repeat it, this test uses only public data and public code. **Data:** RAVDESS speech videos of
actors 21–24, never seen in training, each joined into one call (4 calls, 28–31 s each, 512×512, 25 frames/s, face
crop). **Standard codecs:** ffmpeg libx264, libx265 and libaom-av1, two-pass, asked for 5, 10, 20, 40 and 80 kb/s.
**Ours:** the key photo plus motion, decoded by LivePortrait. **Scores:** LPIPS and DISTS (perceptual, lower is
better), PSNR, and SFace identity similarity (higher is better), averaged over the four calls. Video only; voice
is not counted for any method. Notebooks: `kaggle/anamnesis_train_face_tokens.ipynb` and
`kaggle/public_benchmark/anamnesis_benchmark_standard.ipynb` (both run on a free Kaggle T4).

![Rate and quality on the public benchmark](bench_public.png)

| Method | Bit rate (video) | LPIPS ↓ | DISTS ↓ | PSNR ↑ | Identity ↑ |
|---|---|---|---|---|---|
| **Anamnesis** (key photo + 69 motion numbers) | **3.78 kb/s** | 0.149 | **0.061** | 17.6 dB | **0.932** |
| Face tokens, 4 levels (trained) | 1.90 kb/s | 0.204 | 0.076 | 15.1 dB | 0.888 |
| Face tokens, 2 levels (trained) | **1.77 kb/s** | 0.211 | 0.078 | 14.9 dB | 0.884 |
| AV1, asked for 5 kb/s | 17.19 kb/s | 0.115 | 0.103 | 31.7 dB | 0.914 |
| AV1, asked for 20 kb/s | 21.77 kb/s | 0.094 | 0.081 | 32.7 dB | 0.941 |
| AV1, asked for 40 kb/s | 41.04 kb/s | 0.065 | 0.056 | 34.4 dB | 0.971 |
| H.265, asked for 5 kb/s | 24.76 kb/s | 0.180 | 0.157 | 28.6 dB | 0.737 |
| H.265, asked for 20 kb/s | 23.44 kb/s | 0.131 | 0.121 | 30.4 dB | 0.836 |
| H.264, asked for 5 kb/s | 8.52 kb/s | 0.599 | 0.526 | 13.1 dB | 0.488 |
| H.264, asked for 20 kb/s | 23.03 kb/s | 0.144 | 0.163 | 28.9 dB | 0.766 |

**Reading the table honestly.**

- **No standard codec can reach our rate.** Asked for 5 kb/s, AV1 used 17 kb/s and H.265 used 25 kb/s; H.264 got to
  8.5 kb/s only by breaking the picture (identity 0.49).
- **At 4.5× fewer bits than AV1's floor, we keep the person better** (identity 0.932 vs 0.914) and score better on
  DISTS, the texture-tolerant measure (0.061 vs 0.103; AV1 needs about 40 kb/s to match it).
- **AV1 still wins on LPIPS at 17 kb/s** (0.115 vs 0.149), and every standard codec wins on PSNR by about 14 dB.
  This is expected: a generator redraws the face, so pixels are not in exactly the same place, which PSNR punishes.
  We do not claim pixel fidelity; we claim the person, the expression and the timing (section 1).
- The trained face tokens halve the total again (1.8 kb/s, now mostly the key photo), at a visible cost in expression
  (section 6.3).

## 11. Representation and compression analysis

### 11.1 Where the bytes go (talking clip, 41.0 s)

| Chunk | Holds | Bytes | kb/s | Share |
|---|---|---|---|---|
| `PHOT` | one key photo (AV1 still, 512×512) | 13,067 | 2.55 | 32 % |
| `MOTN` | 69 motion numbers per frame, 25 frames/s, lzma | 14,396 | 2.81 | 35 % |
| `VOIC` | Mimi voice tokens, 16 codebooks | 11,272 | 2.20 | 28 % |
| `WORD` | transcript with word times, zlib | 1,262 | 0.25 | 3 % |
| `EVNT` | events ("smiles 38.7–39.4 s"), zlib | 462 | 0.09 | 1 % |
| `META` | clip facts, model names, codec settings | 457 | 0.09 | 1 % |
| **Total** | (5-byte file header included) | **40,921** | **7.99** | 100 % |

The key photo is a one-time cost. The streaming layers (motion, voice, words, events) take 5.35 kb/s, so a
5-minute call that needs no extra key photo would average about **5.7 kb/s**, photo included.

The camera recorded the same 41 s as 1920×1080 H.264 at **18.1 Mb/s (92.9 MB)**. The `.anam` file is
**40.9 kB**, about **2,271× smaller**. Most of the gain is not compression in the usual
sense: the file does not describe pixels at all.

### 11.2 Rate vs quality vs compute: the motion stream

`genai/tradeoff.py` re-codes the same motion at several settings and measures what the decoder would receive
(clip `me2`, 32 s). The dead band is in quantiser steps for (pose, position, expression): a channel is re-sent only
when it moves more than that many steps.

| Setting | Dead band | Update rate | Motion kb/s | Pose error, median / 95th pct | Expression RMS error |
|---|---|---|---|---|---|
| lossless 8-bit | (0, 0, 0) | 25 Hz | 2.77 | 0.09° / 0.17° | 0.0007 |
| fine | (1, 1, 1) | 25 Hz | 3.76 | 0.09° / 0.17° | 0.0007 |
| default | (1, 1, 2) | 25 Hz | 1.96 | 0.09° / 0.17° | 0.0011 |
| coarse | (2, 2, 4) | 25 Hz | 0.94 | 0.15° / 0.47° | 0.0020 |
| very coarse | (3, 3, 6) | 25 Hz | 0.61 | 0.23° / 0.77° | 0.0026 |
| default @12.5 Hz | (1, 1, 2) | 12.5 Hz | 1.46 | 0.09° / 0.23° | 0.0011 |
| default @6.25 Hz | (1, 1, 2) | 6.25 Hz | 0.98 | 0.11° / 0.54° | 0.0013 |

Lessons:
- **Our default (1, 1, 2) at 25 Hz** costs 1.96 kb/s with pose error under 0.1° (median) and 0.17° (95th percentile),
  far below what anyone can see.
- **Sending every value (lossless 8-bit) is smaller than the "fine" dead band** (2.77 vs 3.76 kb/s), because lzma
  compresses complete, regular rows better than sparse updates. The dead band only pays once it is large enough.
- **Halving the frame rate** (12.5 Hz, the decoder holds each value for two frames) saves 25 % for almost no pose
  error; quartering it starts to show at the 95th percentile (0.54°), i.e. in fast turns.
- The **expression error floor** is about 0.0007, set by the 8-bit quantiser step (0.0019). On calm clips the
  expression channels barely exceed one step, which is why μ-law companding is our first planned improvement
  (section 14).
- Encoding cost is negligible at every setting (30–70 ms for the whole 32 s clip).

### 11.3 Rate vs quality: the voice

See section 10.3: 16 codebooks (2.2 kb/s) is where word errors flatten out.

### 11.4 Against a standard codec at the same bytes

`genai/compose.py --anam` gives AV1 (libaom, real-time call mode, constant bit rate, keyframe every 3 s) every
byte the `.anam` spends on the picture: photos, motion, words and events. In this mode AV1 cannot go that low: asked for 5.8 kb/s, it used
**21.4 kb/s**, 3.7× the picture budget and
2.7× the whole `.anam` (voice included). We kept it, since the extra bits only help
AV1, and scored its frames with exactly the same metrics (`metrics.py runs/talk runs/talk/av1_frames`):

| Measure (same metric code for both) | Anamnesis, 8.0 kb/s all-in | AV1 real-time, 21.4 kb/s video only |
|---|---|---|
| Identity similarity, mean / min (SFace) | 0.85 / 0.60 | 0.63 / 0.45 |
| Head-pose error, median (pitch, yaw, roll) | 0.3°, 0.6°, 0.2° | 1.1°, 2.1°, 0.9° |
| Expression correlation | 0.97 | 0.88 |
| Yaw / pitch correlation | 0.997 / 0.97 | 0.975 / 0.85 |
| Flicker ratio (1 = as steady as the camera) | 0.83 | 0.69 |
| Sudden jumps | 0 | 4 (at 6, 18, 24, 30 s: keyframes) |

AV1 keeps the rough shape of the scene but blurs the face into blocks; its expression and pose are read less
reliably even by a machine, and every few seconds a keyframe makes the picture jump. Anamnesis is better on every
measure here while using fewer bits. AV1 *does* win on anything that is not a face (hands, objects, a new person
walking in), which Anamnesis does not model (section 13).

### 11.5 Does blurring the background help? (`genai/blur_bench.py`, live app option)

The live app has a **Blur background** switch: the sender separates the person from the room (MediaPipe selfie
segmenter, the same model the receiver already runs) and blurs the room before anything is encoded. We measured it
on the first 20 s of our three clips (person 21–30 % of the frame):

| Measure | talk | clip 1 | clip 2 |
|---|---|---|---|
| Key photo (JPEG q80), smaller by | 34 % | 20 % | 41 % |
| H.264 at constant quality (CRF 30), fewer bits by | 20 % | 7 % | 20 % |
| H.264 at a fixed 120 kb/s: person quality (PSNR, core of the person) | +0.8 dB | +0.3 dB | +1.1 dB |

In the live app the first picture of the talking clip went from 33.4 kB to 21.9 kB.

**What it means for Anamnesis.** Blur helps where pixels are sent: the **key photo** (about a third of our talking
file, section 11.1) and the ordinary-call comparison, where the bits saved on the room go to the face. It does **not**
change the motion, voice or word streams, which never describe the background. If the key photos shrink like the
JPEG above, the talking file would fall from about 8.0 to about 7.1 kb/s (an estimate; we have not re-encoded the
`.anam`). The cost: hair edges can show a soft halo where the mask is unsure, and the receiver sees a blurred room,
which is also a privacy gain.

### 11.6 Version 2 of the file: the same picture in a third fewer bytes

After the first version we went through every layer and removed bytes that carry nothing the viewer sees.

| Layer | Version 1 | Version 2 | What changed |
|---|---|---|---|
| `PHOT` | 13,067 B | 9,521 B | The generator reads its photo at 256×256, so sending 512×512 was waste. Now 256×256 at higher quality (CRF 17). |
| `MOTN` | 14,396 B | 5,344 B | Arithmetic coding with adaptive contexts instead of packets + lzma: each channel's change is coded given its last changes and what the rest of the face is doing. Same dead band. |
| `VOIC` | 11,272 B | 11,272 B | Unchanged by default. With `--voice-prior`, 8,109 B for exactly the same tokens. |
| `WORD`, `EVNT` | 1,724 B | 623 B | Word times as differences; "says" events are rebuilt from the words. |
| `META`, header, checksum | 462 B | 328 B | Shorter header, plus a 16-byte checksum that detects damaged or cut files. |
| **Total** | **40,921 B, 7.99 kb/s** | **27,088 B, 5.29 kb/s** | **34 % smaller**; 23,943 B (4.68 kb/s) with the voice prior |

**Is the picture the same?** We painted the same 64 frames (every 16th) from both files and scored them against the camera
(`genai/compare_files.py`, `results/codec_v2/talking_clip_v1_vs_v2.json`):

| File | Size | kb/s, all-in | LPIPS ↓ | DISTS ↓ | Identity ↑ | Pose error ↓ | Expression corr. ↑ |
|---|---|---|---|---|---|---|---|
| Version 1 | 40,921 B | 7.99 | 0.223 | 0.101 | 0.854 | 0.34° | 0.970 |
| **Version 2** | 27,088 B | 5.29 | 0.217 | 0.100 | 0.857 | 0.36° | 0.976 |
| Version 2, face tokens at 8 levels, voice prior | 22,508 B | 4.40 | 0.231 | 0.104 | 0.847 | 0.35° | 0.940 |
| Version 2, face tokens at 4 levels, voice prior | 21,228 B | 4.15 | 0.238 | 0.105 | 0.832 | 0.57° | 0.891 |

Version 2 scores the same as version 1 to within 0.03 on every similarity and error measure, at 0.02° more pose error. The two
token rows are the thin-link option of section 6.3: the motion layer shrinks from 5.3 kB to 3.9 or 2.6 kB, and
expressions get less exact.

**Does it work on other people?** The motion coder's starting table was counted on 1,500 public clips. On people and
source videos kept out of that count, 12 clips per dataset, the motion layer falls from 2.51 to 0.86 kb/s (RAVDESS),
3.26 to 1.14 (HDTF) and 3.18 to 1.21 (CelebV-HQ). Our other two clips fall from 4.30 to 2.36 kb/s (`me2`) and
from 9.34 to 6.59 kb/s (`me`), photos included; we did not re-score their pictures.

**The voice prior** is a pair of small transformers that predict the next voice token: one trained on LibriSpeech for
codebooks 1–4, one on LibriTTS for codebooks 5–16. They only change how tokens are stored, so the decoded voice is
bit-for-bit the same, and the voice layer of this clip is 28 % smaller. On 1,000 clips of speakers it never heard, the
LibriTTS model alone saves 17 % (section 11.7). It could code all 16 codebooks, but the older model was better at the first
four on our two clips and on five public ones, so we kept it there (`results/codec_v2/voice_prior_split.json`; the split was
chosen on those clips). It is optional because the receiver needs both models (95 MB) and about 18 s to unpack this 41 s clip
on our laptop. A checksum catches a receiver whose arithmetic differs.

**Tried and left out,** because our own clips did not get better: a blurred 256×256 photo (2.3 kB, but LPIPS rises from 0.21 to
0.51), two U-Net picture refiners (LPIPS 0.2185 without, 0.2228 and 0.2231 with), a prior over face tokens (no saving on our
clip), and fewer voice codebooks (section 10.3: word errors double at 8 codebooks).

The public benchmark (10.4) and the blind test (10.2) were made with version 1 and keep their version 1 numbers. The demo
video, the talking clip on the website and its ladder rates use version 2 with the voice prior.

### 11.7 The voice against published low-rate codecs

We ran the voice layer on 1,000 clips (108.6 minutes) of LibriTTS test-clean at 16 kHz, a public test set used by recent
low-rate speech codec papers. The entropy models were trained on 37.4 h of LibriTTS train-clean-100, so no test speaker was
seen. Rates are real arithmetic-coded bytes, with a 2-byte header per clip; ten clips per codec were decoded again and
matched exactly. Our numbers are ours; the rival rows are copied from their papers.

| Codec | kb/s | ViSQOL ↑ | STOI ↑ | UTMOS ↑ |
|---|---|---|---|---|
| UMelCodec (published) | 0.325 | **3.80** | 0.86 | n/a |
| P2PSynCodec (published) | 0.50 | 3.476 | 0.823 | 3.947 |
| FocalCodec 25 Hz (published) | 0.325 | 3.48 | 0.83 | n/a |
| FocalCodec 25 Hz + our entropy model | **0.292** | 3.51 | 0.835 | 4.11 |
| FocalCodec 50 Hz + our entropy model | 0.543 (raw 0.65) | 3.71 | 0.862 | 4.03 |
| Mimi, 8 codebooks + our entropy model | 0.835 (raw 1.10) | 3.97 | 0.914 | 3.65 |
| **Mimi, 16 codebooks (ours in the file) + our entropy model** | 1.828 (raw 2.20) | 4.25 | 0.947 | 3.89 |

- **P2PSynCodec:** the same ViSQOL with 42 % less data, and slightly higher STOI and UTMOS. The 0.03 ViSQOL gap is no
  larger than the offset between our set-up and theirs (3.51 against 3.48 for the same FocalCodec), so we call it equal.
- **UMelCodec: we did not beat it.** At about the same rate its ViSQOL is clearly higher.
- **Credit.** FocalCodec is a public model and makes the sound. Our part is the entropy model, which stores its tokens in
  10 % fewer bytes without changing them. We do not use FocalCodec in the `.anam` file.
- **Tried and left out:** training the receiver's decoder further on the same tokens. The best checkpoint was the untouched
  model (ViSQOL 3.5098 before and after).

ViSQOL is the speech mode with the polynomial mapping, the one that reproduces the published FocalCodec number.
Data: `results/training/voice_libritts_test_clean.json`; code: `kaggle/codec_v2/voice_job.py`.

### 11.8 Smaller additions

**Signed files.** `genai/sign.py` adds an Ed25519 signature over every byte of a file, so any later change is caught. It proves
who sent a file only to someone who already has that person's public key; a stranger's key is reported as unknown. The code follows RFC 8032
and passes its test vectors.

**Live motion prediction.** Between packets the live app guesses where the face is going. Replaying two recorded clips at 1
and 2 kb/s with 0, 10 and 40 % loss, looking 30 ms ahead beat the earlier 140 ms in 11 of 12 cases (0.01 worse in one),
and beat simply holding the last position in 10 of 12 (one tie, one worse). The gains over holding are small, up to
0.07 of a just-noticeable difference. Both clips show the same person (`results/codec_v2/live_predictor.json`).

**Repairing lost motion in a call.** The receiver reports which packets never came, and the sender sends those channels
again with their value at that moment, because the old value would arrive already wrong. This is TCP's selective repeat, changed
for data that goes stale. At equal bit rate, with 10, 20 and 35 % loss, the face on screen was closer to the truth in all
22 comparisons, by 1 to 9 % (4 % on average); without loss nothing changes. We also tried the idea behind Opus's
[DRED](https://bloggeek.me/webrtcglossary/dred/), repeating past data in every packet, in its simplest form: it was
worse in 7 of 8 cases, because our packets are so small that the repeats cost more than the losses
(`results/codec_v2/live_loss_repair.json`).

**A face within seconds on a very weak link.** At 5 kb/s with 35 % loss the key photo needed 86 and 159 s in our test call. If
the photo has not arrived after 1.5 s, the sender now describes the caller in 15 bytes and a drawn character moves in their place
until it has. The first moving face appeared after 9 and 10 s, and after 2 and 3 s in a second call with the
models already loaded. One call each, both ends on one laptop.

**Safety code.** Both callers see 30 digits made from the two devices' encryption keys. If someone had swapped the invite codes
on the way, the digits would differ. The callers have to compare them; the app cannot do it for them.

### 11.9 How the models, calls and files are protected

| What | How | What it stops |
|---|---|---|
| Our four live-face networks | AES-128-GCM, a fresh random nonce per file, the network's name bound to it. Only the `.locked` files are published (`live/scripts/lock-models.mjs`) | copying them out of the repository; a swapped or changed file does not open |
| The introduction of two callers | AES-256-GCM with a key made by HKDF-SHA-256 from the 128-bit secret in the meeting link | the public message services reading network addresses or swapping connection keys |
| A direct call | WebRTC's own encryption, and a 30-digit safety code made from both devices' keys | listening in between, if the callers compare the digits |
| A call through the relay | AES-256-GCM. Each call gets its own two keys, one per direction, from the link's secret and a fresh 128-bit number of each side; every message is numbered | reading, changing or replaying a call |
| A finished file | an optional Ed25519 signature over every byte (`genai/sign.py`) | changing a file unnoticed, for someone who has the sender's public key |

**How the website opens the networks.** The key is not in the repository or its history. The site's build gets it from a protected setting on GitHub and mixes it with
the site's own address, so the plain key is not in the page's code and a copy of the page at another address does not open the files. The browser
opens each network in memory, with a key object that scripts cannot read back. Without the key a copy still runs, with the bent photo.

**Its limit.** What a browser can open, an expert with the running page can in the end extract. The encryption prevents easy copying; it is not a perfect lock.
Tests check that a wrong address, a swapped file and a changed byte all fail, that recorded or altered relay messages do nothing, and that the key is
not in the page in plain form (`locked.test.js`, `relay.test.js`, `meeting.test.js`).

## 12. Compute and memory analysis

**Speed class.** Photoreal decoder: offline. Encoder of the offline pipeline: offline. Live call, both directions: real time for motion and voice, near real
time for the drawn face (3 to 6 pictures a second, 0.5 to 1.0 s late).

### 12.1 Where the work is

The encoder is light: it reads the camera once, runs small models (motion extractor 113 MB, face detector 0.2 MB,
MediaPipe 4–8 MB, Mimi 367 MB, Whisper) and writes a few kilobytes per second. The decoder is heavy: the
warping + SPADE generator (421 MB) paints every 512×512 frame. Everything below was measured, not estimated.

| Model | Role | Size on disk | Licence |
|---|---|---|---|
| LivePortrait appearance extractor | decoder, once per key photo | 3.4 MB | MIT |
| LivePortrait motion extractor | encoder, every frame | 113 MB | MIT |
| LivePortrait warping + SPADE generator | decoder, every frame | 421 MB | MIT |
| LivePortrait stitching | decoder, every frame | 0.2 MB | MIT |
| Mimi (Kyutai) | voice tokens, both sides | 367 MB | CC-BY 4.0 |
| Whisper small / large-v3-turbo | words, encoder only | 0.9 / 1.6 GB | MIT |
| YuNet + SFace (OpenCV zoo) | face box; identity metric | 0.2 + 39 MB | MIT / Apache-2.0 |
| MediaPipe face + hand landmarkers | events; Aletheia hand check | 3.8 + 7.8 MB | Apache-2.0 |
| Ditto LMDM + HuBERT (optional rung) | motion from voice | 191 MB + 1.46 GB | Apache-2.0 |
| Chatterbox (words rung) | cloned voice from words | 3.0 GB | MIT |

### 12.2 Laptop (the team's only machine)

HP Envy x360, Intel Core i5-1335U, 16 GB RAM, Intel Iris Xe integrated graphics, no NVIDIA GPU.

Every stage ran as its own process on a 4 s piece of the talking clip (100 frames), monitored by
`genai/profile_run.py`: wall time, resident memory of the whole process tree (peak and average), CPU use in cores, and
the integrated GPU's 3D-engine use from Windows performance counters (raw numbers in
`results/compute/compute_profile.json`).

| Stage | Side | Wall time (4 s clip) | Peak memory | Average memory | CPU cores busy | GPU average / peak |
|---|---|---|---|---|---|---|
| face crop + motion (extract) | encoder | 10.4 s | 2.07 GB | 1.60 GB | 2.9 of 12 | 58 % / 77 % |
| voice tokens + words (audio) | encoder | 489.3 s | 5.26 GB | 3.74 GB | 5.6 of 12 | 0 % / 0 % |
| expression events | encoder | 5.7 s | 0.13 GB | 0.09 GB | 0.7 of 12 | 0 % / 0 % |
| key photos (Aletheia) | encoder | 26.9 s | 3.04 GB | 2.41 GB | 3.7 of 12 | 49 % / 91 % |
| pack .anam (encode) | encoder | 1.6 s | 0.08 GB | 0.05 GB | 0.9 of 12 | 0 % / 0 % |
| picture + voice (decode) | decoder | 317.4 s | 3.72 GB | 2.94 GB | 3.4 of 12 | 66 % / 100 % |

Reading it:
- **The decoder** takes 317 s for 100 frames, **3.2 s per frame** including model loading and the
  voice: about 79× slower than real time. It keeps the Iris Xe busy (average 66 %, peaks at
  100 %) and needs 3.7 GB of memory. On the whole 41 s clip it ran at 2.9 s per frame.
- **The encoder's cost is speech recognition.** Whisper pads every input to a 30 s window, so its cost is per window,
  not per second: about 4 min per window on this CPU with word times (large-v3-turbo), once for the transcript and once
  to check the decoded voice. Everything else in the encoder (face crop and motion, expressions, key photos, packing)
  takes 45 s for 4 s of video, about 11× slower than real time on this laptop, and most of that is loading models
  and Aletheia's self-check, which runs the generator on 1 frame in 10. The motion extractor itself runs at about
  0.1 s per frame. A live sender would use Whisper-small or a streaming recogniser and skip the self-check; the
  live browser app does its sender side in real time with MediaPipe.
- **Energy** was not measured with a meter. As an estimate, the i5-1335U is rated 15 W base power, so the decoder's
  317 s cost on the order of 15 W × 317 s ≈ 1.3 Wh for 4 s of video. On a T4 (70 W) at
  0.13 s per frame the same 100 frames would cost about 0.25 Wh.
- **Model sizes**: see 12.1. Everything on the receiver fits in about 0.9 GB of weights (generator 421 MB, Mimi 367 MB,
  the rest small).

### 12.3 Free cloud GPU (Kaggle, NVIDIA Tesla T4)

To answer "would a real GPU make it real time?", the same decoder ran in a free Kaggle notebook
(`kaggle/anamnesis_gpu_decode.ipynb`) on an NVIDIA Tesla T4 (16 GB). The raw numbers are in
`results/compute/gpu_kaggle_t4.json`.

| Generator run | Time per 512×512 frame | Frames per second |
|---|---|---|
| ONNX Runtime, CUDA, fp32 (our exported model) | 325 ms | 3.1 |
| Full `decode.py` (generator + stitching + morph + encode) | 360 ms | 2.8 |
| PyTorch, fp32 (official weights) | 364 ms | 2.8 |
| **PyTorch, fp16 (autocast)** | **127 ms** | **7.9** |
| PyTorch, fp16, batches of 4 / 8 / 16 | 118 / 121 / 125 ms | 8.5 / 8.2 / 8.0 |
| Two T4s in parallel (estimated from one) | 127 ms | ~16 |

Batching does not help: the T4 is already saturated by one 512×512 frame (peak GPU memory 1.1 GB at batch 1, 7.4 GB
at batch 16). For comparison, the LivePortrait paper reports 12.8 ms per frame on an RTX 4090.

**Honest reading.** The free T4 is about 21× faster than the laptop's integrated GPU, but it is still about 3× short of
real-time 25 frames/s. Real time needs a consumer NVIDIA card of the RTX 3060 class or better, or a 12.5 frames/s
render with frames interpolated in between (a T4 pair reaches about 16 frames/s). We therefore report the photoreal
decoder as **offline** on our hardware, as the problem statement allows when documented. The live app has lighter
decoders: the bent photo and avatars in real time, and our own face network at 3 to 6 pictures a second (section 6.8).

### 12.4 Encoder vs decoder asymmetry

This is the opposite of a classic video codec, where the encoder does the hard search and the decoder is cheap.
Here the sender only measures (a few numbers per frame), and the receiver imagines the picture. That suits a phone
sending over a bad link to a stronger receiver, or archives that are rendered on demand.


## 13. Failure cases and limitations

| Case | What happens | Why | Mitigation now / later |
|---|---|---|---|
| Hands in front of the face | Without repair, hands are not drawn; the face shows through. | The generator only knows the face; the motion has no channel for hands. | Aletheia never picks a key photo with hands. The repair layer (6.2) sends the hand region as pixels: detector finds hands in 38 % of frames instead of 1.5 %, for 10.5 kb/s on this clip. Hands are softer than the face. |
| Head turned beyond ~45° | The face smears or flattens. | LivePortrait is trained on mostly frontal faces. | Aletheia sends a new key photo when error rises. |
| Hair flips, objects, lighting change | Lag until the next key photo. | The background and hair come from the photo. | Analysis by synthesis catches it within about 1–4 s. |
| Body | Moves only as the head drags it. | The generator warps around the face. | Live app draws shoulders separately. |
| Low voice bit rate | Words become wrong (e.g. "turning" heard as "still burning"). | Too few codebooks keep timbre but lose consonants. | Use 16 codebooks (section 10.3). |
| Whisper on silence | Invents sentences. | Known Whisper behaviour. | Voice-activity gate before Whisper. |
| Speed | 2.7 s per frame on Iris Xe; 11.5 s on CPU; 0.13 s on a free Kaggle T4. | 421 MB generator; a T4 is compute-bound at ~120 ms per 512×512 frame. | Offline here, allowed if documented (section 12). In calls our own network draws 3 to 6 pictures a second (section 6.8), still far from smooth video. |
| Words rung: misuse | Anyone who has a key photo and an 8 s voice sample could type words the person never said. | The words rung is, by design, a talking-head generator driven by text. | Four locks in `clone_words.py`: (1) it refuses to run without the speaker's consent file for that clip; (2) it refuses any voice sample other than the clip's own; (3) it runs with the network switched off, so the sample, model and output never leave the machine (no cloud voice service); (4) it writes nothing unless the inaudible Perth watermark is detected in the output (1.0 on the clone, 0.0 on the real voice). The player labels the rung "AI-cloned voice". The GPU notebook carries only photo and motion, no voice. Later: sign files with the sender's key. |
| Words rung: timing | Cloned speech follows its own pace; speech/silence rhythm matches 79 %. | Text-to-speech chooses its own durations. | Each phrase is time-fitted 0.8–1.3× to its word times. Later: per-word duration control. |
| Cartoon avatar: wrong look | The male/female estimate or hair length can be wrong (a dark hood was first read as long hair). | A 420 kB network and simple colour rules see one frame. | The estimate is shown with its confidence, never stored, and the receiver's menu overrides it; a hood beside the neck now limits the guess to medium hair. |
| No good GPU on our laptop | Every photoreal video (decoder, cartoon, ladder) had to be rendered offline: at that speed a 41 s clip (1,024 frames) takes about 46 minutes and the 12 s cartoon took about 14 minutes; we could not show LivePortrait live, tune it interactively or train larger models locally. | The laptop has an Intel Iris Xe and no NVIDIA GPU: 2.7 s per photoreal frame, 2.8 s per cartoon frame. | GPU work moved to free Kaggle T4s (7.9 frames/s decoding, all training). The live browser prototype was designed to need no GPU. With an RTX 3060-class card the decoder would run in real time (section 12.3). |
| One person, frontal | Other scenes are out of scope. | Constrained domain (section 9 of the problem statement). | n/a |

## 14. Future improvements

1. **A faster live face.** Our network draws 3 to 6 pictures a second in the browser (section 6.8); smooth video needs about 25. A smaller
   drawer alone lost too much sharpness, so the next steps are longer training for it and webcam-quality video, where the detail code failed.
2. **μ-law companding of expression values.** On calm clips, half the expression channels stay within ±0.007 of a
   ±0.24 range, so the uniform 8-bit step is coarser than their natural movement. A fixed G.711-style curve would give
   fine steps near zero at no extra side information (section 11).
3. **Adaptive voice rate**: fewer codebooks for silence and steady vowels, more for consonants.
4. **Hands as motion, not pixels**: the repair layer (6.2) sends hand pixels; MediaPipe hand landmarks as a second motion stream would cost far less once a generator can draw hands.
5. **Learned key-photo policy** and per-person fine-tuning (a small LoRA) for better turns.
6. **Lip reading as a check on the decoder.** An open lip reader (for example AV-HuBERT, ICLR 2022) could run on the original and on the
   rebuilt video. If it reads about as many words from both, the drawn mouth carries the speech. Today we measure only the timing (section 8).

### 14.1 Two new uses, and how far they are

Both are early experiments on recorded clips, made after the work in the rest of this report. Their code is not in the repository yet.

**Lecture mode.** In a recorded talk the slides stand still, so they are sent once, as a very short AV1 video in which each slide is predicted from
the one before. The speaker and the voice use the codec of this report. A check compares every detailed block of every slide with the original and
picks the strongest compression that passes it. On the two talks compared so far, AV1 needed about three times our bytes for slides as sharp; at that size its speaker looked better than ours. Words and slides can be searched in the file. Open: a sharper speaker, and no viewer has judged it yet.

**Flight mode.** A drone often has a weak link just when its pictures matter most, for example over a flood. The idea of one photo and a few motion numbers
carries over: the file holds a clear view every few seconds and a coarse net of 17 × 10 points that says how the view moved, three times a second. The
receiver bends the last view (and, for a recording, also the next one) into every picture between. On 24 s of a real flood flight at 720p and 30 pictures a
second, this took 31.8 kb/s with a view every 6 s, and 28.8 kb/s with a view every 3 s when only past views were allowed. AV1, pushed as low as it would go at the same size and speed, used 57 kb/s: against our 34 kb/s version (a view every 3 s, past and next) it looked worse on a perceptual score (LPIPS 0.45 against 0.40) and slightly better on raw pixel error (PSNR 28.6 against 27.8 dB).
Every pixel was really seen by the camera, only a little earlier or later. Open: things that move by themselves (cars, people) are not followed, forest turns soft,
encoding takes about four times the clip's length on our laptop, and it has run on one recording and never on a drone. Next we want the sender to recognise
roads, buildings and water and spend its bytes there. Sending only new ground and moving objects is known from research on aerial video
(Meuel et al., arXiv 1801.06442), and semantic links for drones are an active field (for example arXiv 2602.10482); what we add is one file format and one way of checking for faces, lectures and flights.

![A flood filmed by a drone: original on the left, rebuilt on the right](flight_mode.jpg)

*Left: the camera. Right: rebuilt from the file (past and next view every 3 s, 34 kb/s). Footage: Larry Epling, CC BY 3.0, scaled down; the right half is our reconstruction.*

### 14.2 Which parts could be trained next

We went through every stage of the pipeline and asked whether training a model of our own would help.

| Part | Now | Could be trained | Worth it? |
|---|---|---|---|
| Face motion code | face tokens v3, **trained by us** on 4.9 h (6.3) | more people: the split by person is done (6.3), and real-world video is still the weakest part | maybe; it wins only below about 0.6 kb/s, above that our arithmetic-coded motion is better |
| Voice-token storage | prior for all 16 codebooks, **trained by us** (11.6, 11.7) | more speakers and noisier recordings: the new model was weak on the first codebook of our own voice | maybe; most of the lossless saving is taken |
| Lips from voice (`lips.py`) | ridge regression, **fitted per speaker** in seconds | a small network on many speakers | maybe; the ridge model already works per call |
| Lost-packet guessing | **trained** prior, lost to "hold the last frame" (6.3) | — | no, the simple method won |
| Film-style cartoon | **trained by us**: 4.4 M network distilled from SD-Turbo, 2.6 s in the browser (6.5) | — | done; per-frame restyling still left seams |
| Live cartoon mouth | warped texture, teeth approximate | a small mouth-inpainting network | still open; restyled samples did not solve it (6.5) |
| Face generator | LivePortrait offline; in calls a smaller one **trained by us** (6.8) | webcam-quality video in the training set | yes, the clearest next step |
| Speech recognition, voice tokens, voice clone | pretrained Whisper, Mimi, Chatterbox | — | no; these are large and already better than we could train |

Section 6.10 lists every training run, with the ones that did not help.

## 15. Conclusion

Anamnesis sends **what happens**, not pixels: who the person is (a key photo), how they move (69 numbers per frame),
what they say and how it sounds (speech tokens), the words, and named events. A generative decoder rebuilds the video
from that alone. On a 41 s talking clip the whole file is **23.9 kB (4.7 kb/s, voice included)**,
about 3,880× smaller than the camera's recording (40.9 kB in version 1 of the format), and the rebuilt clip keeps:

- **identity**: no frame falls below the same-person threshold (SFace, mean 0.85);
- **expression and pose**: expression correlation 0.97, yaw 0.997, pose error under 0.6°;
- **continuity**: zero sudden jumps; ghost-free key-photo changes (optical-flow morph);
- **sync**: mouth and voice within one frame (+40 ms);
- **speech**: decoded-voice word error 14.9 %, against 7.9 % for the original microphone.

On a **public benchmark** (RAVDESS, four speakers never seen in training, section 10.4) the video costs **3.8 kb/s**,
4.5× less than the lowest rate AV1 could reach (17 kb/s), with better identity (0.93 vs 0.91) and texture (DISTS),
though AV1 still scores better on LPIPS and PSNR. A motion vocabulary we trained ourselves (face tokens) brings the
video to 1.8 kb/s at lower expression accuracy (section 6.3).

The same file supports three decoders (the semantic ladder, section 6.1), so a receiver can trade fidelity for bits
down to the words alone, and every rung is measured. The honest limits are compute and scope: the photoreal decoder
runs offline on our laptop (2.7 s per frame) and at 7.9 frames/s on a free T4, so real time needs an RTX 3060-class
GPU; the face is modelled, hands are sent as small pixel patches (section 6.2), and large turns still smear. In our
small blind test viewers picked the real camera in 14 of 15 answers, so side by side the picture does not yet pass for
the camera; the voice was rated 3.75 of 5 against 4.25 for the original and 2.0 for Opus at 6 kb/s (section 10.2). The live browser app shows the same idea in a call
between two devices, with a face network we trained ourselves and a meter that checks the drawn face against the camera (sections 6.8 and 6.9).

The ideas were borrowed across fields: analysis by synthesis from speech coding (CELP), discontinuous transmission
and companding from telephony (DTX, G.711), dead reckoning from multiplayer games, FACS from psychology, optical flow
from computer vision, and Shannon and Weaver's separation of the semantic and technical levels of communication.

### 15.1 The problem statement's research questions, answered

| Question (section 20 of the problem statement) | Our answer | Where |
|---|---|---|
| What is essential to keep the experience? | One sharp photo, the head and face motion, and the voice with its tone. The words alone keep who and what, but not how the person moved. | 6.1 |
| What can be discarded? | Every other frame's pixels, room texture, camera noise, and motion too small to see. | 4, 11.2 |
| How does size affect quality? | Motion from 1.96 down to 0.94 kb/s raises the median pose error only from 0.09° to 0.15°. A voice under 2.2 kb/s loses words: 10.9 % errors become 20.8 % at 1.1 kb/s. | 10.3, 11.2 |
| How should key photos adapt to the scene? | Send one only when the decoder's own result drifts from the camera. The calm clips need one, the hard clip three instead of twelve. | 7 |
| Can past and future context help? | Yes. The encoder looks up to 3 s ahead for the best key photo, and the decoder morphs from the old photo to the new one: no sudden jumps in three clips. | 7 |
| How should motion be described? | As 69 numbers per frame, sent only when they change. Learned face tokens are better only below about 0.6 kb/s. | 4, 6.3 |
| How much does extra metadata help? | Words and events do not sharpen the picture. They cost about 0.12 kb/s and add captions, search and the lowest level. | 4, 6.1, 6.7 |
| Encoding or decoding: what costs more? | Drawing the picture: 317 s for a 4 s piece, against 45 s for all of the encoder except speech recognition. Recognition with the large model on a CPU adds 489 s. | 12.2 |
| Where is the practical trade-off? | On a laptop, the small live network: 3 to 6 pictures a second at nearly LivePortrait's error on unseen people. With a graphics card, the offline decoder: 7.9 a second on a free T4. | 6.8, 12.3 |
| Can one representation serve several decoders? | Yes: three levels of the same file, plus the cartoon and 3D characters. | 6.1, 6.4, 6.5 |

---

### Reproduce

See `genai/README.md` (offline GenAI codec) and `README.md` (live app). All models are free and open:
LivePortrait (MIT), Mimi (CC-BY 4.0), Whisper (MIT), YuNet and SFace (OpenCV zoo), MediaPipe (Apache 2.0),
WavLM-plus-sv (MIT, used only for the speaker-similarity metric), Ditto (Apache 2.0, the voice and words rungs), Chatterbox (MIT, the cloned voice of the words rung).
The command for each step is listed in `genai/README.md`; the GPU numbers in `results/compute/gpu_kaggle_t4.json` (notebook: `kaggle/anamnesis_gpu_decode.ipynb`); the public benchmark in `kaggle/anamnesis_train_face_tokens.ipynb` and `kaggle/public_benchmark/anamnesis_benchmark_standard.ipynb`, raw results in `results/`.
