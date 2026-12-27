# Anamnesis: the semantic codec (offline GenAI pipeline)

A talking-person clip becomes one small `.anam` file holding **meaning, not pixels**:

| Layer | What it says | Typical size |
|---|---|---|
| `PHOT` key photos (AV1 stills) | who the person is, what the room looks like | 4–10 kB each, 1 to 3 per clip |
| `MOTN` motion stream | how the head and face move: 69 numbers per frame (pose, position, scale, 63 expression offsets) | 0.9–1.2 kb/s on unseen people (2.5–3.3 in version 1) |
| `VOIC` voice tokens (Mimi, 16 codebooks) | what is said and how it sounds | 2.2 kb/s, about 1.6 with the voice prior |
| `WORD` transcript with word times (Whisper) | the words, for captions and search | ~0.05 kb/s |
| `EVNT` events | "looks left 9.2–10.0 s", "nods", "says: …" | ~0.05 kb/s |

The 41 s talking test clip fits in **23.9 kB, i.e. 4.7 kb/s with the photo and the voice** (the camera's own file is 92.9 MB).
That is version 2 of the format with our voice prior (27.1 kB, 5.3 kb/s without it). Version 1 files (40.9 kB, 8.0 kb/s) still open.
The decoder opens nothing but this file (and the model weights).

## The three parts (names from the proposal)

- **Mneme, the encoder** (`extract.py`, `audio.py`, `aletheia.py`, `encode.py`) reads the camera clip, measures the
  face's motion with LivePortrait's motion network, turns the sound into voice tokens and a transcript,
  and writes the `.anam` file.
- **Aletheia, the verifier** (`aletheia.py`) runs the decoder inside the encoder on 1 frame in 10
  (analysis by synthesis). When the generated frame keeps drifting from the camera (hair changed, light changed),
  it sends a new key photo. A key photo is only taken from a sharp frame with no hands or raised arms in it,
  because the photo is frozen into every frame that follows. A calm talk keeps 1 photo; a messy clip gets 2–3.
- **Eikon, the decoder** (`decode.py`) paints every frame with LivePortrait from the current key photo plus that
  frame's 69 numbers, morphs for 0.5 s along optical flow (DIS) when a new photo starts, so faces never double, regenerates the voice with Mimi, and writes an mp4
  with sound and captions.

## Run

Set up once (Python 3.12, with [uv](https://docs.astral.sh/uv/); about 1 GB of models, checked by SHA-256):

```powershell
cd genai
uv venv --python 3.12 .venv-audio
uv pip install --python .venv-audio -r requirements.txt
.venv-audio/Scripts/python get_models.py
```

On Linux and macOS the interpreter is `.venv-audio/bin/python`. Whisper and Mimi are downloaded on first use.
Then, from `genai/`:

    P=.venv-audio/Scripts/python
    $P extract.py <video.mp4> runs/<name> [seconds]   # face crop + motion per frame
    $P audio.py <video.mp4> runs/<name> [16]          # voice tokens (16 codebooks) + transcript (Whisper large-v3-turbo)
    $P expressions.py runs/<name>                     # smile / raised brows / eyes / mouth per frame (MediaPipe)
    $P aletheia.py runs/<name>                        # choose key photos (analysis by synthesis)
    $P encode.py runs/<name>                          # -> runs/<name>/clip.anam
    $P anam.py inspect runs/<name>/clip.anam          # read the representation as text
    $P anam.py search runs/<name>/clip.anam <words>   # find a moment without decoding video
    $P sign.py keygen                                 # once: your permanent key, kept in your user folder
    $P sign.py sign runs/<name>/clip.anam             # last step: any later change breaks the signature
    $P sign.py trust <name> <public key>              # someone's key, received from them directly
    $P sign.py verify runs/<name>/clip.anam           # verified / unknown key / unsigned / invalid
    $P decode.py runs/<name>/clip.anam                # -> clip.decoded.mp4 (from the .anam only)
    $P event_check.py runs/<name> [frames_dir]        # do smiles, nods and turns survive? -> event_check.json
    $P metrics.py runs/<name> [frames_dir]            # -> metrics.json (or metrics_<dir>.json for other frames)
    $P compose.py runs/<name> --anam                  # side by side: original | Anamnesis | AV1 given the same bytes

Options of `encode.py`: `--voice-prior` (same voice, 28 % fewer voice bytes on our clip) and `--tokens 4|8` (learned face tokens
for very thin links). Both need weights that are not in this repository (see [the note](../README.md#trained-weights-and-licence)): `models/voice_prior_q4.pt`, `voice_prior_q16.pt` (`voice_prior_q8.pt` for 8 codebooks) and
`face_tokens_v3.pt`, trained by the notebooks in `../kaggle/codec_v2/`.
`demo/anam_file/talk.anam` uses the voice prior: inspecting, searching and verifying it work without the weights, decoding its voice needs them.

Tests (from the repository root): `genai/.venv-audio/Scripts/python -m unittest discover -s tests`

Experiments and the semantic ladder:

    $P compare_files.py runs/<name> 16 out.json a=clip.anam b=other.anam   # score files on the same frames
    $P tradeoff.py runs/<name>                        # motion rate vs error sweep -> tradeoff.json
    $P voice_sweep.py runs/<name>                     # voice codebooks vs word error / speaker similarity
    $P voice2motion.py runs/<name> <voice.wav> <out.npy>   # face motion from voice (Ditto, third_party/ditto)
    $P tts_words.py runs/<name> <out.wav>             # words-only rung: speak the transcript on its timeline
    .venv-tts/Scripts/python.exe clone_words.py runs/<name> <voice_sample.wav> <out.wav>   # same, in the speaker's cloned voice (Chatterbox; Python 3.11 venv: uv venv --python 3.11 .venv-tts && uv pip install chatterbox-tts "setuptools<81")
    $P eval_clone.py runs/<name> name=a.wav ...       # speaker similarity, word error and rhythm of words-rung voices
    $P ladder.py runs/<name> <rung> <motion.npy> <voice.wav> --start S --len L   # render one rung
    $P lips.py runs/<name>                            # voice -> lips by ridge regression (a negative result)

For the app, report and Kaggle:

    $P make_blind.py runs/<name> <start> <len> …      # clips for the app's blind test
    $P make_voice.py runs/<name> [start] [len]        # blind voice rating clips for the app
    $P publish_ladder.py runs/<name>                  # ladder videos + their rates for the app
    python make_kaggle.py runs/<name>/clip.anam       # ../kaggle/anamnesis_gpu_decode.ipynb (decoder + GPU benchmark)

## Evaluation (`metrics.py`, following section 12 and 14 of the problem statement)

- **Representation**: bytes per layer, kb/s.
- **Identity**: SFace face-recognition similarity between each generated frame and the real one. Frames under
  OpenCV's same-person threshold count as identity glitches.
- **Motion truth**: head pose and expression are re-read *from the generated video* and compared with what the
  sender did.
- **Continuity**: the flicker ratio (frame-to-frame change, generated vs real), plus a count of sudden jumps.
- **Lip sync**: the delay at which mouth opening in the generated video best matches the loudness of the decoded voice.
- **Speech**: the word error rate of the decoded voice, as heard by Whisper, against the original transcript.

## Speed (measured)

| Stage | Where | Time |
|---|---|---|
| Motion extraction (encoder) | laptop | ~0.1 s/frame |
| Voice tokens, 41 s of audio (encode / decode) | laptop CPU | 1.9 s / 2.7 s |
| Transcript, Whisper large-v3-turbo with word times, 41 s | laptop CPU | 9.5 min (Whisper small: ~1.3 min) |
| Face motion from voice (Ditto, 50 diffusion steps), 41 s | laptop CPU | 2.3 min |
| Generator | laptop, Iris Xe (DirectML) | 2.7–3.3 s/frame |
| Generator | laptop, CPU only | ~11.5 s/frame |
| Generator, ONNX Runtime CUDA | Kaggle, NVIDIA T4 | 325 ms/frame |
| Generator, PyTorch fp16 | Kaggle, NVIDIA T4 | **127 ms/frame = 7.9 frames/s** |

Live photoreal decoding needs at least an RTX 3060-class NVIDIA GPU at the receiver (a free T4 is ~3× too slow).
On this laptop the pipeline runs offline, which the problem statement allows as long as it is documented.
Raw numbers: `../results/compute/gpu_kaggle_t4.json`.

## Models (downloaded to `models/`, not committed)

| Model | Use | Licence |
|---|---|---|
| LivePortrait ONNX (`huggingface.co/warmshao/FasterLivePortrait`) | motion extractor, appearance, stitching, generator | MIT |
| Mimi (`kyutai/mimi`) | voice tokens | CC-BY 4.0 |
| Whisper large-v3-turbo / small (`openai/…`) | transcript (turbo default; small for the voice sweep) | MIT |
| WavLM base-plus SV (`microsoft/wavlm-base-plus-sv`) | speaker similarity in the voice sweep | MIT |
| MediaPipe face landmarker | expression events | Apache 2.0 |
| Ditto (`digital-avatar/ditto-talkinghead`, in `third_party/ditto`) | face motion from voice (ladder) | Apache 2.0 |
| YuNet, SFace (OpenCV zoo) | face box, identity metric | MIT / Apache 2.0 |
| MediaPipe hand landmarker | keeps hands out of key photos | Apache 2.0 |

Public benchmark (GPU, public data only): `public_data.py` (RAVDESS motion and test calls), `face_tokens.py train|eval`
(learned motion tokens + transformer prior), `bench_public.py` (Anamnesis vs H.264/H.265/AV1, LPIPS/DISTS/PSNR/identity),
`plot_bench.py <png> <summary.json…>` (rate-quality chart). `make_gpu_notebooks.py` packs them into the Kaggle notebooks.

LivePortrait's custom GridSample3D op is rewritten to the standard ONNX GridSample by `fix_gridsample.py`.

## Known limits

- **Hands in front of the face are not generated by the face model.** `repair.py <run>` adds them back as small AV1 pixel patches (chunk `PTCH`, decoded by `decode.py`); other objects are still not drawn.
- **Head turns beyond about 45° degrade.**
- **The body moves only as much as the head drags it.**
- **The background is fixed to the key photo.**

## Film-style cartoon (optional)

    python toon.py serve                       # local helper for the live app's "Film-style cartoon" (127.0.0.1:8790)
    python toon_video.py runs/<name> 12        # offline: cartoon of the key photo, animated by the real motion

Uses SD-Turbo (2.6 GB download on first run, about 3 GB of memory). Pictures are processed on this machine only.

The live app now uses our own trained cartoon network first (`live/public/models/toon_student.onnx`, 17 MB,
runs in the browser on WebGPU, about 2.6 s); the helper above is only a fallback. To rebuild the ONNX file from
the Kaggle weights:

    python export_toon_student.py models/toon_student.pt ../live/public/models/toon_student.onnx
