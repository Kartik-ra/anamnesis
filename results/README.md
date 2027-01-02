# Results

Measured numbers behind the report and the slides. Every file here was written by the scripts in `genai/` or by the
notebooks in `kaggle/`. Transcripts of the team's speech are not included; the videos are in [`demo/`](../demo/README.md).

## Public benchmark (RAVDESS, 4 speakers never seen in training, 22,735 frames)

![Rate against quality](public_benchmark/bench_public.png)

| Method | kb/s | LPIPS ↓ | DISTS ↓ | Identity ↑ |
|---|---|---|---|---|
| **Anamnesis** (key photo counted) | **3.8** | 0.149 | **0.061** | **0.932** |
| AV1, lowest rate it reached | 17.2 | **0.115** | 0.103 | 0.914 |
| H.265, lowest rate it reached | 23.4 | 0.131 | 0.121 | 0.836 |
| H.264 at its lowest | 8.5 | 0.599 | 0.526 | 0.488 |

AV1 still wins on LPIPS and PSNR (32 dB against our 17.6 dB): a generator redraws the face instead of copying pixels.

Files: `public_benchmark/bench_summary_ours.json`, `public_benchmark/bench_summary_standard.json`.

## Models we trained (free Kaggle T4 GPUs, public data only)

| Model | Result | Used? | File |
|---|---|---|---|
| Face tokens v1 | motion 0.12–0.5 kb/s (codec 2.09); identity 0.88 on unseen people; expression correlation 0.68 | replaced by v3; used in the public benchmark | `training/face_tokens_v1_eval.json` |
| Face tokens v2 | head angle 0.09° (v1 about 3°); 1.0–1.3 kb/s; expression correlation 0.48, because a loader bug left it only a handful of clips | no | `training/face_tokens_v2_eval.json` |
| Face tokens v3 (4.9 h: RAVDESS, HDTF, CelebV-HQ) | expression correlation 0.885 at 8 levels, 0.786 at 4, on 3 unseen RAVDESS actors (also used to pick the checkpoint) | optional, thin links | `training/face_tokens_v3_eval.json` |
| Face tokens v3, trained again with people kept apart (242 train, 28 choose, 49 test) | expression correlation 0.872 at 8 levels (0.41 kb/s), 0.772 at 4 (0.21 kb/s), on 49 unseen people or videos; a bigger network scored 0.821 | no, test of the design; the weights in use did better on our clip (`codec_v2/face_tokens_old_vs_retrained.json`) | `training/face_tokens_held_out_people.json` |
| Voice-token prior, codebooks 1–4 (LibriSpeech) | estimated 6.3 bits per token instead of 11 | optional | `training/voice_prior_q4_eval.json` |
| Voice-token prior, 16 codebooks (LibriTTS, 37.4 h) | 9.1 bits per token instead of 11; 17 % smaller on 1,000 clips of unseen speakers. In use for codebooks 5–16; with the model above, our clip's voice layer is 28 % smaller, losslessly | optional | `training/voice_prior_q16_eval.json`, `codec_v2/voice_prior_split.json` |
| Voice-token prior, 8 codebooks (LibriSpeech) | estimated 8.0 bits per token instead of 11 | only for 8-codebook voices | `training/voice_prior_q8_eval.json` |
| Live face drawer (5.0 M parameters, HDTF; 20.0 h) | 600 pictures of unseen people: LPIPS 0.0919, PSNR 25.7 dB; LivePortrait 0.0876, 25.5 dB; still photo 0.1178, 23.7 dB. On our webcam clip 0.193, still photo 0.239 | yes, live call | `training/live_face_drawer.json`, `training/live_face_webcam.json` |
| Live motion reader (5.5 M parameters) | head angle error 0.83°, lip correlation 0.84, expression correlation 0.81 on 15,550 pictures of unseen people | yes, live call | `training/live_motion_reader.json` |
| Detail code, 2 bytes per picture (8.0 h) | unseen people: LPIPS 0.0765, mouth 0.0742 (LivePortrait 0.0840, 0.0909). Our webcam clip: mouth 0.215, worse than 0.182 without it | optional, off | `training/live_face_detail_code.json`, `training/live_face_webcam.json` |
| Lighter live face (1.6 M parameter drawer, 5.5 h) | unseen people: LPIPS 0.1033, mouth 0.1188 (network in use 0.0932, 0.1002; LivePortrait 0.0876, 0.0936) | no | `training/live_face_light.json` |
| Voice to face (three networks) | lip correlation 0.265 live, 0.356 offline, 0.219 smallest, on 456 clips | no | `training/voice_to_face.json` |
| Cartoon network (4.4 M, distilled from SD-Turbo on 10,000 FFHQ faces) | close to the teacher on 300 held-out faces; 2.6 s per cartoon in the browser | yes, live app | `training/cartoon_network_student_vs_teacher.jpg` (columns: input, ours, SD-Turbo) |

The FFHQ faces in the cartoon image are from NVIDIA's FFHQ dataset (CC BY-NC-SA 4.0).

## Version 2 of the file format

Same clip, same 64 frames painted from each file and compared with the camera.

| File | Size | kb/s, all-in | LPIPS ↓ | DISTS ↓ | Identity ↑ | Pose error ↓ | Expression corr. ↑ |
|---|---|---|---|---|---|---|---|
| Version 1 | 40,921 B | 7.99 | 0.223 | 0.101 | 0.854 | 0.34° | 0.970 |
| **Version 2** | 27,088 B | 5.29 | 0.217 | 0.100 | 0.857 | 0.36° | 0.976 |
| **Version 2 with the voice prior** (used in the videos; picture as version 2, voice bit-for-bit the same) | **23,943 B** | **4.68** | 0.217 | 0.100 | 0.857 | 0.36° | 0.976 |
| Version 2, face tokens at 8 levels, voice prior | 22,508 B | 4.40 | 0.231 | 0.104 | 0.847 | 0.35° | 0.940 |
| Version 2, face tokens at 4 levels, voice prior | 21,228 B | 4.15 | 0.238 | 0.105 | 0.832 | 0.57° | 0.891 |

Files: `codec_v2/talking_clip_v1_vs_v2.json`; `codec_v2/motion_held_out.json` (motion layer on people the coder never saw).

## What an outside AI judge said

GPT 6.3 Astra, blind: 212 pictures of 21 public speakers never used in training, 1,908 questions. AV1 had at least as many bytes as
we did. Share of answers that equal the answer for the camera picture, with 95 % ranges:

| Shown to the judge | All four | Head | Eyes | Mouth | Expression |
|---|---|---|---|---|---|
| The camera a second time (the best possible) | 98.3 % (97.5–99.2) | 97.6 | 99.1 | 98.6 | 98.1 |
| **Anamnesis, offline decoder** | **91.1 %** (88.8–93.5) | 94.3 | 96.2 | 88.6 | 85.3 |
| **Anamnesis, live-call network** | **90.9 %** (88.2–93.6) | 97.6 | 91.9 | 89.1 | 84.8 |
| AV1, 25 % more bytes | 88.0 % (85.0–91.2) | 96.2 | 87.2 | 83.9 | 84.8 |

| Chosen over AV1 | Clearer photograph | Same moment as the camera |
|---|---|---|
| **Anamnesis, offline decoder** | **100 %** (422 of 422) | **76.1 %** (68.5–82.6) |
| **Anamnesis, live-call network** | **99.5 %** (98.6–100) | 58.9 % (51.3–66.3) |

Expression survives about as well as in AV1 (the ranges overlap); the picture is clearer. File: `ai_judge/ai_judge.json`; details in the
report, section 10.2.

## What viewers said

"Which one is real?", side by side: 15 answers, the real camera was picked 14 times and one viewer was fooled (7 %, 95 %
interval 1–30 %). Voice naturalness from 1 to 5, four ratings: original 4.25, Anamnesis 3.75, Opus at 6 kb/s 2.0; the two
new listeners rated our voice equal to the original. A small sample, mostly from the first pilot. File:
`viewer_test/answers.json`; details in the report, section 10.2. A later informal test with 10 people (totals only, no file): 9 preferred our
voice to Opus, 4 could not tell the video from the camera, the others noticed the neck.

## Voice against published codecs (LibriTTS test-clean, 1,000 clips)

| Codec | kb/s | ViSQOL ↑ | STOI ↑ | UTMOS ↑ |
|---|---|---|---|---|
| UMelCodec (published) | 0.325 | **3.80** | 0.86 | n/a |
| P2PSynCodec (published) | 0.50 | 3.476 | 0.823 | 3.947 |
| FocalCodec 25 Hz (public model) + our entropy model | **0.292** | 3.51 | 0.835 | 4.11 |
| Mimi, 16 codebooks + our entropy model (the voice in our file) | 1.828 | 4.25 | 0.947 | 3.89 |

Equal quality to P2PSynCodec with 42 % less data; UMelCodec is not beaten. Full table: report, section 11.7;
`training/voice_libritts_test_clean.json`.

## Talking clip (41 s, one speaker, version 1)

| What | Result |
|---|---|
| Whole file, voice included | 40.9 kB = 8.0 kb/s |
| Identity, frames below the same-person threshold | 0 % |
| Expression correlation / head-pose error | 0.97 / under 0.6° |
| Lip sync | +40 ms (one frame) |
| Voice (Mimi, 16 codebooks) | 2.2 kb/s, speaker similarity 0.99 |

`talking_clip/event_check.json`: events on the camera frames against events on the rebuilt frames, three clips: 13 of 13 kept, 4 extra.

Files: `talking_clip/metrics.json`, `compare.json` (same bytes against AV1), `voice_sweep.json` (4–32 codebooks),
`lips.json`.

## Hard clips and the repair layer

`stress_clips/clip1_metrics.json` (hands over the face, hair flips), `clip1_repair_layer.json` (hands visible in 38 %
of frames instead of 1.5 %), `clip2_metrics.json`, `clip2_rate_tradeoff.json` (rate against quality sweep).

## Compute

`compute/gpu_kaggle_t4.json` (7.9 frames/s on a free T4), `compute/compute_profile.json` (memory and time per stage on
the laptop), `compute/background_blur.json` (blur makes the key photo 20–41 % smaller).
