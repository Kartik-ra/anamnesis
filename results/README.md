# Results

Measured numbers behind the report and the slides. Every file here was written by the scripts in `genai/` or by the
Kaggle notebooks in `kaggle/` and `colab/`. Transcripts of the team's speech are not included; the videos are in [`demo/`](../demo/README.md).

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
| Face tokens v1 | motion 0.12–0.5 kb/s (codec 2.09); identity 0.88 on unseen people; expression correlation 0.68 | yes, lowest rung | `training/face_tokens_v1_eval.json` |
| Face tokens v2 | head angle 0.09° (v1 about 3°); 1.0–1.3 kb/s; expression correlation 0.48 | no | `training/face_tokens_v2_eval.json` |
| Cartoon network (4.4 M, distilled from SD-Turbo on 10,000 FFHQ faces) | close to the teacher on 300 held-out faces; 2.6 s per cartoon in the browser | yes, live app | `training/cartoon_network_student_vs_teacher.jpg` (columns: input, ours, SD-Turbo) |

The FFHQ faces in the cartoon image are from NVIDIA's FFHQ dataset (CC BY-NC-SA 4.0).

## Talking clip (41 s, one speaker)

| What | Result |
|---|---|
| Whole file, voice included | 40.9 kB = 8.0 kb/s |
| Identity, frames below the same-person threshold | 0 % |
| Expression correlation / head-pose error | 0.97 / under 0.6° |
| Lip sync | +40 ms (one frame) |
| Voice (Mimi, 16 codebooks) | 2.2 kb/s, speaker similarity 0.99 |

Files: `talking_clip/metrics.json`, `compare.json` (same bytes against AV1), `voice_sweep.json` (4–32 codebooks),
`lips.json`.

## Hard clips and the repair layer

`stress_clips/clip1_metrics.json` (hands over the face, hair flips), `clip1_repair_layer.json` (hands visible in 38 %
of frames instead of 1.5 %), `clip2_metrics.json`, `clip2_rate_tradeoff.json` (rate against quality sweep).

## Compute

`compute/gpu_kaggle_t4.json` (7.9 frames/s on a free T4), `compute/compute_profile.json` (memory and time per stage on
the laptop), `compute/background_blur.json` (blur makes the key photo 20–41 % smaller).
