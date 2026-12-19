# Demo: see Anamnesis working

Start with **[anamnesis_cinematic_film.mp4](anamnesis_cinematic_film.mp4)** (1 min 54 s): a short film. During a
monsoon, a health worker in a remote village calls a district doctor; the ordinary call collapses, and Anamnesis keeps the
conversation going. Hindi dialogue with English subtitles, English narration. The village, clinic and hospital are
dramatised (AI-generated, labelled on screen); the codec footage and every number are real. How it was made:
[film2/PRODUCTION_REPORT.md](film2/PRODUCTION_REPORT.md), screenplay: [film2/SCREENPLAY.md](film2/SCREENPLAY.md).

Then **[anamnesis_film.mp4](anamnesis_film.mp4)** (2 min 41 s, narrated walkthrough). A field engineer at a remote wind farm
needs the control room, and the network is thin. The wind farm and control-room scenes are dramatised: generated with
the open LTX-Video model on a free Colab GPU and labelled "AI-generated" on screen. Every shot of the codec working
is a real recording, and every number comes from `results/`. How it was made: [film/PRODUCTION_PLAN.md](film/PRODUCTION_PLAN.md). The person in the videos is a
team member, recorded with consent.

| Watch | Length | What it shows |
|---|---|---|
| [anamnesis_cinematic_film.mp4](anamnesis_cinematic_film.mp4) | 1:54 | Short film: the monsoon call that fails, then Anamnesis; what crosses the link; camera against Anamnesis against AV1; the six live modes; the film-style cartoon; the benchmark (AV1 wins LPIPS, shown); the logo |
| [anamnesis_film.mp4](anamnesis_film.mp4) | 2:41 | Dramatised wind-farm story; what the `.anam` file carries; the photoreal decoder against AV1; the film-style cartoon; the live call (4 kb/s, 40 % loss, blur, cartoon, 3D avatar, 3D head); the benchmark (AV1 wins LPIPS and PSNR, shown); the ladder; our GPU limit |
| [how_it_works.mp4](how_it_works.mp4) | 3:36 | Earlier walkthrough with a synthetic voice. The idea, the `.anam` file, the architecture, the ladder, the benchmark, then the live call: start, 4 kb/s link, 40 % packet loss, background blur, film-style cartoon, 3D cartoon avatar, 3D head, end call |
| [anamnesis_demo.mp4](anamnesis_demo.mp4) | 2:17 | The GenAI decoder: original camera against the photoreal reconstruction from the 40.9 kB file, with the voice regenerated from tokens, then the semantic ladder |

## The live call, step by step

Recorded from the running app (`live/`, test clip 3), at 12 frames per second. The rate under the receiver is what
Anamnesis actually sent; the ordinary call (VP8) runs on the same simulated link.

| | |
|---|---|
| ![Start call](screens/1_start_call.jpg) **1 · Start call.** One key photo once, then about 70 numbers a frame. On a good link Anamnesis also uses spare bandwidth for extra face detail. | ![4 kb/s](screens/2_link_4kbps.jpg) **2 · Link squeezed to 4 kb/s.** The ordinary call breaks into blocks; Anamnesis keeps moving at about 3.4 kb/s. |
| ![Packet loss](screens/3_packet_loss_40.jpg) **3 · 40 % packet loss.** The receiver predicts the motion between packets (dead reckoning). | ![Blur](screens/4_blur_background.jpg) **4 · Blur background.** Blurred before encoding; the key photo gets 20–41 % smaller. |
| ![Film-style cartoon](screens/5_film_style_cartoon.jpg) **5 · Film-style cartoon.** Our trained network repaints the key photo on the sender in about 2.6 s; about 1–3 kb/s after that. | ![3D cartoon avatar](screens/6_3d_cartoon_avatar.jpg) **6 · 3D cartoon avatar.** 14 bytes about the look, then only expressions (about 2 kb/s). |
| ![End call](screens/7_end_call.jpg) **7 · End call.** Camera, microphone and both streams stop; nothing more is sent. | |

## The GenAI decoder (offline, photoreal)

| File | What it shows |
|---|---|
| [genai_decoder/talking_with_voice.mp4](genai_decoder/talking_with_voice.mp4) | 41 s talking clip. Left: camera (never sent). Middle: Anamnesis from the 40.9 kB file, 8.0 kb/s with the voice. Right: AV1 asked for the same bytes; it could not go below 21 kb/s and still smears |
| [genai_decoder/silent_looking_around.mp4](genai_decoder/silent_looking_around.mp4) | 32 s silent clip with large head turns: one photo and motion at 3.5 kb/s against AV1 with the same total bytes |
| [genai_decoder/repair_layer_hands.mp4](genai_decoder/repair_layer_hands.mp4) | the face generator cannot draw hands; the repair layer sends real pixels only where and while hands move (hands visible in 38 % of frames instead of 1.5 %) |
| [genai_decoder/film_style_cartoon.mp4](genai_decoder/film_style_cartoon.mp4) | 12 s film-style cartoon (SD-Turbo, 2.8 s per frame offline) driven by the same motion and voice; only the cartoon is ever sent |

## One file, three decoders (the semantic ladder)

The same `.anam` file played with fewer layers each time:

| File | Rate | What the receiver gets |
|---|---|---|
| [semantic_ladder/1_full_8.0kbps.mp4](semantic_ladder/1_full_8.0kbps.mp4) | 8.0 kb/s | photo, motion, voice, words |
| [semantic_ladder/2_voice_only_5.2kbps.mp4](semantic_ladder/2_voice_only_5.2kbps.mp4) | 5.2 kb/s | photo and voice; the face motion is generated from the voice (Ditto) |
| [semantic_ladder/3_words_only_0.43kbps.mp4](semantic_ladder/3_words_only_0.43kbps.mp4) | 0.43 kb/s (3.41 kb/s with the one-time photo and 8 s voice sample) | words only, spoken in the speaker's own voice (consent file, offline, watermarked) |

## The voice

| File | What it is |
|---|---|
| [voice/1_original.m4a](voice/1_original.m4a) | the microphone |
| [voice/2_anamnesis_2.2kbps.m4a](voice/2_anamnesis_2.2kbps.m4a) | regenerated from Mimi voice tokens at 2.2 kb/s (speaker similarity 0.99) |
| [voice/3_opus_6kbps.m4a](voice/3_opus_6kbps.m4a) | an ordinary codec (Opus) at 6 kb/s, for comparison |

## The file itself

[anam_file/talk.anam](anam_file/talk.anam) is the real 40,921-byte file behind the talking clip, and
[anam_file/talk.anam.txt](anam_file/talk.anam.txt) is what `python genai/anam.py inspect` prints for it: the size of
each layer (photo, motion, voice, words, events), the key photo times and the events.
