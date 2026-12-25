# Demo: see Anamnesis working

Start with the **[demo video on YouTube](https://youtu.be/aiRtYhPGnEg)** (2 min 10 s, with sound; also here as [demo_video.mp4](demo_video.mp4?raw=true)), produced by the team in Blender and Python.
The faces, the rebuilt voice and every number in it are real project outputs. The person in the videos is a team member, recorded
with consent. The video links on this page download the file at full quality.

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
| [genai_decoder/talking_with_voice.mp4](genai_decoder/talking_with_voice.mp4?raw=true) | 41 s talking clip. Left: camera (never sent). Middle: Anamnesis from the 23.9 kB file, 4.7 kb/s with the voice. Right: AV1 in call mode, asked for 5.8 kb/s; it could not go below 21 kb/s and still smears |
| [genai_decoder/silent_looking_around.mp4](genai_decoder/silent_looking_around.mp4?raw=true) | 32 s silent clip with large head turns: one photo and motion at 3.5 kb/s against AV1 with the same total bytes (made with version 1 of the file) |
| [genai_decoder/repair_layer_hands.mp4](genai_decoder/repair_layer_hands.mp4?raw=true) | the face generator cannot draw hands; the repair layer sends real pixels only where and while hands move (hands visible in 38 % of frames instead of 1.5 %) |
| [genai_decoder/film_style_cartoon.mp4](genai_decoder/film_style_cartoon.mp4?raw=true) | 12 s film-style cartoon (SD-Turbo, 2.8 s per frame offline) driven by the same motion and voice; only the cartoon is ever sent |

## One file, three decoders (the semantic ladder)

The same `.anam` file played with fewer layers each time:

| File | Rate | What the receiver gets |
|---|---|---|
| [semantic_ladder/1_full_4.7kbps.mp4](semantic_ladder/1_full_4.7kbps.mp4?raw=true) | 4.7 kb/s | photo, motion, voice, words |
| [semantic_ladder/2_voice_only_3.6kbps.mp4](semantic_ladder/2_voice_only_3.6kbps.mp4?raw=true) | 3.6 kb/s | photo and voice; the face motion is generated from the voice (Ditto) |
| [semantic_ladder/3_words_only_0.18kbps.mp4](semantic_ladder/3_words_only_0.18kbps.mp4?raw=true) | 0.18 kb/s (2.47 kb/s with the one-time photo and 8 s voice sample) | words only, spoken in the speaker's own voice (consent file, offline, watermarked) |

Rates are for version 2 of the file. The pictures of the lower two steps were painted from the version 1 photo of the same moment.

## The voice

| File | What it is |
|---|---|
| [voice/1_original.m4a](voice/1_original.m4a) | the microphone |
| [voice/2_anamnesis_2.2kbps.m4a](voice/2_anamnesis_2.2kbps.m4a) | regenerated from Mimi voice tokens (speaker similarity 0.99). The tokens take 2.2 kb/s, or 1.6 kb/s with our voice prior, for the same sound |
| [voice/3_opus_6kbps.m4a](voice/3_opus_6kbps.m4a) | an ordinary codec (Opus) at 6 kb/s, for comparison |

## The file itself

[anam_file/talk.anam](anam_file/talk.anam) is the real file behind the talking clip, signed (24,047 bytes; 23,943 without the signature), and
[anam_file/talk.anam.txt](anam_file/talk.anam.txt) is what `python genai/anam.py inspect` prints for it: the size of
each layer (photo, motion, voice, words, events), the key photo times and the events.
