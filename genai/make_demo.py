"""Build the short demo video (a required deliverable) from the measured results. Every number on a card is read
from a result file, so the video cannot disagree with the report.

  title -> the clip in numbers -> comparison (original | Anamnesis | AV1, with voice) -> what the file says
  -> the semantic ladder (three rungs) -> measured results -> honest limits -> what is next

usage (audio venv): python make_demo.py runs/talk   -> ../report/anamnesis_demo.mp4
"""
import json
import os
import subprocess
import sys
import tempfile

from PIL import Image, ImageDraw, ImageFont

import anam
from decode import FF

W, H, FPS = 1920, 1080, 25
BG, FG, MUTED, ACCENT, BLUE, WARN = (11, 16, 32), (232, 236, 245), (138, 151, 173), (127, 224, 90), (90, 160, 255), (255, 170, 80)
FONT = 'C:/Windows/Fonts/segoeui.ttf'
BOLD = 'C:/Windows/Fonts/segoeuib.ttf'
MONO = 'C:/Windows/Fonts/consola.ttf'
HERE = os.path.dirname(os.path.abspath(__file__))
VIDEO = ['-c:v', 'libx264', '-crf', '20', '-preset', 'medium', '-pix_fmt', 'yuv420p', '-r', str(FPS)]
AUDIO = ['-c:a', 'aac', '-b:a', '160k', '-ar', '48000', '-ac', '2']


def font(path, size):
    return ImageFont.truetype(path, size)


def draw_lines(d, x, y, lines, width=None):
    """lines: (text, size, colour, font_path, gap_after)."""
    for text, size, col, fp, gap in lines:
        f = font(fp, size)
        if width:  # wrap to width
            words, cur, out = text.split(' '), '', []
            for w in words:
                t = (cur + ' ' + w).strip()
                if d.textlength(t, font=f) > width and cur:
                    out.append(cur)
                    cur = w
                else:
                    cur = t
            out.append(cur)
        else:
            out = [text]
        for line in out:
            d.text((x, y), line, font=f, fill=col)
            y += int(size * 1.3)
        y += gap
    return y


def card_image(lines, x=160, y=200, width=1600):
    img = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(img)
    draw_lines(d, x, y, lines, width)
    d.text((W - 60, H - 50), 'Anamnesis · Team Sacred_coders', font=font(FONT, 22), fill=MUTED, anchor='rs')
    return img


def run(args):
    subprocess.run([FF, '-y', '-hide_banner', '-loglevel', 'error'] + args, check=True)


def seg_card(tmp, k, img, seconds):
    png = os.path.join(tmp, f'c{k}.png')
    img.save(png)
    out = os.path.join(tmp, f'{k:02d}.mp4')
    run(['-loop', '1', '-framerate', str(FPS), '-i', png, '-f', 'lavfi', '-i', 'anullsrc=r=48000:cl=stereo',
         '-t', str(seconds), *VIDEO, *AUDIO, '-shortest', out])
    return out


def seg_video(tmp, k, src, overlay, box):
    """src video scaled into box (x, y, w, h) on the background, overlay PNG (RGBA, full frame) on top."""
    x, y, w, h = box
    png = os.path.join(tmp, f'o{k}.png')
    overlay.save(png)
    out = os.path.join(tmp, f'{k:02d}.mp4')
    bg = '0x%02x%02x%02x' % BG
    run(['-i', src, '-i', png, '-filter_complex',
         f'[0:v]scale={w}:{h}:force_original_aspect_ratio=decrease,pad={W}:{H}:{x}+({w}-iw)/2:{y}+({h}-ih)/2:color={bg}[b];[b][1:v]overlay=0:0[v]',
         '-map', '[v]', '-map', '0:a', *VIDEO, *AUDIO, out])
    return out


def overlay_image(lines, x, y, width):
    img = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    draw_lines(ImageDraw.Draw(img), x, y, lines, width)
    return img


def main():
    rd = sys.argv[1]
    a = anam.read(os.path.join(rd, 'clip.anam'))
    m = a['META']
    dur = m['frames'] / m['fps']
    size = os.path.getsize(os.path.join(rd, 'clip.anam'))
    sizes = anam.chunk_sizes(os.path.join(rd, 'clip.anam'))
    met = json.load(open(os.path.join(rd, 'metrics.json')))
    cmp_ = json.load(open(os.path.join(rd, 'compare.json')))
    lad = json.load(open(os.path.join(HERE, '..', 'live', 'public', 'ladder', 'manifest.json')))
    gpu = json.load(open(os.path.join(HERE, 'runs', 'gpu_kaggle_t4.json')))
    ai = json.load(open(os.path.join(rd, 'audio_info.json')))
    vs = {v['codebooks']: v for v in json.load(open(os.path.join(rd, 'voice_sweep.json')))}
    src_bytes = int(sys.argv[2]) if len(sys.argv) > 2 else 92921602
    kbps = size * 8 / dur / 1000
    S = lambda t, sz, col=FG, fp=FONT, gap=0: (t, sz, col, fp, gap)

    with tempfile.TemporaryDirectory() as tmp:
        segs = []
        segs.append(seg_card(tmp, 0, card_image([
            S('Anamnesis', 120, FG, BOLD, 10),
            S('Send the story, not the pixels.', 54, ACCENT, FONT, 60),
            S('A semantic media codec: the sender writes down what happens, a generative decoder shows it again.', 34, FG, FONT, 40),
            S('Team Sacred_coders · Samsung Innovation Campus GenAI Hackathon · Problem 3: Semantic Media Codec', 26, MUTED)],
            y=300), 5))
        segs.append(seg_card(tmp, 1, card_image([
            S(f'One {dur:.0f}-second talking clip', 64, FG, BOLD, 40),
            S(f'Camera recording: 1920×1080 H.264 · {src_bytes * 8 / dur / 1e6:.1f} Mb/s · {src_bytes / 1e6:.1f} MB', 40, MUTED, FONT, 16),
            S(f'Anamnesis file: {size / 1000:.1f} kB · {kbps:.1f} kb/s, voice included · {src_bytes / size:,.0f}× smaller', 44, ACCENT, BOLD, 50),
            S('The file holds no pixels. It holds one key photo, 69 motion numbers per frame, voice tokens, the words and '
              'named events. The receiver rebuilds the video from that alone.', 36, FG)]), 8))
        title = overlay_image([S('Left: camera (never sent).  Middle: Anamnesis, rebuilt from the file.  '
                                 'Right: AV1, the best standard video codec, asked for the same bytes.', 30, FG)], 60, 40, 1800)
        segs.append(seg_video(tmp, 2, os.path.join(rd, 'comparison.mp4'), title, (40, 130, 1840, 900)))

        ev = [f"{e['t0']:5.1f}–{e['t1']:5.1f} s  {e['what']}" for e in a.get('EVNT', [])][:14]
        segs.append(seg_card(tmp, 3, card_image(
            [S('What the file says', 60, FG, BOLD, 24)] +
            [S(t[:96] + ('…' if len(t) > 96 else ''), 28, FG, MONO, 2) for t in ev] +
            [S('', 10), S('  '.join(f"{k} {v:,} B" for k, v in sizes.items()), 28, MUTED, MONO)], y=110), 10))

        segs.append(seg_card(tmp, 4, card_image([
            S('The semantic ladder', 64, FG, BOLD, 10),
            S('One file, three decoders', 44, ACCENT, FONT, 40),
            S('When motion stops arriving, the receiver invents the face motion from the voice (Ditto, a diffusion model '
              'that speaks the same 69-number motion language). When only words arrive, it speaks them in a clone of the speaker\'s '
              'voice (from one 8 s sample) and animates the face from that speech. Same person, same room, same timing; less of how they really moved and sounded.', 36, FG)]), 8))
        for k, r in enumerate(lad['rungs']):
            ov = overlay_image([
                S(f"{r['kbps']:.1f} kb/s", 96, ACCENT, BOLD, 0),
                S(f"({r['kbps_without_photo']:.2f} kb/s after {r.get('once', 'the one-time photo')})", 28, MUTED, FONT, 30),
                S(r['label'], 40, FG, BOLD, 30),
                S('Sent', 28, MUTED, FONT, 0), S(r['sends'], 30, FG, FONT, 24),
                S('The receiver makes', 28, MUTED, FONT, 0), S(r['makes'], 30, FG, FONT, 0)], 1100, 200, 740)
            segs.append(seg_video(tmp, 5 + k, os.path.join(rd, f"ladder_{r['rung']}.mp4"), ov,
                                  (120, 110, 860, 860)))

        g = gpu
        segs.append(seg_card(tmp, 8, card_image([
            S('Measured on this clip', 60, FG, BOLD, 30),
            S(f"Identity: {met['identity_glitch_frames_pct']:.0f} % of frames below the same-person threshold "
              f"(SFace similarity mean {met['identity_similarity_mean']:.2f})", 34, FG, FONT, 12),
            S(f"Expression correlation {met['expression_correlation']:.2f} · yaw {met['yaw_correlation']:.3f} · "
              f"pitch {met['pitch_correlation']:.2f} · head-pose error under {max(met['pose_error_deg_median']):.1f}°", 34, FG, FONT, 12),
            S(f"Sudden jumps: {met['jump_frames']} · mouth and voice {met['lipsync_offset_ms']:+.0f} ms apart (one frame)", 34, FG, FONT, 12),
            S(f"Voice: {ai['bps'] / 1000:.1f} kb/s · speaker similarity {vs[ai['codebooks']]['speaker_sim']:.2f} · "
              f"words {100 * ai.get('wer_transcript_vs_reference', 0):.1f} % error (Whisper large-v3-turbo)", 34, FG, FONT, 12),
            S(f"AV1 asked for {cmp_['total_budget_bps'] / 1000:.1f} kb/s, used {cmp_['av1_bps'] / 1000:.1f} kb/s "
              f"in real-time call mode, and still smears the face", 34, FG, FONT, 0)]), 10))
        segs.append(seg_card(tmp, 9, card_image([
            S('Honest limits', 60, WARN, BOLD, 30),
            S(f"Speed: the photoreal decoder takes {g['laptop_iris_xe_directml_s_per_frame']} s per frame on our laptop "
              f"(Intel Iris Xe) and {g['pytorch_fp16_generator_ms_per_frame']:.0f} ms on a free Kaggle T4 "
              f"({1000 / g['pytorch_fp16_generator_ms_per_frame']:.1f} frames/s). Real time needs an RTX 3060-class GPU, "
              'so this demo is recorded. Our browser app shows the idea live with a lighter decoder.', 34, FG, FONT, 20),
            S('Scope: one person facing the camera. Hands and large head turns are not modelled yet; the encoder avoids '
              'key photos with hands and sends a new photo when the picture drifts.', 34, FG)]), 11))
        segs.append(seg_card(tmp, 10, card_image([
            S('What is next', 60, FG, BOLD, 30),
            S('Real-time photoreal decoding on a consumer GPU.', 36, FG, FONT, 10),
            S('μ-law companding of expression values (telephony, G.711) for finer faces at the same bits.', 36, FG, FONT, 10),
            S('Thank you.', 54, ACCENT, BOLD)]), 8))

        lst = os.path.join(tmp, 'list.txt')
        open(lst, 'w').write(''.join(f"file '{p}'\n".replace('\\', '/') for p in segs))
        out = os.path.join(HERE, '..', 'report', 'anamnesis_demo.mp4')
        run(['-f', 'concat', '-safe', '0', '-i', lst, *VIDEO, *AUDIO, '-movflags', '+faststart', out])
    print('wrote', os.path.normpath(out))


if __name__ == '__main__':
    main()
