# Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
"""Build the two free-GPU notebooks for training and the public benchmark (all data public; nothing personal).

  kaggle/anamnesis_train_face_tokens.ipynb  (Kaggle, attach dataset orvile/ravdess-dataset, GPU T4, Internet on):
      RAVDESS -> motion for actors 1-20 (training) and 21-24 (test) -> train face tokens -> render Anamnesis v1 and
      face tokens on the test calls and score them.
  kaggle/public_benchmark/anamnesis_benchmark_standard.ipynb  (Colab, T4):
      RAVDESS actors 21-24 from Zenodo -> the same test calls -> H.264 / H.265 / AV1 at 5-80 kb/s, same scores.

usage: python make_gpu_notebooks.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = ['codec.py', 'anam.py', 'lp.py', 'photo.py', 'fix_gridsample.py', 'public_data.py', 'face_tokens.py',
         'bench_public.py']


def md(s):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': s}


def code(s):
    return {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': s}


SETUP = ("!nvidia-smi --query-gpu=name,memory.total --format=csv\n"
         "!pip -q install onnxruntime-gpu onnx imageio-ffmpeg lpips piq huggingface_hub")
MODELS = ("# public model weights: LivePortrait ONNX (MIT), YuNet face detector and SFace recogniser (OpenCV zoo, Apache 2.0)\n"
          "import os, shutil, urllib.request\n"
          "from huggingface_hub import hf_hub_download\n"
          "os.makedirs('models', exist_ok=True)\n"
          "for f in ['appearance_feature_extractor.onnx', 'motion_extractor.onnx', 'stitching.onnx', 'warping_spade-fix.onnx']:\n"
          "    shutil.copy(hf_hub_download('warmshao/FasterLivePortrait', 'liveportrait_onnx/' + f), 'models/' + f)\n"
          "Z = 'https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/'\n"
          "urllib.request.urlretrieve(Z + 'face_detection_yunet/face_detection_yunet_2023mar.onnx', 'models/face_detection_yunet_2023mar.onnx')\n"
          "urllib.request.urlretrieve(Z + 'face_recognition_sface/face_recognition_sface_2021dec.onnx', 'models/face_recognition_sface_2021dec.onnx')\n"
          "!python fix_gridsample.py\n"
          "!ls -la models")
FFMPEG = ("# an ffmpeg with libaom-av1, libx264 and libx265\n"
          "import subprocess, os, imageio_ffmpeg\n"
          "def has(ff):\n"
          "    try: e = subprocess.run([ff, '-hide_banner', '-encoders'], capture_output=True, text=True).stdout\n"
          "    except Exception: return False\n"
          "    return all(c in e for c in ('libaom-av1', 'libx264', 'libx265'))\n"
          "ff = next((f for f in ('ffmpeg', imageio_ffmpeg.get_ffmpeg_exe()) if has(f)), None)\n"
          "if ff is None:  # fall back to a static Linux build (it has all three encoders)\n"
          "    os.system('wget -q https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz && tar xf ffmpeg-release-amd64-static.tar.xz')\n"
          "    import glob; ff = os.path.abspath(glob.glob('ffmpeg-*-static/ffmpeg')[0]); assert has(ff)\n"
          "print('using', ff); os.environ['ANAM_FFMPEG'] = ff")


def files():
    return [code(f"%%writefile {f}\n" + open(os.path.join(HERE, f), encoding='utf-8').read()) for f in FILES]


def write(path, cells):
    nb = {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                                       'language_info': {'name': 'python'}, 'accelerator': 'GPU'},
          'nbformat': 4, 'nbformat_minor': 5}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(nb, open(path, 'w', encoding='utf-8'), indent=1)
    print('wrote', path, os.path.getsize(path), 'bytes')


def main():
    root = os.path.join(HERE, '..')
    write(os.path.join(root, 'kaggle', 'anamnesis_train_face_tokens.ipynb'), [
        md("# Anamnesis: train face tokens on public data, and benchmark\n\n"
           "**Settings:** Accelerator GPU T4, Internet on, and *Add Input* → dataset `orvile/ravdess-dataset` "
           "(RAVDESS, CC BY-NC-SA 4.0, Livingstone & Russo 2018). Then *Run all*.\n\n"
           "1. Motion (69 LivePortrait numbers per frame, 25 frames/s) from every speech clip of actors 1–20 (training) "
           "and 21–24 (test, never seen in training).\n"
           "2. Train **face tokens**: a causal RVQ tokenizer (8 levels × 10 bits per 160 ms) and a small transformer prior.\n"
           "3. Render the 4 test calls with today's Anamnesis motion codec and with face tokens; score LPIPS, DISTS, "
           "PSNR, identity."),
        code(SETUP)] + files() + [
        code(MODELS),
        code("import glob, os\n"
             "ROOT = '/kaggle/input'  # clips() searches every folder below and keeps one copy of each file name\n"
             "import public_data\n"
             "for a in (range(1, 21), range(21, 25)):\n"
             "    print(f'actors {a.start}-{a.stop - 1}:', len(public_data.clips(ROOT, set(a))), 'clips')\n"
             "assert len(public_data.clips(ROOT, set(range(21, 25)))) >= 200, 'test actors missing'"),
        code("!python public_data.py motion \"$ROOT\" data 1-20\n"
             "!python public_data.py motion \"$ROOT\" data_test 21-24\n"
             "!python public_data.py calls \"$ROOT\" data_test 21-24"),
        code("!python face_tokens.py train data/motion.npz out --test data_test/motion.npz --steps 20000 --prior-steps 12000"),
        code("!python bench_public.py data_test/calls out --tokens out/face_tokens.pt --ours-only\n"
             "!cat out/face_tokens_eval.json; cat out/bench_summary.json")])
    write(os.path.join(root, 'kaggle', 'public_benchmark', 'anamnesis_benchmark_standard.ipynb'), [
        md("# Anamnesis benchmark: standard codecs on the same public test calls\n\n"
           "Colab: Runtime → *T4 GPU*, then *Run all*. Kaggle: GPU and Internet on, then *Save Version → Save & Run All*. Downloads RAVDESS actors 21–24 (CC BY-NC-SA 4.0) from Zenodo, builds "
           "the same 4 test calls as the Kaggle notebook (same crop code), and encodes them with H.264, H.265 and AV1 "
           "(two-pass, 5–80 kb/s). Scores: LPIPS, DISTS, PSNR, identity."),
        code(SETUP)] + files() + [
        code(MODELS),
        code(FFMPEG),
        code("import os\nos.makedirs('ravdess', exist_ok=True)\n"
             "for a in range(21, 25):\n"
             "    z = f'Video_Speech_Actor_{a}.zip'\n"
             "    if not os.path.exists(z):\n"
             "        os.system(f'wget -q -O {z} \"https://zenodo.org/records/1188976/files/{z}?download=1\"')\n"
             "    os.system(f'unzip -q -o {z} -d ravdess')\n"
             "!du -sh ravdess"),
        code("!python public_data.py calls ravdess data_test 21-24"),
        code("!python bench_public.py data_test/calls out --standard-only\n"
             "!cat out/bench_summary.json")])


if __name__ == '__main__':
    main()
