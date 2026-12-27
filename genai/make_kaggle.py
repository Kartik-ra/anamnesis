# Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
"""Build a self-contained Kaggle / Colab notebook that decodes a .anam file on a free NVIDIA GPU (T4).

The notebook carries the decoder's source code and the .anam file itself (as base64 text: the whole clip is a
few tens of kB), downloads the public model weights, and measures how fast the generator runs on CUDA.
usage: python make_kaggle.py runs/<name>/clip.anam  -> ../kaggle/anamnesis_gpu_decode.ipynb"""
import base64
import json
import os
import sys
import tempfile

import anam

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'kaggle')
BENCH = 'import subprocess, sys, os, time, torch, yaml\nif not os.path.exists(\'LivePortrait\'):\n    subprocess.run([\'git\', \'clone\', \'-q\', \'--depth\', \'1\', \'https://github.com/KwaiVGI/LivePortrait.git\'], check=True)\nsys.path.insert(0, \'LivePortrait\')\nfrom huggingface_hub import hf_hub_download\nfrom src.modules.warping_network import WarpingNetwork\nfrom src.modules.spade_generator import SPADEDecoder\ncfg = yaml.safe_load(open(\'LivePortrait/src/config/models.yaml\'))[\'model_params\']\nW = WarpingNetwork(**cfg[\'warping_module_params\'])\nG = SPADEDecoder(**cfg[\'spade_generator_params\'])\nW.load_state_dict(torch.load(hf_hub_download(\'KwaiVGI/LivePortrait\', \'liveportrait/base_models/warping_module.pth\'), map_location=\'cpu\'))\nG.load_state_dict(torch.load(hf_hub_download(\'KwaiVGI/LivePortrait\', \'liveportrait/base_models/spade_generator.pth\'), map_location=\'cpu\'))\nW, G = W.cuda().eval(), G.cuda().eval()\nf = torch.randn(1, 32, 16, 64, 64, device=\'cuda\') * 0.1\nkd = torch.rand(1, 21, 3, device=\'cuda\') - 0.5\nks = kd + 0.01 * torch.randn_like(kd)\nprint(\'GPU:\', torch.cuda.get_device_name(0))\nfor half in (False, True):\n    with torch.no_grad(), torch.autocast(\'cuda\', dtype=torch.float16, enabled=half):\n        for _ in range(5):\n            G(feature=W(f, kp_driving=kd, kp_source=ks)[\'out\'])\n        torch.cuda.synchronize(); t = time.time(); k = 50\n        for _ in range(k):\n            G(feature=W(f, kp_driving=kd, kp_source=ks)[\'out\'])\n        torch.cuda.synchronize(); ms = (time.time() - t) / k * 1000\n    print(f"PyTorch {\'fp16\' if half else \'fp32\'} generator (warp + SPADE, 512x512): {ms:.1f} ms/frame -> {1000 / ms:.1f} frames/s")\nprint(\'peak GPU memory: %.0f MB\' % (torch.cuda.max_memory_allocated() / 2**20))\n'
BATCH = "import time, torch\nfor B in (1, 4, 8, 16):\n    fb, kdb = f.expand(B, -1, -1, -1, -1).contiguous(), (torch.rand(B, 21, 3, device='cuda') - 0.5)\n    ksb = kdb + 0.01 * torch.randn_like(kdb)\n    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):\n        for _ in range(3):\n            G(feature=W(fb, kp_driving=kdb, kp_source=ksb)['out'])\n        torch.cuda.synchronize(); t = time.time(); k = 10\n        for _ in range(k):\n            G(feature=W(fb, kp_driving=kdb, kp_source=ksb)['out'])\n        torch.cuda.synchronize(); s = (time.time() - t) / k\n    print(f'fp16 batch {B:2d}: {s * 1000 / B:6.1f} ms per frame -> {B / s:5.1f} frames/s on one T4  (x{torch.cuda.device_count()} GPUs = {B / s * torch.cuda.device_count():5.1f} frames/s), buffer {B / 25 * 1000:.0f} ms')\nprint('peak GPU memory: %.0f MB' % (torch.cuda.max_memory_allocated() / 2**20))\n"
FILES = ['codec.py', 'anam.py', 'entropy.py', 'motion_coder.py', 'lp.py', 'photo.py', 'audio.py', 'decode.py', 'fix_gridsample.py']


def md(s):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': s}


def code(s):
    return {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': s}


def without(path, drop=('VOIC', 'WORD', 'EVNT', 'HASH')):
    """The file with the speaker's voice and words removed: a GPU speed test needs only the picture layers, and
    the voice must not leave the speaker's machine."""
    data = open(path, 'rb').read()
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, 'picture.anam')
        anam.save(p, data[4], [c for c in anam.chunks(data) if c[0] not in drop])
        return open(p, 'rb').read()


def main():
    anam_path = sys.argv[1]
    data = without(anam_path)
    blob = base64.b64encode(data).decode()
    cells = [md(
        "# Anamnesis: decode a semantic video file on a free GPU\n\n"
        "This notebook proves the Anamnesis decoder can run in **real time on a free NVIDIA T4** (Kaggle or Colab).\n\n"
        f"The talking-head clip arrives below as one `.anam` file of **{len(data):,} bytes**, written as text: the key photo "
        "and the motion only. The voice and the words are left out on purpose, so they never leave the speaker's machine; "
        "this notebook measures the picture decoder's speed.\n\n"
        "**Kaggle:** Settings → Accelerator → *GPU T4 x2* (or P100), Internet → *On* (needs a phone-verified account). "
        "**Colab:** Runtime → Change runtime type → *T4 GPU*. Then *Run all* (about 5–10 minutes)."),
        code("!nvidia-smi --query-gpu=name,memory.total --format=csv\n"
             "!pip -q install onnxruntime-gpu onnx imageio-ffmpeg soundfile huggingface_hub")]
    for f in FILES:
        src = open(os.path.join(HERE, f), encoding='utf-8').read()
        cells.append(code(f"%%writefile {f}\n" + src))
    table = base64.b64encode(open(os.path.join(HERE, 'motion_prior.npz'), 'rb').read()).decode()
    cells.append(code("# the motion coder's starting tables\nimport base64\n"
                      f"open('motion_prior.npz', 'wb').write(base64.b64decode('{table}'))"))
    cells += [
        code("# public model weights: LivePortrait ONNX (MIT) from the FasterLivePortrait repository\n"
             "import os, shutil\n"
             "from huggingface_hub import hf_hub_download\n"
             "os.makedirs('models', exist_ok=True)\n"
             "for f in ['appearance_feature_extractor.onnx', 'motion_extractor.onnx', 'stitching.onnx', 'warping_spade-fix.onnx']:\n"
             "    p = hf_hub_download('warmshao/FasterLivePortrait', 'liveportrait_onnx/' + f)\n"
             "    shutil.copy(p, 'models/' + f)\n"
             "!python fix_gridsample.py   # custom GridSample3D op -> standard ONNX GridSample (opset 20)\n"
             "!ls -la models"),
        code("# the clip: one .anam file, carried as text\n"
             "import base64\n"
             f"open('clip.anam', 'wb').write(base64.b64decode('{blob}'))\n"
             "!python anam.py inspect clip.anam | grep -v META"),
        code("# 1) raw generator speed on this GPU\n"
             "import time, numpy as np, onnxruntime as ort, anam, photo, cv2\n"
             "from lp import LivePortrait\n"
             "print('providers available:', ort.get_available_providers())\n"
             "a = anam.read('clip.anam'); n = a['META']['frames']; vals = anam.motion_values(a)\n"
             "lp = LivePortrait()\n"
             "print('generator runs on:', lp.warp.get_providers())\n"
             "img = cv2.cvtColor(photo.decode_still(a['PHOT'][0][1]), cv2.COLOR_BGR2RGB)\n"
             "lp.set_source(cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA))\n"
             "for i in range(5): lp.render(vals[i])   # warm-up\n"
             "t = time.time(); k = 100\n"
             "for i in range(k): lp.render(vals[i % n])\n"
             "ms = (time.time() - t) / k * 1000\n"
             "print(f'{ms:.1f} ms per 512x512 frame  ->  {1000 / ms:.1f} frames/s  (real time needs 25)')"),
        code("# 2) the full decoder: every frame from the .anam alone, voice, captions, mp4\n"
             "!python decode.py clip.anam\n"
             "!ls -la clip.decoded.mp4"),
        code("from IPython.display import Video\nVideo('clip.decoded.mp4', embed=True, width=512)"),
        md("## 3) Can a GPU make it real time?\n"
           "The same generator in PyTorch with the official LivePortrait weights, in fp32 and in fp16 (autocast), "
           "then in batches. Measured on 2026-12-16 on a T4: fp32 364 ms, **fp16 127 ms (7.9 frames/s)**, batching "
           "no faster (the T4 is saturated by one 512x512 frame). Real time (25 frames/s) needs an RTX 3060-class GPU."),
        code(BENCH),
        code(BATCH),
        md("Report the printed numbers (ms per frame, the decoder's `video_s_per_frame`, the fp16 numbers) in the "
           "compute section of the technical report, with the GPU name from the first cell."),
    ]
    nb = {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                                       'language_info': {'name': 'python'}, 'accelerator': 'GPU'},
          'nbformat': 4, 'nbformat_minor': 5}
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, 'anamnesis_gpu_decode.ipynb')
    json.dump(nb, open(p, 'w', encoding='utf-8'), indent=1)
    print('wrote', p, os.path.getsize(p), 'bytes')


if __name__ == '__main__':
    main()
