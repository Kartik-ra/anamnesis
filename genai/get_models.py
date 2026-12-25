# Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
"""Download the public models the codec needs into models/ and check each file's SHA-256.
usage: python get_models.py

Whisper and Mimi are fetched by transformers on first use. Files already present and correct are kept."""
import hashlib
import os
import subprocess
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
M = os.path.join(HERE, 'models')
LP = 'https://huggingface.co/warmshao/FasterLivePortrait/resolve/main/liveportrait_onnx/'
CV = 'https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/'
MP = 'https://storage.googleapis.com/mediapipe-models/'
FILES = [  # url, sha256
    (LP + 'appearance_feature_extractor.onnx', 'd070afccca7f528ffb0ef5052b21588b42225a996661833f7bdede562d1ab921'),
    (LP + 'motion_extractor.onnx', '219a46174297b2b411bb3c5dce48d3a8c8e07a9d82120a0da21f49f58b67fca6'),
    (LP + 'stitching.onnx', '8e33658425e3f1014dc35b28f60ca7459189e8f78f20540262a2fe5ac1dc6ec7'),
    (LP + 'warping_spade-fix.onnx', '1bae996fef2fe742d87f10b88c1b9c8fb601fd283ab004e3efa49def9fe58c2d'),
    (CV + 'face_detection_yunet/face_detection_yunet_2023mar.onnx', '8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4'),
    (CV + 'face_recognition_sface/face_recognition_sface_2021dec.onnx', '0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79'),
    (MP + 'face_landmarker/face_landmarker/float16/1/face_landmarker.task', '64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff'),
    (MP + 'hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task', 'fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1'),
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def fetch(url, want, folder=M):
    path = os.path.join(folder, url.rsplit('/', 1)[1])
    name = os.path.basename(path)
    if os.path.exists(path) and sha256(path) == want:
        print('ok      ', name)
        return
    print('download', name, flush=True)
    part = path + '.part'
    urllib.request.urlretrieve(url, part)
    if sha256(part) != want:
        os.remove(part)
        raise SystemExit(f'{name}: checksum does not match, file discarded')
    os.replace(part, path)


if __name__ == '__main__':
    os.makedirs(M, exist_ok=True)
    for url, want in FILES:
        fetch(url, want)
    if not os.path.exists(os.path.join(M, 'warping_spade-std.onnx')):
        subprocess.run([sys.executable, os.path.join(HERE, 'fix_gridsample.py')], cwd=HERE, check=True)
    print('models ready in', M)
