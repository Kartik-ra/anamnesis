# Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
"""Writes one Kaggle notebook per job from fastface.py.  usage: python build.py"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
JOBS = {  # job: file, what it makes, minutes of preparation, hours of training in one session
    'face': ('FILE_1_face_generator', 'Draws the realistic face fast enough for a live call.', 90, 9.3),
    'motion': ('FILE_2_motion_reader', 'Reads the 69 motion numbers from the camera.', 45, 6.3),
    'voice': ('FILE_3_voice_to_face', 'Moves the face from the voice when motion does not arrive.', 90, 4.8),
}
SETUP = r'''import glob, hashlib, os, shutil, subprocess, sys, threading, time, urllib.request
JOB, PREPARE_MIN, TRAIN_H = '@JOB@', @PREP@, @TRAIN@
import torch
GPUS = torch.cuda.device_count()
assert GPUS, 'No GPU: Settings > Accelerator > GPU T4 x2'
print(GPUS, 'x', torch.cuda.get_device_name(0), '| free disk', shutil.disk_usage('/tmp').free // 2**30, 'GB')
os.environ.update(HF_HOME='/tmp/hf', PYTHONIOENCODING='utf-8', OMP_NUM_THREADS='2', TOKENIZERS_PARALLELISM='false')

def run(*cmd, **env):
    """Shows the output as it comes and stops the notebook if the command fails."""
    p = subprocess.Popen([str(c) for c in cmd], env={**os.environ, **{k: str(v) for k, v in env.items()}}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace')
    for line in p.stdout:
        if 'net_impl' not in line and 'Loading weights' not in line:
            print(line, end='', flush=True)
    if p.wait():
        raise RuntimeError(f'{cmd} failed, see the lines above')

run(sys.executable, '-m', 'pip', '-q', 'install', 'onnxruntime', 'onnx', 'lpips', 'imageio-ffmpeg', 'huggingface_hub', 'pyyaml')
from huggingface_hub import hf_hub_download
M = '/tmp/models'
os.makedirs(M, exist_ok=True)
LP, CV = 'https://huggingface.co/warmshao/FasterLivePortrait/resolve/main/liveportrait_onnx/', 'https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/'
for url, want in [(LP + 'motion_extractor.onnx', '219a46174297b2b411bb3c5dce48d3a8c8e07a9d82120a0da21f49f58b67fca6'),
                  (LP + 'stitching.onnx', '8e33658425e3f1014dc35b28f60ca7459189e8f78f20540262a2fe5ac1dc6ec7'),
                  (CV + 'face_detection_yunet/face_detection_yunet_2023mar.onnx', '8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4')]:
    f = f"{M}/{url.rsplit('/', 1)[1]}"
    urllib.request.urlretrieve(url, f)
    assert hashlib.sha256(open(f, 'rb').read()).hexdigest() == want, f + ' is damaged, run again'
if not os.path.exists(M + '/LivePortrait'):
    run('git', 'clone', '-q', '--depth', '1', 'https://github.com/KwaiVGI/LivePortrait.git', M + '/LivePortrait')
for n in ['motion_extractor'] + (['appearance_feature_extractor', 'warping_module', 'spade_generator'] if JOB in ('face', 'detail', 'light') else []):
    hf_hub_download('KwaiVGI/LivePortrait', f'liveportrait/base_models/{n}.pth', local_dir=M)
AGAIN = bool(glob.glob(f'/kaggle/input/**/{JOB}*_checkpoint.pt', recursive=True))
os.environ['MODELS'] = M
if AGAIN:
    print('An earlier session was found: training goes on from there.')
else:
    os.environ['CLIPS'] = hf_hub_download('global-optima-research/HDTF', 'clips.zip', repo_type='dataset')
print('ready')'''
STEPS = r'''def everyone(what, minutes, **env):
    """One preparation process per GPU."""
    bad = []
    def go(g):
        try:
            run(sys.executable, '-W', 'ignore', 'fastface.py', what, JOB, minutes, RANK=g, WORLD_SIZE=GPUS, CUDA_VISIBLE_DEVICES=g, **env)
        except Exception as e:
            bad.append(e)
    t = [threading.Thread(target=go, args=(g,)) for g in range(GPUS)]
    [x.start() for x in t]
    [x.join() for x in t]
    if bad:
        raise bad[0]

def train(hours, **env):
    if JOB == 'face':
        run(sys.executable, '-W', 'ignore', '-m', 'torch.distributed.run', '--standalone', f'--nproc_per_node={GPUS}', 'fastface.py', 'train', JOB, hours, **env)
    else:
        run(sys.executable, '-W', 'ignore', 'fastface.py', 'train', JOB, hours, CUDA_VISIBLE_DEVICES=0, **env)

def test(**env):
    run(sys.executable, '-W', 'ignore', 'fastface.py', 'test', JOB, CUDA_VISIBLE_DEVICES=0, **env)'''
CHECK = r'''# 1. Is the teacher loaded correctly? The GPU version must agree with the published ONNX version.
open('teacher_check.py', 'w').write("""
import sys, numpy as np, fastface as f
c = f.Clips(); T = f.Teacher(False); crop = f.Crop()
for n in c.names[:20]:
    fr = f.frames_of(c.path(n)); box = crop.box(fr)
    if box: break
im = f.cut(fr[0], box, 256)
a, ka = T.read([im])
import onnxruntime as ort
T.torch, T.m = False, ort.InferenceSession(f.MODELS + '/motion_extractor.onnx', providers=['CPUExecutionProvider'])
b, kb = T.read([im])
gap = max(np.abs(a[:, :3] - b[:, :3]).max() / 100, np.abs(a[:, 3:] - b[:, 3:]).max(), np.abs(ka - kb).max())
print('teacher check, largest difference:', gap); assert gap < 0.01
""")
# 2. A rehearsal of every step on 12 clips, so that a problem shows now and not after hours.
if not AGAIN:
    t, small = time.time(), dict(SMOKE=1, OUT='/tmp/rehearsal', IN='/tmp/nothing')
    run(sys.executable, '-W', 'ignore', 'teacher_check.py', OUT='/tmp/rehearsal')
    everyone('prepare', 5, **small)
    train(1, **small)
    train(1, **small)
    test(**small)
    shutil.rmtree('/tmp/rehearsal')
    print(f'\nREHEARSAL PASSED in {(time.time() - t) / 60:.1f} min. The real job starts now.')'''
GO = r'''if not AGAIN:
    everyone('prepare', PREPARE_MIN)
train(11.0 if AGAIN else TRAIN_H)  # a session without preparation has more time; Kaggle stops a session at 12 h'''
END = r'''test()
keep = [f for f in glob.glob(f'/kaggle/working/out/{JOB}*') if f.endswith(('.onnx', '.json', '.jpg')) or f.endswith('_best.pt') or f.endswith('_fast.pt')]
import zipfile
with zipfile.ZipFile(f'/kaggle/working/results_{JOB}.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    [z.write(f, os.path.basename(f)) for f in keep + ['fastface.py']]
print('DONE. Download this file:', f'results_{JOB}.zip', os.path.getsize(f'/kaggle/working/results_{JOB}.zip') // 2**20, 'MB')'''

# The second stage (realface.py): real camera frames and detail codes. It starts from the weights of the first stage.
REAL = {  # job: file, what it makes, minutes of preparation, hours of training
    'detail': ('FILE_5_real_camera_and_detail', 'The face drawer learns from real video and from 2 to 6 bytes of detail per picture.', 75, 8.0),
    'light': ('FILE_6_light_and_fast', 'The same drawer at a third of the size, for less delay on a laptop.', 45, 5.5),
}
WEIGHTS = r'''
found = glob.glob('/kaggle/input/**/face_first.pt', recursive=True)
assert found, 'Add Input > Datasets > Your work > the private dataset with face_first.pt'
os.environ.update(FIRST=found[0], TOTAL_H=str(TRAIN_H), DATA='/tmp/data')
print('first stage:', found[0])'''


def write(name, text, cells):
    for c in cells:
        compile(c.split('\n', 1)[1] if c.startswith('%%') else c, name, 'exec')
    nb = {'cells': [{'cell_type': 'markdown', 'metadata': {}, 'source': text.splitlines(True)}] +
          [{'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': c.splitlines(True)} for c in cells],
          'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'},
                       'accelerator': 'GPU', 'kaggle': {'accelerator': 'nvidiaTeslaT4', 'isInternetEnabled': True, 'isGpuEnabled': True}},
          'nbformat': 4, 'nbformat_minor': 4}
    json.dump(nb, open(os.path.join(HERE, name + '.ipynb'), 'w', encoding='utf-8'), indent=1)
    print(name)


def real(code):
    more = open(os.path.join(HERE, 'realface.py'), encoding='utf-8').read()
    for job, (name, what, prep, hours) in REAL.items():
        text = (f'# Anamnesis: {what}\n**Settings:** Accelerator *GPU T4 x2*, Internet *On*, Input: the private dataset with `face_first.pt`. Then *Save Version > Save & Run All (Commit)*.\n\n'
                'The first minutes are a rehearsal of every step; the log says `REHEARSAL PASSED`. Public clips only (HDTF).')
        steps = STEPS.replace("if JOB == 'face':", 'if True:').replace("'fastface.py'", "'realface.py'")
        check = CHECK.replace("OUT='/tmp/rehearsal', IN='/tmp/nothing'", "OUT='/tmp/rehearsal', IN='/tmp/nothing', DATA='/tmp/rehearsal_data'")
        assert steps.count('realface.py') == 4 and check.count('rehearsal_data') == 1
        end = END.replace("['fastface.py']", "['fastface.py', 'realface.py']")
        cells = [SETUP.replace('@JOB@', job).replace('@PREP@', str(prep)).replace('@TRAIN@', str(hours)) + WEIGHTS, '%%writefile fastface.py\n' + code,
                 '%%writefile realface.py\n' + more, steps, check, "everyone('prepare', PREPARE_MIN)\ntrain(TRAIN_H + 0.2)", end]
        write(name, text, cells)


def main():
    code = open(os.path.join(HERE, 'fastface.py'), encoding='utf-8').read()
    for job, (name, what, prep, hours) in JOBS.items():
        text = (f'# Anamnesis: {what}\n**Settings:** Accelerator *GPU T4 x2*, Internet *On*. Then *Save Version > Save & Run All (Commit)*.\n\n'
                'The first minutes are a rehearsal of every step; the log says `REHEARSAL PASSED`. Public clips only (HDTF).\n\n'
                'If the log ends with `NOT FINISHED`: open the notebook, *Add Input > Notebook Output Files >* this notebook, and run it again. It goes on from where it stopped.')
        cells = [SETUP.replace('@JOB@', job).replace('@PREP@', str(prep)).replace('@TRAIN@', str(hours)), '%%writefile fastface.py\n' + code, STEPS, CHECK, GO, END]
        write(name, text, cells)
    real(code)


if __name__ == '__main__':
    main()
