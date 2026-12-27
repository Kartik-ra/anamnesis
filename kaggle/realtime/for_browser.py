# Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
"""Turns the trained networks into the smaller, faster files the live call loads (16-bit weights, inputs stay 32-bit).

  python kaggle/realtime/for_browser.py <folder with the .onnx files> [output folder, default live/public/models]
"""
import os
import shutil
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.transformers import float16

HERE = os.path.dirname(os.path.abspath(__file__))
# Sampling positions stay 32-bit: in 16 bits they would be off by up to a quarter of a pixel.
KEEP32 = {'face_draw': ['GridSample', 'Resize'], 'face_photo': [], 'motion_fast': [],
          'detail_draw': ['GridSample', 'Resize'], 'detail_photo': [], 'detail_write': ['GridSample', 'Round']}


def in_order(g):
    """The converter adds nodes at the end; ONNX wants every node after the ones it reads."""
    known = {i.name for i in g.input} | {i.name for i in g.initializer} | {''}
    todo, done = list(g.node), []
    while todo:
        ready = [n for n in todo if all(i in known for i in n.input)]
        assert ready, 'the network has a loop'
        for n in ready:
            known.update(n.output)
        done += ready
        ids = {id(n) for n in ready}
        todo = [n for n in todo if id(n) not in ids]
    done = [onnx.NodeProto.FromString(n.SerializeToString()) for n in done]
    del g.node[:]
    g.node.extend(done)


def run(path, feeds):
    return ort.InferenceSession(path, providers=['CPUExecutionProvider']).run(None, feeds)


def convert(src, dst, name):
    a, b, tmp = os.path.join(src, name + '.onnx'), os.path.join(dst, name + '.onnx'), os.path.join(dst, name + '.tmp.onnx')
    o = ort.SessionOptions()
    o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    o.optimized_model_filepath = tmp
    s = ort.InferenceSession(a, o, providers=['CPUExecutionProvider'])
    rng = np.random.default_rng(0)
    feeds = {i.name: (rng.random(i.shape) * (0.5 if i.name in ('ks', 'kd') else 1)).astype(np.float32) for i in s.get_inputs()}
    m = float16.convert_float_to_float16(onnx.load(tmp), keep_io_types=True, op_block_list=float16.DEFAULT_OP_BLOCK_LIST + KEEP32[name])
    os.remove(tmp)
    in_order(m.graph)
    onnx.checker.check_model(m)
    onnx.save(m, b)
    gap = max(float(np.abs(x - y).max()) for x, y in zip(run(a, feeds), run(b, feeds)))
    print(f'{name}: {os.path.getsize(a) / 1e6:.1f} -> {os.path.getsize(b) / 1e6:.1f} MB, largest difference {gap:.4f}')


if __name__ == '__main__':
    src = sys.argv[1]
    dst = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, '..', '..', 'live', 'public', 'models')
    for n in KEEP32:
        if os.path.exists(os.path.join(src, n + '.onnx')):
            convert(src, dst, n)
    shutil.copy(os.path.join(HERE, '..', '..', 'genai', 'models', 'stitching.onnx'), os.path.join(dst, 'stitching.onnx'))
