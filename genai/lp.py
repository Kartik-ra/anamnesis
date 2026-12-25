# Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
"""LivePortrait (MIT, KwaiVGI) as Anamnesis's generative decoder, run with ONNX Runtime.

Encoder side: motion_extractor turns a face crop into 69 numbers (head rotation, position,
scale, 63 expression offsets). Decoder side: from ONE source photo (appearance features +
canonical keypoints, sent once) and those numbers, warping_spade generates the frame.
"""
import os
import numpy as np
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
M = os.path.join(HERE, 'models')
N_CH = 69  # pitch, yaw, roll (degrees), tx, ty, scale, exp[63]


def _session(name, gpu=True):
    so = ort.SessionOptions()
    so.log_severity_level = 3
    prov = [p for p in ('CUDAExecutionProvider', 'DmlExecutionProvider', 'CPUExecutionProvider') if p in ort.get_available_providers()] if gpu else ['CPUExecutionProvider']
    return ort.InferenceSession(os.path.join(M, name), so, providers=prov)


def _deg(logits):
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    return float((p * np.arange(66)).sum() * 3 - 97.5)


def rotation(pitch, yaw, roll):
    x, y, z = np.radians([pitch, yaw, roll])
    rx = np.array([[1, 0, 0], [0, np.cos(x), -np.sin(x)], [0, np.sin(x), np.cos(x)]])
    ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    rz = np.array([[np.cos(z), -np.sin(z), 0], [np.sin(z), np.cos(z), 0], [0, 0, 1]])
    return (rz @ ry @ rx).T.astype(np.float32)


def to_input(img_rgb256):
    return (img_rgb256.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]


class LivePortrait:
    def __init__(self, encoder_only=False):
        """encoder_only: load just the motion extractor (the sender never needs the 400 MB generator to read motion)."""
        self.motion = _session('motion_extractor.onnx')
        if encoder_only:
            return
        self.appearance = _session('appearance_feature_extractor.onnx')
        self.stitch = _session('stitching.onnx', gpu=False)
        self.warp = _session('warping_spade-std.onnx')
        self.stitch_in = [i.name for i in self.stitch.get_inputs()]

    def extract(self, img_rgb256):
        """Face crop (256x256 RGB) -> (69 channel values, canonical keypoints 21x3)."""
        pitch, yaw, roll, t, exp, scale, kp = self.motion.run(None, {'img': to_input(img_rgb256)})
        v = np.zeros(N_CH, np.float32)
        v[0], v[1], v[2] = _deg(pitch), _deg(yaw), _deg(roll)
        v[3], v[4] = t[0, 0], t[0, 1]
        v[5] = scale[0, 0]
        v[6:] = exp.reshape(63)
        return v, kp.reshape(21, 3).astype(np.float32)

    def set_source(self, img_rgb256):
        """The one picture sent at call start."""
        self.src_values, self.kp_c = self.extract(img_rgb256)
        self.f_s = self.appearance.run(None, {'img': to_input(img_rgb256)})[0]
        self.x_s = self.keypoints(self.src_values)

    def source_state(self):
        return (self.src_values, self.kp_c, self.f_s, self.x_s)

    def use_state(self, st):
        self.src_values, self.kp_c, self.f_s, self.x_s = st

    def keypoints(self, v):
        R = rotation(v[0], v[1], v[2])
        kp = (self.kp_c @ R + v[6:].reshape(21, 3)) * v[5]
        kp[:, 0] += v[3]
        kp[:, 1] += v[4]
        return kp.astype(np.float32)

    def render(self, v):
        """69 channel values -> 512x512 RGB uint8 frame."""
        x_d = self.keypoints(v)
        feat = np.concatenate([self.x_s.reshape(1, -1), x_d.reshape(1, -1)], axis=1).astype(np.float32)
        delta = self.stitch.run(None, {self.stitch_in[0]: feat})[0].reshape(-1)
        x_d = x_d + delta[:63].reshape(21, 3)
        x_d[:, 0] += delta[63]
        x_d[:, 1] += delta[64]
        out = self.warp.run(None, {'feature_3d': self.f_s, 'kp_driving': x_d[None], 'kp_source': self.x_s[None]})[0]
        return (np.clip(out[0].transpose(1, 2, 0), 0, 1) * 255).astype(np.uint8)
