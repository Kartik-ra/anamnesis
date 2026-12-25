# Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
"""Anamnesis bitstream for LivePortrait motion: the same ideas as the live codec.
8-bit quantisation per channel, a perceptual dead band (a channel is re-sent only when it moved
more than a just-noticeable step), changed channels only (pairs or bitmask, whichever is
smaller), DTX when nothing changed, a full refresh every 3 s, 4-byte compressed header (ROHC).
Every byte is counted; the decoder only ever sees what the bytes say."""
import numpy as np

N = 69
LO = np.array([-45, -45, -45, -1.0, -1.0, 0.6] + [-0.24] * 63, np.float32)
HI = np.array([45, 45, 45, 1.0, 1.0, 2.2] + [0.24] * 63, np.float32)
STEP = (HI - LO) / 255
HEADER = 4
MASK = (N + 7) // 8


def quantize(v):
    return np.clip(np.round((v - LO) / STEP), 0, 255).astype(np.int32)


def dequantize(q):
    return (LO + q * STEP).astype(np.float32)


def clipped(values):
    """Share of frames in which some channel lies outside the range the 8 bits can express."""
    v = np.asarray(values)
    return float(((v < LO - STEP) | (v > HI + STEP)).any(1).mean())


def encode(values, fps=25, dead=(1, 1, 2), refresh_s=3.0):
    """values: (T, 69). dead: dead band in quantisation steps for (pose, position/scale, expression).
    Returns list of packet sizes per frame (0 = nothing sent) and the decoded values."""
    th = np.array([dead[0]] * 3 + [dead[1]] * 3 + [dead[2]] * 63)
    sent = None
    sizes, decoded = [], []
    last_refresh = -1e9
    for i, v in enumerate(values):
        q = quantize(v)
        t = i / fps
        if sent is None or t - last_refresh >= refresh_s:
            sent = q.copy()
            last_refresh = t
            sizes.append(HEADER + N)
        else:
            ch = np.nonzero(np.abs(q - sent) >= th)[0]
            if len(ch) == 0:
                sizes.append(0)
            else:
                sent[ch] = q[ch]
                sizes.append(HEADER + min(1 + 2 * len(ch), MASK + len(ch)))
        decoded.append(dequantize(sent))
    return np.array(sizes), np.array(decoded)


def bitrate(sizes, fps=25):
    return sizes.sum() * 8 / (len(sizes) / fps)
