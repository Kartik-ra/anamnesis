# Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
"""Cross-modal prediction: the voice predicts the face (Wyner-Ziv style side information).

The receiver already holds the voice tokens. Lip and jaw motion is largely determined by speech, so the receiver
can predict the 63 expression values from the voice, and the sender only has to send the correction
(H(face | voice) instead of H(face)). Here the predictor is a ridge regression from Mimi's quantised voice
latent (computed from the tokens alone, so the receiver can compute it too) with +-0.2 s of context.

It is trained on the first part of a clip (an "enrolment" of the speaker) and tested on the rest, so every number
below is on speech the predictor has never seen.
usage (audio venv): python lips.py runs/<name> [train_fraction=0.6]  -> runs/<name>/lips.json, lips_model.npz"""
import json
import lzma
import os
import sys

import numpy as np

import anam

LIP_KP = [6, 12, 14, 17, 19, 20]  # LivePortrait lip keypoints
LIP_CH = [6 + 3 * k + a for k in LIP_KP for a in range(3)]  # their x,y,z offsets in the 69-value vector


def features(lat, n, ctx=5, dim=48, basis=None, train=None):
    """lat (512, T12.5) -> (n, (2*ctx+1)*dim) at 25 fps, context of +-ctx frames (40 ms each)."""
    t = np.arange(n) / 2.0  # 25 fps frame i sits at latent frame i/2
    x = np.stack([np.interp(t, np.arange(lat.shape[1]), lat[c]) for c in range(lat.shape[0])], 1)
    if basis is None:  # fitted on the training part only, never on the seconds it is tested on
        x_tr = x[:train or n]
        mu = x_tr.mean(0)
        _, _, vt = np.linalg.svd(x_tr - mu, full_matrices=False)
        basis = (mu, vt[:dim], ((x_tr - mu) @ vt[:dim].T).std(0) + 1e-6)
    mu, vt, sd = basis
    z = (x - mu) @ vt.T / sd
    pad = np.pad(z, ((ctx, ctx), (0, 0)), mode='edge')
    return np.concatenate([pad[k:k + n] for k in range(2 * ctx + 1)], 1), basis


def code_bytes(vals, fps=25):
    return len(lzma.compress(anam.motion_encode(vals, fps=fps), preset=9 | lzma.PRESET_EXTREME))


def main():
    run = sys.argv[1]
    frac = float(sys.argv[2]) if len(sys.argv) > 2 else 0.6
    vals = np.load(os.path.join(run, 'motion.npy')).astype(np.float32)
    lat = np.load(os.path.join(run, 'voice_latent.npy'))
    n = len(vals)
    s = int(n * frac)
    X, basis = features(lat, n, train=s)
    Y = vals[:, 6:]
    mu_y = Y[:s].mean(0)
    best = None
    for lam in (1, 10, 100, 1000, 1e4):  # pick the ridge strength on the last fifth of the training part
        v = int(s * 0.8)
        A = X[:v]
        W = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ (Y[:v] - mu_y))
        err = ((X[v:s] @ W + mu_y - Y[v:s]) ** 2).mean()
        if best is None or err < best[0]:
            best = (err, lam)
    lam = best[1]
    W = np.linalg.solve(X[:s].T @ X[:s] + lam * np.eye(X.shape[1]), X[:s].T @ (Y[:s] - mu_y))
    pred = X @ W + mu_y

    test = slice(s, n)
    yt, pt = Y[test], pred[test]
    r2 = 1 - ((yt - pt) ** 2).sum(0) / (((yt - yt.mean(0)) ** 2).sum(0) + 1e-12)
    lip_cols = [c - 6 for c in LIP_CH]
    var = yt.var(0)
    r2_lip_weighted = float((r2[lip_cols] * var[lip_cols]).sum() / var[lip_cols].sum())
    r2_all_weighted = float((r2 * var).sum() / var.sum())
    corr_lip = [float(np.corrcoef(yt[:, c], pt[:, c])[0, 1]) for c in lip_cols if var[c] > 1e-10]

    # predictive coding on the test part: send (value - prediction) for the expression channels only
    raw = vals[test]
    resid = raw.copy()
    resid[:, 6:] = raw[:, 6:] - pt
    b_raw, b_res = code_bytes(raw), code_bytes(resid)
    dec_raw = anam.motion_decode(anam.motion_encode(raw), len(raw))
    dec_res = anam.motion_decode(anam.motion_encode(resid), len(raw))
    dec_res[:, 6:] += pt
    e_raw = float(np.sqrt(((dec_raw[:, 6:] - raw[:, 6:]) ** 2).mean()))
    e_res = float(np.sqrt(((dec_res[:, 6:] - raw[:, 6:]) ** 2).mean()))
    # voice-only face: expression from the voice, nothing sent (rung 1 of the ladder)
    e_voice_only = float(np.sqrt(((pt - raw[:, 6:]) ** 2).mean()))
    e_hold_mean = float(np.sqrt(((mu_y - raw[:, 6:]) ** 2).mean()))
    sec = (n - s) / 25
    out = {'train_s': s / 25, 'test_s': sec, 'ridge_lambda': lam,
           'r2_lip_channels_weighted': r2_lip_weighted, 'r2_all_expression_weighted': r2_all_weighted,
           'corr_lip_channels_median': float(np.median(corr_lip)),
           'motion_bps_plain': b_raw * 8 / sec, 'motion_bps_with_voice_prediction': b_res * 8 / sec,
           'saving_pct': 100 * (1 - b_res / b_raw),
           'expr_rms_plain': e_raw, 'expr_rms_with_prediction': e_res,
           'expr_rms_voice_only_no_motion_sent': e_voice_only, 'expr_rms_neutral_face': e_hold_mean}
    np.savez(os.path.join(run, 'lips_model.npz'), W=W, mu_y=mu_y, mu_x=basis[0], vt=basis[1], sd=basis[2], lam=lam)
    np.save(os.path.join(run, 'lips_pred.npy'), pred.astype(np.float32))
    json.dump(out, open(os.path.join(run, 'lips.json'), 'w'), indent=1)
    for k, v in out.items():
        print(f'{k:40s} {v:.4f}' if isinstance(v, float) else f'{k:40s} {v}')


if __name__ == '__main__':
    main()
