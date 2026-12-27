# Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
"""Turn the painted characters (kaggle/avatar_characters) into what the browser needs.

usage (genai/.venv-audio): python live/tools/build_characters.py <characters folder> <picked folder names ...>
For each character: face.webp (cut out), atlas.webp (20 mouths, 11 eye pictures), parts.webp (hair, skin and clothes masks), and in
manifest.json a depth grid and how far each point of the picture follows the head."""
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

SRC, PICKED = sys.argv[1], sys.argv[2:]
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'public', 'characters')
S, G = 1024, 49
MW, MH, EW, EH = 256, 208, 340, 150                                       # atlas cells in pixels
AW, AH = 1024, 5 * MH + 4 * EH
OPEN, KIND = (0, 25, 50, 80, 115), 'nsSw'
EYES = ['mouth_0_n', 'blink_10', 'blink_20', 'blink_30', 'blink_40', 'look_l', 'look_r', 'look_u', 'look_d', 'brow_up', 'brow_down']
SKIN, HAIR, CLOTH = (1, 2, 8, 9, 10, 11, 12, 17), (13,), (18,)
SPOTS = {'m_beard_dream2': (505, 314, 24)}                                # stray marks of the drawing model, painted over: x, y, radius


def load(p):
    a = np.array(Image.open(p).convert('RGB').resize((S, S), Image.LANCZOS))
    if (q := SPOTS.get(os.path.basename(os.path.dirname(p)))):
        a = cv2.inpaint(a, cv2.circle(np.zeros((S, S), np.uint8), q[:2], q[2], 255, -1), 5, cv2.INPAINT_TELEA)
    return a.astype(np.float32)


smooth = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))


def crop(im, box, w, h):
    x, y, bw, bh = [v * S for v in box]
    m = np.float32([[bw / w, 0, x + .5 * bw / w - .5], [0, bh / h, y + .5 * bh / h - .5]])
    return cv2.warpAffine(im, m, (w, h), flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


def one(name):
    d = f'{SRC}/{name}'
    base, lab = load(f'{d}/base.png'), np.asarray(Image.open(f'{d}/labels.png'))
    lab = cv2.resize(lab, (S, S), interpolation=cv2.INTER_NEAREST)
    has = lambda ks: np.isin(lab, ks)
    ref = load(f'{d}/mouth_0_n.webp')

    def painted(k):
        """The painted change on top of the sharp original: only pixels that really moved are replaced."""
        im = load(f'{d}/{k}.webp')
        w = smooth(cv2.GaussianBlur(np.abs(im - ref).max(-1), (0, 0), 5), 3, 14)[..., None]
        return base * (1 - w) + im * w

    ys, xs = np.where(has((10, 11, 12)))
    if len(xs):
        lx0, lx1, ly0, ly1 = xs.min(), xs.max(), ys.min(), ys.max()
    else:                                                                 # lips too thin for the parser: just under the nose
        ys, xs = np.where(has((2,)))
        lx0, lx1, ly0, ly1 = xs.mean() - .036 * S * 2, xs.mean() + .036 * S * 2, ys.max() + .026 * S, ys.max() + .062 * S
    ys, xs = np.where(has((1, 2, 10, 11, 12))); fx0, fx1, fy0, fy1 = np.percentile(xs, 1), np.percentile(xs, 99), ys.min(), np.percentile(ys, 99.7)
    ny = np.where(has((2,)))[0].max()
    ey, ex = np.where(has((4, 5, 6, 7)))
    cx, w = (lx0 + lx1) / 2, max(1.9 * (lx1 - lx0), .52 * (fx1 - fx0))
    top, bot = min(ny + 4, ly0 - 12), min(S - 1, fy1 + .07 * (fy1 - fy0))
    mouth = [(cx - w / 2) / S, top / S, w / S, (bot - top) / S]
    pad = .10 * (ex.max() - ex.min())
    eye = [(ex.min() - pad) / S, (ey.min() - 1.1 * pad) / S, (np.ptp(ex) + 2 * pad) / S, (np.ptp(ey) + 1.9 * pad) / S]

    atlas = np.zeros((AH, AW, 3), np.float32)
    for r, o in enumerate(OPEN):
        for c, k in enumerate(KIND):
            atlas[r * MH:(r + 1) * MH, c * MW:(c + 1) * MW] = crop(painted(f'mouth_{o}_{k}'), mouth, MW, MH)
    for i, k in enumerate(EYES):
        y, x = 5 * MH + i // 3 * EH, i % 3 * EW
        atlas[y:y + EH, x:x + EW] = crop(painted(k), eye, EW, EH)

    # Cut-out: the parser's outline, refined near the edge by the distance from the plain backdrop's colour.
    fg = (lab > 0).astype(np.uint8)
    n, cc, st, _ = cv2.connectedComponentsWithStats(fg)
    fg = (cc == 1 + st[1:, 4].argmax()).astype(np.uint8)
    n, cc, st, _ = cv2.connectedComponentsWithStats(1 - fg)              # small holes are filled
    for i in range(1, n):
        if st[i, 4] < 1500 or (st[i, 1] > .6 * S and st[i, 0] > 40 and st[i, 0] + st[i, 2] < S - 40):  # or an unlabelled neckline
            fg[cc == i] = 1
    back = cv2.GaussianBlur(base * (1 - cv2.dilate(fg, np.ones((25, 25))))[..., None], (0, 0), 60) / np.maximum(cv2.GaussianBlur((1 - cv2.dilate(fg, np.ones((25, 25)))).astype(np.float32), (0, 0), 60), 1e-3)[..., None]
    dist = np.abs(base - back).max(-1)
    band = cv2.dilate(fg, np.ones((17, 17))) - cv2.erode(fg, np.ones((13, 13)))
    a = np.where(band > 0, smooth(dist, 10, 46), fg)
    a = smooth(cv2.GaussianBlur(a.astype(np.float32), (0, 0), 1.3), .22, .92)
    solid = cv2.erode((a > .97).astype(np.uint8), np.ones((5, 5)))         # edge pixels take the colour just inside: no pale fringe
    _, (iy, ix) = distance_transform_edt(1 - solid, return_indices=True)
    near = cv2.GaussianBlur(base[iy, ix], (0, 0), 1.5)
    col = np.where((solid > 0)[..., None], base, near)

    os.makedirs(f'{OUT}/{name}', exist_ok=True)
    u8 = lambda x: np.clip(x + .5, 0, 255).astype(np.uint8)
    Image.fromarray(np.dstack([u8(col), u8(a * 255)])).save(f'{OUT}/{name}/face.webp', quality=88)
    Image.fromarray(u8(atlas)).save(f'{OUT}/{name}/atlas.webp', quality=86)
    # Locks of hair over the clothes are often labelled as clothes: give those pixels to the class whose colour is nearer.
    mean = lambda ks: np.median(base[has(ks)], 0)
    soft = cv2.GaussianBlur(base, (0, 0), 2)
    lock = has(CLOTH) & (np.abs(soft - mean(HAIR)).sum(-1) < .8 * np.abs(soft - mean(CLOTH)).sum(-1))
    lock = cv2.morphologyEx(lock.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7))) > 0
    if lock.mean() > .004 and name.startswith('f_long'):
        lab = np.where(lock, HAIR[0], lab)
    parts = np.dstack([cv2.GaussianBlur(has(k).astype(np.float32)[iy, ix], (0, 0), 3) for k in (HAIR, SKIN, CLOTH)])
    Image.fromarray(cv2.resize(u8(parts * 255), (512, 512), interpolation=cv2.INTER_AREA)).save(f'{OUT}/{name}/parts.webp', quality=80)

    # Shape: an egg for the head with a small nose; it follows the head fully above the chin and not at all at the shoulders.
    hy = np.where(has(HAIR))[0].min()
    c = np.array([(fx0 + fx1) / 2, (min(hy, fy0) + fy1) / 2]); rx, ry = .64 * (fx1 - fx0), .56 * (fy1 - min(hy, fy0))
    q = np.linspace(0, S, G); X, Y = np.meshgrid(q, q)
    e = 1 - ((X - c[0]) / rx) ** 2 - ((Y - c[1]) / ry) ** 2
    depth = rx * .95 * np.sqrt(np.maximum(e, 0)) - .28 * rx
    nx = (np.where(has((2,)))[1].mean(), np.where(has((2,)))[0].mean())
    depth += .20 * rx * np.exp(-((X - nx[0]) / (.16 * rx)) ** 2 - ((Y - nx[1] - .05 * ry) / (.22 * ry)) ** 2)
    depth = cv2.GaussianBlur(depth.astype(np.float32), (0, 0), 1.2)
    follow = 1 - smooth(Y, fy1 - .04 * ry, fy1 + .42 * ry)
    k = 1000 / S
    lum = lambda ks: [round(float(v), 1) for v in np.median(base[has(ks)], 0)]
    hair_low = np.percentile(np.where(has(HAIR))[0], 98)
    female = name.startswith('f_')
    return dict(id=name, gender=2 if female else 1, hairLen=int(np.digitize((hair_low - fy0) / (fy1 - fy0), (.8, 1.2))), beard=int('beard' in name),
                hair=lum(HAIR), skin=lum((1, 2)), cloth=lum(CLOTH), centre=[round(c[0] * k, 1), round((fy1 - .1 * ry) * k, 1)],
                follow=[round(float(v), 3) for v in follow.ravel()], depth=[round(float(v) * k, 1) for v in depth.ravel()],
                mouthBox=[round(v, 5) for v in mouth], eyeBox=[round(v, 5) for v in eye])


if __name__ == '__main__':
    cs = [one(n) for n in PICKED]
    json.dump(dict(grid=G, mouthCell=[MW / AW, MH / AH, 0, 0], eyeCell=[EW / AW, EH / AH, 0, 5 * MH / AH], characters=cs), open(f'{OUT}/manifest.json', 'w'), separators=(',', ':'))
    print({c['id']: (c['hairLen'], c['skin'], c['mouthBox'], c['eyeBox']) for c in cs})
    print(sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(OUT) for f in fs) // 1024, 'kB in all')
