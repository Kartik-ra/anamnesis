# Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
"""Rate-quality chart for the public benchmark (RAVDESS actors 21-24).

Merges bench_summary.json files (Kaggle: ours; Colab: standard codecs) and draws two panels sharing a log kb/s axis:
LPIPS (lower is better) and identity similarity (higher is better). Standard codecs are grey lines, Anamnesis in blue.

usage: python plot_bench.py <out.png> <bench_summary.json> [more.json ...]
"""
import json
import re
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

INK, INK2, GRID, OURS = '#191919', '#666666', '#e6e6e6', '#257de0'
STD = {'h264': ('H.264', '#9c9c9c', (0, (1, 2))), 'h265': ('H.265', '#7a7a7a', (0, (4, 2))), 'av1': ('AV1', '#4d4d4d', '-')}
OURS_NAMES = {'anamnesis_v1': 'Anamnesis (69 motion numbers)', 'face_tokens_q2': 'face tokens (trained), 2 levels', 'face_tokens_q4': 'face tokens, 4 levels'}


def main():
    out, files = sys.argv[1], sys.argv[2:]
    s = {}
    for f in files:
        s.update(json.load(open(f)))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), dpi=160)
    for ax, key, title in ((axes[0], 'lpips', 'LPIPS to the real video (lower is better)'),
                           (axes[1], 'identity', 'Identity similarity, SFace (higher is better)')):
        for codec, (name, col, ls) in STD.items():
            pts = sorted((v['kbps'], v[key]) for m, v in s.items() if re.fullmatch(codec + r'_\d+k', m) and key in v)
            if pts:
                ax.plot(*zip(*pts), color=col, lw=2, ls=ls, marker='o', ms=4, solid_capstyle='round', label=name)
        for (m, name), mk in zip(OURS_NAMES.items(), ('o', 's', 'D')):
            if m in s and key in s[m]:
                ax.plot(s[m]['kbps'], s[m][key], mk, ms=8, color=OURS, mec='white', mew=1.5, label=name)
        ax.set_xscale('log')
        ticks = [1, 2, 5, 10, 20, 50, 100]
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.minorticks_off()
        ax.set_xlabel('kb/s, video only (key photo included)', color=INK2, fontsize=9)
        ax.set_title(title, color=INK, fontsize=10, loc='left')
        ax.grid(True, color=GRID, lw=0.8)
        ax.tick_params(colors=INK2, labelsize=8)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
        for sp in ('left', 'bottom'):
            ax.spines[sp].set_color('#bdbdbd')
    fig.suptitle('Public benchmark: RAVDESS actors 21-24 (never seen in training), 512 px, 25 frames/s', color=INK, fontsize=11, x=0.01, ha='left')
    h, l = axes[0].get_legend_handles_labels()
    if h:
        fig.legend(h, l, loc='upper left', bbox_to_anchor=(0.005, 0.95), ncol=len(h), frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out, facecolor='white')
    print('wrote', out)


if __name__ == '__main__':
    main()
