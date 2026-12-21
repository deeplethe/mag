"""Draws assets/banner.png (2560x840): the name on the left, the paper's overview figure on the right.
Fonts: Marcellus SC and Manrope (SIL OFL 1.1), passed as paths.
The dark version inverts the lightness of the figure (hue kept) and sets it on black.
usage: python banner.py MarcellusSC-Regular.ttf Manrope-Medium.ttf [dark]"""
import sys, pathlib
import numpy as np
from matplotlib.colors import to_rgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

D = pathlib.Path(__file__).parent
title = fm.FontProperties(fname=sys.argv[1]); text = fm.FontProperties(fname=sys.argv[2])
DARK = len(sys.argv) > 3 and sys.argv[3] == 'dark'
BG = '#000000' if DARK else 'white'
INK, TEAL = ('#e6edf3', '#6cc7c7') if DARK else ('#16191d', '#0f6b6b')
W, H = 12.8, 4.2
fig = plt.figure(figsize=(W, H), dpi=200); fig.patch.set_facecolor(BG)
img = plt.imread(D / "overview.png")[..., :3]; ih, iw = img.shape[:2]
if DARK:
    inv = img + (1 - img.max(-1, keepdims=True) - img.min(-1, keepdims=True))     # lightness inverted, hue and chroma kept
    bg, fg = np.array(to_rgb(BG)), np.array(to_rgb('#e6edf3'))
    img = np.clip(bg + inv * (fg - bg), 0, 1)
h = 0.90; w = h * H * iw / ih / W                      # the figure keeps its proportions
a = fig.add_axes([1 - 0.03 - w, (1 - h) / 2, w, h]); a.imshow(img, interpolation='lanczos'); a.axis('off')
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off'); ax.patch.set_alpha(0)
x = 0.95
ax.text(x - 0.03, H / 2 + 0.55, "MAG", fontproperties=title, fontsize=66, color=INK, va='center', ha='left')
ax.text(x, H / 2 - 0.42, "The RAG Pipeline Inside One Model", fontproperties=title, fontsize=17.5, color=INK, va='center', ha='left')
ax.text(x, H / 2 - 0.90, "One 4B model, one adapter, one GPU", fontproperties=text, fontsize=12.5, color=TEAL, va='center', ha='left')
fig.savefig(D / ("banner_dark.png" if DARK else "banner.png"), dpi=200, facecolor=BG)
