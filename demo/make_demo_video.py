"""Render demo/demo.mp4 (84 s, 1280x720) from real model outputs.

Inputs (all real outputs, nothing invented):
  demo/video_data/*_sentence_scores.csv   scripts/predict.py with the v1.0 checkpoint (ra_bert_seed42)
  DimABSA human valence for the restaurant sentence and the brand table: demo/sample_output.txt
Requires ffmpeg and the Inter / DejaVu Sans Mono fonts.

    python demo/make_demo_video.py stills   # one still per scene, for checking
    python demo/make_demo_video.py          # full render
"""
import os
import subprocess
import sys

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1280, 720, 30
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "video_build")
os.makedirs(OUT, exist_ok=True)
F = "/usr/share/fonts/opentype/inter/"
def font(w, s): return ImageFont.truetype(F + {"r": "Inter-Regular.otf", "m": "Inter-Medium.otf", "b": "Inter-Bold.otf", "sb": "Inter-SemiBold.otf"}[w], s)
MONO = lambda s: ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", s)
BG, INK, INK2, MUTED, LINE = (250, 250, 248), (25, 25, 25), (90, 90, 90), (150, 150, 150), (225, 225, 222)
BLUE, ORANGE, GREEN, CARD = (37, 125, 224), (235, 104, 52), (42, 157, 143), (255, 255, 255)
TERM_BG, TERM_INK = (30, 33, 40), (225, 228, 232)

S2 = pd.read_csv(os.path.join(HERE, "video_data", "laptop_sentence_scores.csv"))      # checkpoint output
S1 = pd.read_csv(os.path.join(HERE, "video_data", "restaurant_sentence_scores.csv"))  # checkpoint output
HUMAN = {"meat sandwiches": 8.12, "meatless menu": 6.17, "peanut butter": 4.75}
BRANDS = [("samsung", 6.59, 0.724), ("asus", 6.23, 0.437), ("macbook", 5.80, 0.125), ("acer", 5.54, 0.009),
          ("dell", 5.10, -0.147), ("microsoft", 5.03, -0.264), ("lenovo", 3.71, -0.414), ("hp", 4.03, -0.553)]


def ease(x): x = min(max(x, 0.0), 1.0); return 1 - (1 - x) ** 3
def prog(t, a, b): return ease((t - a) / (b - a)) if b > a else float(t >= a)
def blend(c1, c2, a): return tuple(int(c1[i] + (c2[i] - c1[i]) * a) for i in range(3))


def header(d, step, title, sub=None):
    d.text((60, 42), f"{step}", font=font("sb", 18), fill=ORANGE)
    d.text((60, 66), title, font=font("b", 36), fill=INK)
    if sub: d.text((60, 114), sub, font=font("r", 20), fill=INK2)
    d.line((60, 152, W - 60, 152), fill=LINE, width=2)


def footer(d, text="Learning Relative Attribute Representations for ABSA  ·  real model outputs"):
    d.text((60, H - 40), text, font=font("r", 15), fill=MUTED)


def rrect(d, box, r, fill, outline=None, width=1): d.rounded_rectangle(box, r, fill=fill, outline=outline, width=width)


def label_color(lab): return {"positive": BLUE, "negative": ORANGE}.get(lab, MUTED)


def wrap_sentence_with_highlights(d, x, y, sentence, aspects, shown, f, maxw, colors):
    """Draw sentence word by word, highlighting aspect spans (by char index)."""
    spans = []
    low = sentence.lower()
    for i, a in enumerate(aspects):
        s = low.find(a.lower()); spans.append((s, s + len(a), i))
    words, pos = [], 0
    for wtok in sentence.split(" "):
        start = sentence.find(wtok, pos); words.append((wtok, start)); pos = start + len(wtok)
    cx, cy, lh = x, y, int(f.size * 1.6)
    for wtok, start in words:
        ww = d.textlength(wtok + " ", font=f)
        if cx + ww > x + maxw: cx, cy = x, cy + lh
        hit = [i for s, e, i in spans if s <= start < e]
        if hit and hit[0] < shown:
            c = colors[hit[0]]
            tw = d.textlength(wtok, font=f)
            rrect(d, (cx - 4, cy - 4, cx + tw + 4, cy + f.size + 8), 6, blend(BG, c, 0.18), outline=c, width=2)
            d.text((cx, cy), wtok, font=f, fill=INK)
        else:
            d.text((cx, cy), wtok, font=f, fill=INK)
        cx += ww
    return cy + lh


# ---------------- scenes: each is (duration, draw(t) -> Image) ----------------
def s_title(t):
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
    a = prog(t, 0.2, 1.2)
    d.text((80, 200), "Learning Relative Attribute", font=font("b", 56), fill=blend(BG, INK, a))
    d.text((80, 268), "Representations for Aspect-Based", font=font("b", 56), fill=blend(BG, INK, a))
    d.text((80, 336), "Sentiment Analysis", font=font("b", 56), fill=blend(BG, INK, a))
    b = prog(t, 1.2, 2.2)
    d.text((80, 430), "An 80-second demo: one sentence, its aspects, their sentiment,", font=font("r", 24), fill=blend(BG, INK2, b))
    d.text((80, 464), "how positively each is described, and how they rank.", font=font("r", 24), fill=blend(BG, INK2, b))
    c = prog(t, 2.2, 3.0)
    d.rectangle((80, 520, 80 + int(220 * c), 524), fill=ORANGE)
    d.text((80, 560), "Every number shown is a real output of the released checkpoint (v1.0) or the saved results.",
           font=font("r", 17), fill=blend(BG, MUTED, c))
    return im


def s_input(t):
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
    header(d, "STEP 1 · INPUT", "A review sentence and its aspect terms",
           "Aspect terms are given as input, as in SemEval-style aspect-term sentiment analysis.")
    sent = "Battery life is great, the screen is fine and the keyboard is terrible"
    n = int(len(sent) * prog(t, 0.3, 2.6))
    rrect(d, (60, 190, W - 60, 330), 14, CARD, outline=LINE, width=2)
    d.text((90, 205), "REVIEW", font=font("sb", 15), fill=MUTED)
    aspects = ["battery life", "screen", "keyboard"]
    cols = [GREEN, GREEN, GREEN]
    if n < len(sent):
        d.text((90, 240), sent[:n] + ("|" if int(t * 3) % 2 == 0 else ""), font=font("m", 30), fill=INK)
    else:
        shown = int(prog(t, 3.0, 6.0) * 3 + 0.0001)
        wrap_sentence_with_highlights(d, 90, 240, sent, aspects, shown, font("m", 30), W - 180, cols)
    for i, a in enumerate(aspects):
        p = prog(t, 3.0 + i, 3.6 + i)
        if p > 0:
            x = 60 + i * 300
            rrect(d, (x, 370, x + 270, 440), 12, blend(BG, CARD, p), outline=blend(BG, GREEN, p), width=2)
            d.text((x + 20, 382), f"aspect {i + 1}", font=font("r", 15), fill=blend(BG, MUTED, p))
            d.text((x + 20, 403), a, font=font("sb", 24), fill=blend(BG, INK, p))
    p = prog(t, 6.5, 7.5)
    d.text((60, 480), "→  model: BERT-base with aspect-aware attention pooling, trained on SemEval-2014 labels",
           font=font("r", 20), fill=blend(BG, INK2, p))
    d.text((60, 512), "    and on pairs of aspects ordered by DimABSA human valence ratings.",
           font=font("r", 20), fill=blend(BG, INK2, p))
    footer(d)
    return im


def s_terminal(t):
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
    header(d, "STEP 2 · RUN", "One command, on a CPU", "scripts/predict.py with the released checkpoint")
    rrect(d, (60, 180, W - 60, 640), 14, TERM_BG)
    for i, c in enumerate([(237, 106, 94), (245, 191, 79), (98, 197, 84)]):
        d.ellipse((84 + i * 22, 198, 98 + i * 22, 212), fill=c)
    cmd = ['$ python scripts/predict.py --model checkpoints/ra_bert_seed42 \\',
           '    --sentence "Battery life is great, the screen is fine and the keyboard is terrible" \\',
           '    --aspects "battery life" screen keyboard']
    total = sum(len(c) for c in cmd); n = int(total * prog(t, 0.3, 3.5))
    y = 240; mf = MONO(17)
    for c in cmd:
        k = max(0, min(len(c), n)); n -= len(c)
        d.text((90, y), c[:k], font=mf, fill=TERM_INK); y += 28
    if prog(t, 4.0, 4.01) > 0:
        rows = ["      aspect predicted  p_negative  p_neutral  p_positive  positivity  opinion_strength"]
        for _, r in S2.iterrows():
            rows.append(f"{r.aspect:>12} {r.predicted:>9} {r.p_negative:>11.3f} {r.p_neutral:>10.3f} {r.p_positive:>11.3f} {r.positivity:>11.3f} {r.opinion_strength:>17.3f}")
        rows += ["", "most to least positively described: battery life > screen > keyboard"]
        k = int(len(rows) * prog(t, 4.0, 6.0) + 0.999)
        y = 350
        for i, row in enumerate(rows[:k]):
            d.text((90, y), row, font=MONO(15), fill=(160, 200, 255) if i == 0 else ((255, 200, 140) if "most" in row else TERM_INK))
            y += 26
    footer(d)
    return im


def s_sentiment(t):
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
    header(d, "STEP 3 · PREDICTED SENTIMENT", "The class label for each aspect", "negative / neutral / positive, with probabilities")
    for i, (_, r) in enumerate(S2.iterrows()):
        p = prog(t, 0.4 + i * 0.9, 1.2 + i * 0.9)
        y = 190 + i * 140
        rrect(d, (60, y, W - 60, y + 120), 14, blend(BG, CARD, p), outline=blend(BG, LINE, p), width=2)
        d.text((90, y + 22), r.aspect, font=font("sb", 30), fill=blend(BG, INK, p))
        lab = r.predicted; c = label_color(lab)
        rrect(d, (90, y + 68, 90 + 120, y + 100), 16, blend(BG, blend(BG, c, 0.2), p))
        d.text((105, y + 72), lab, font=font("sb", 18), fill=blend(BG, c, p))
        x0, bw = 420, 640
        for j, (name, col) in enumerate([("negative", ORANGE), ("neutral", MUTED), ("positive", BLUE)]):
            v = r[f"p_{name}"]; yy = y + 18 + j * 30
            d.text((x0, yy), name, font=font("r", 16), fill=blend(BG, INK2, p))
            d.rounded_rectangle((x0 + 90, yy + 4, x0 + 90 + bw, yy + 18), 7, fill=blend(BG, LINE, p))
            g = prog(t, 1.0 + i * 0.9, 2.4 + i * 0.9)
            if v * g > 0.003:
                d.rounded_rectangle((x0 + 90, yy + 4, x0 + 90 + max(8, int(bw * v * g)), yy + 18), 7, fill=col)
            d.text((x0 + 100 + bw, yy), f"{v * g:.3f}", font=font("m", 16), fill=blend(BG, INK, p))
    p = prog(t, 6.0, 7.0)
    d.text((60, 625), "A label says which way an opinion goes. \"Fine\" and \"great\" both become positive.",
           font=font("m", 22), fill=blend(BG, INK, p))
    footer(d)
    return im


def s_attributes(t):
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
    header(d, "STEP 4 · RELATIVE ATTRIBUTES", "How positively, and how strongly?",
           "Two scores per aspect, learned from ordered pairs. Only their order is meaningful.")
    panels = [("positivity", "Positivity", -3.5, 5.0), ("opinion_strength", "Opinion strength", -1.0, 3.5)]
    for pi, (col, title, lo, hi) in enumerate(panels):
        x0 = 60 + pi * 600; x1 = x0 + 540
        p = prog(t, 0.3 + pi * 2.5, 1.0 + pi * 2.5)
        d.text((x0, 180), title, font=font("b", 26), fill=blend(BG, INK, p))
        zx = x0 + 150 + int((0 - lo) / (hi - lo) * (x1 - x0 - 200))
        d.line((zx, 230, zx, 520), fill=blend(BG, LINE, p), width=2)
        d.text((zx - 4, 524), "0", font=font("r", 14), fill=blend(BG, MUTED, p))
        for i, (_, r) in enumerate(S2.iterrows()):
            y = 250 + i * 90
            d.text((x0, y + 8), r.aspect, font=font("m", 20), fill=blend(BG, INK, p))
            v = r[col] * prog(t, 0.8 + pi * 2.5 + i * 0.3, 2.0 + pi * 2.5 + i * 0.3)
            px = zx + int(v / (hi - lo) * (x1 - x0 - 200))
            c = BLUE if (pi == 0 and r[col] >= 0) else (ORANGE if pi == 0 else GREEN)
            if abs(px - zx) > 2:
                d.rounded_rectangle((min(zx, px), y + 4, max(zx, px), y + 38), 6, fill=c)
            d.text((max(zx, px) + 8 if v >= 0 else min(zx, px) - 62, y + 10), f"{v:+.2f}", font=font("sb", 18), fill=INK)
    p = prog(t, 6.5, 7.5)
    rrect(d, (60, 560, W - 60, 650), 14, blend(BG, (253, 235, 227), p))
    d.text((84, 574), "The screen is \"fine\": still labelled positive, but described less positively than the battery,",
           font=font("m", 21), fill=blend(BG, INK, p))
    d.text((84, 606), "and with the weakest opinion of the three. A label cannot express either difference.",
           font=font("m", 21), fill=blend(BG, INK, p))
    footer(d)
    return im


def s_ranking(t):
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
    header(d, "STEP 5 · RELATIVE RANKING", "Most to least positively described", "sorted by the positivity score")
    order = S2.sort_values("positivity", ascending=False)
    for i, (_, r) in enumerate(order.iterrows()):
        p = prog(t, 0.4 + i * 0.8, 1.2 + i * 0.8)
        x = 90 + i * 400; y = 260 + int((1 - p) * 30)
        rrect(d, (x, y, x + 300, y + 150), 18, blend(BG, CARD, p), outline=blend(BG, BLUE if r.positivity > 0 else ORANGE, p), width=3)
        d.text((x + 24, y + 18), f"#{i + 1}", font=font("b", 30), fill=blend(BG, MUTED, p))
        d.text((x + 24, y + 62), r.aspect, font=font("b", 30), fill=blend(BG, INK, p))
        d.text((x + 24, y + 108), f"positivity {r.positivity:+.2f}", font=font("r", 18), fill=blend(BG, INK2, p))
        if i < 2:
            q = prog(t, 1.2 + i * 0.8, 1.8 + i * 0.8)
            d.text((x + 318, y + 50), ">", font=font("b", 48), fill=blend(BG, INK, q))
    p = prog(t, 3.5, 4.5)
    d.text((90, 490), "Within-sentence comparison on the DimABSA test sets: 80.3% (restaurants) and 78.2% (laptops)",
           font=font("r", 21), fill=blend(BG, INK2, p))
    d.text((90, 522), "of aspect pairs ordered as the human ratings order them (3-seed mean).", font=font("r", 21), fill=blend(BG, INK2, p))
    footer(d)
    return im


def s_human(t):
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
    header(d, "STEP 6 · CHECKED AGAINST HUMANS", "A DimABSA test sentence the model never saw",
           "Human valence ratings (1–9, averaged over annotators) vs. model positivity")
    sent = "I can't vouch for the peanut butter or meatless menu , but the meat sandwiches that we bought were absolutely phenomenal"
    p = prog(t, 0.2, 1.0)
    rrect(d, (60, 172, W - 60, 268), 12, blend(BG, CARD, p), outline=blend(BG, LINE, p), width=2)
    wrap_sentence_with_highlights(d, 84, 188, sent, ["peanut butter", "meatless menu", "meat sandwiches"],
                                  3 if p > 0.5 else 0, font("m", 21), W - 170, [GREEN] * 3)
    rows = S1.assign(human=S1.aspect.map(HUMAN)).sort_values("human", ascending=False)
    d.text((90, 300), "aspect", font=font("sb", 17), fill=MUTED)
    d.text((420, 300), "human valence", font=font("sb", 17), fill=MUTED)
    d.text((660, 300), "model positivity", font=font("sb", 17), fill=MUTED)
    d.text((920, 300), "predicted label", font=font("sb", 17), fill=MUTED)
    for i, (_, r) in enumerate(rows.iterrows()):
        q = prog(t, 1.2 + i * 0.7, 1.9 + i * 0.7); y = 340 + i * 56
        d.text((90, y), r.aspect, font=font("m", 24), fill=blend(BG, INK, q))
        d.text((420, y), f"{r.human:.2f}", font=font("sb", 24), fill=blend(BG, INK, q))
        d.text((660, y), f"{r.positivity:+.2f}", font=font("sb", 24), fill=blend(BG, INK, q))
        d.text((920, y), r.predicted, font=font("m", 22), fill=blend(BG, label_color(r.predicted), q))
    q = prog(t, 4.2, 5.0)
    rrect(d, (60, 520, W - 60, 640), 14, blend(BG, (230, 244, 241), q))
    d.text((84, 534), "✓  Same order as the humans: meat sandwiches > meatless menu > peanut butter",
           font=font("sb", 22), fill=blend(BG, INK, q))
    d.text((84, 572), "The labels are less informative: two aspects are both called negative, although humans rated",
           font=font("r", 20), fill=blend(BG, INK2, q))
    d.text((84, 600), "the meatless menu clearly higher (6.17 vs 4.75). The positivity score keeps that difference.",
           font=font("r", 20), fill=blend(BG, INK2, q))
    footer(d)
    return im


def s_brands(t):
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
    header(d, "STEP 7 · ACROSS REVIEWS", "Ranking laptop brands from all their mentions",
           "Mean score over every test mention (≥ 8 mentions); main-experiment model, seed 42")
    hum = sorted(BRANDS, key=lambda b: -b[1]); mod = sorted(BRANDS, key=lambda b: -b[2])
    for ci, (title, lst, key, fmt) in enumerate([("Human order (mean valence)", hum, 1, "{:.2f}"),
                                                ("Model order (mean positivity)", mod, 2, "{:+.3f}")]):
        x = 120 + ci * 560
        p = prog(t, 0.3 + ci * 1.2, 1.0 + ci * 1.2)
        d.text((x, 175), title, font=font("b", 22), fill=blend(BG, INK, p))
        for i, b in enumerate(lst):
            q = prog(t, 0.6 + ci * 1.2 + i * 0.12, 1.2 + ci * 1.2 + i * 0.12)
            y = 218 + i * 44
            swap = b[0] in ("hp", "lenovo")
            hl = prog(t, 4.0, 4.8) if swap else 0
            rrect(d, (x - 10, y - 4, x + 400, y + 34), 8, blend(BG, blend(CARD, (253, 235, 227), hl), q))
            d.text((x, y), f"{i + 1}. {b[0]}", font=font("m", 22), fill=blend(BG, INK, q))
            d.text((x + 280, y), fmt.format(b[key]), font=font("r", 20), fill=blend(BG, INK2, q))
    q = prog(t, 4.6, 5.4)
    d.text((120, 590), "Kendall τ = 0.93: identical except one adjacent pair (hp, lenovo).",
           font=font("sb", 22), fill=blend(BG, INK, q))
    footer(d)
    return im


def s_result(t):
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
    header(d, "KEY RESULT", "Why learn from pairs?", "Ranking accuracy vs. DimABSA human ratings, restaurants, BERT-base, mean of 3 seeds")
    models = [("Classifier scores (BERT-CLS)", 83.4, 67.9), ("Classifier, aspect pooling", 83.6, 69.6),
              ("Pointwise regression, same data", 86.1, 75.5), ("Relative attributes (ours)", 87.2, 77.3)]
    for pi, (name, k, lo, hi) in enumerate([("Positivity", 1, 80, 90), ("Opinion strength", 2, 64, 80)]):
        x0 = 400 + pi * 430
        p = prog(t, 0.3, 1.0)
        d.text((x0, 178), name, font=font("b", 22), fill=blend(BG, INK, p))
        for i, m in enumerate(models):
            y = 230 + i * 70
            if pi == 0:
                d.text((60, y + 6), m[0], font=font("sb" if "ours" in m[0] else "r", 19), fill=blend(BG, INK, p))
            g = prog(t, 0.8 + i * 0.35, 1.8 + i * 0.35)
            v = lo + (m[k] - lo) * g
            wpx = int((v - lo) / (hi - lo) * 330)
            c = ORANGE if "ours" in m[0] else BLUE
            d.rounded_rectangle((x0, y + 4, x0 + max(6, wpx), y + 34), 6, fill=c)
            d.text((x0 + wpx + 10, y + 7), f"{v:.1f}%", font=font("sb", 19), fill=INK)
    d.text((400, 512), "axes start at 80% and 64%", font=font("r", 14), fill=MUTED)
    q = prog(t, 4.0, 5.0)
    d.text((60, 560), "Same data, same encoder: pairwise beats pointwise by +1.1 (positivity) and +1.8 (opinion strength),",
           font=font("m", 21), fill=blend(BG, INK, q))
    d.text((60, 592), "significant on 3/3 seeds. On close pairs (valence gap 0.5–1) the gain is +2.9.",
           font=font("m", 21), fill=blend(BG, INK, q))
    footer(d)
    return im


def s_outro(t):
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
    p = prog(t, 0.2, 1.0)
    d.text((80, 200), "Try it", font=font("b", 52), fill=blend(BG, INK, p))
    q = prog(t, 0.8, 1.6)
    rrect(d, (80, 290, W - 80, 420), 14, blend(BG, TERM_BG, q))
    d.text((110, 312), "# download ra_bert_seed42.zip from the v1.0 release, unzip into checkpoints/", font=MONO(17), fill=blend(TERM_BG, (150, 160, 170), q))
    d.text((110, 346), "python scripts/predict.py --model checkpoints/ra_bert_seed42 \\", font=MONO(17), fill=blend(TERM_BG, TERM_INK, q))
    d.text((110, 376), '    --sentence "..." --aspects aspect1 aspect2', font=MONO(17), fill=blend(TERM_BG, TERM_INK, q))
    r = prog(t, 1.6, 2.4)
    d.text((80, 460), "github.com/HarshitaShibe/", font=font("m", 24), fill=blend(BG, BLUE, r))
    d.text((80, 494), "Learning-Relative-Attribute-Representations-for-Aspect-Based-Sentiment-Analysis",
           font=font("m", 24), fill=blend(BG, BLUE, r))
    d.text((80, 580), "Harshita Shibe · Saurabh Sharma · Manav Malhotra · Thapar Institute of Engineering and Technology",
           font=font("r", 18), fill=blend(BG, INK2, r))
    return im


SCENES = [("01_title", 4.5, s_title), ("02_input", 9.0, s_input), ("03_run", 8.0, s_terminal),
          ("04_sentiment", 9.0, s_sentiment), ("05_attributes", 11.0, s_attributes), ("06_ranking", 7.5, s_ranking),
          ("07_human", 10.5, s_human), ("08_brands", 9.0, s_brands), ("09_result", 9.5, s_result), ("10_outro", 6.0, s_outro)]
FADE = 0.4


def render(name, dur, fn):
    tmp = f"{OUT}/{name}.tmp.mp4"
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                          "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "20", "-preset", "veryfast",
                          "-pix_fmt", "yuv420p", tmp], stdin=subprocess.PIPE)
    n = int(round(dur * FPS))
    bg = Image.new("RGB", (W, H), BG)
    for i in range(n):
        t = i / FPS
        im = fn(t)
        a = min(1.0, t / FADE, (dur - t) / FADE)
        if a < 1: im = Image.blend(bg, im, max(a, 0))
        p.stdin.write(im.tobytes())
    p.stdin.close()
    assert p.wait() == 0
    os.replace(tmp, f"{OUT}/{name}.mp4")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "stills":
        for name, dur, fn in SCENES:
            fn(dur - 0.6).save(f"{OUT}/still_{name}.png")
        print("stills written")
    else:
        for name, dur, fn in SCENES:
            render(name, dur, fn); print("rendered", name)
        with open(f"{OUT}/list.txt", "w") as f:
            for name, _, _ in SCENES: f.write(f"file '{OUT}/{name}.mp4'\n")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", f"{OUT}/list.txt",
                        "-c", "copy", os.path.join(HERE, "demo.mp4")], check=True)
        print("total", sum(s[1] for s in SCENES), "s")
