"""Detect handwritten label clusters on rotated atlas pages.

usage: python3 -I detect.py RAW_DIR OUT_DIR [page numbers...]
Writes OUT_DIR/pNN.jpg (rotated, full res), OUT_DIR/pNN.json (boxes) and
OUT_DIR/dbg_pNN.jpg (numbered boxes for transcription).
"""
import sys, json, os
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

raw, out = sys.argv[1], sys.argv[2]
pages = [int(x) for x in sys.argv[3:]] or list(range(1, 41))
os.makedirs(out, exist_ok=True)
try:
    FONT = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 26)
except Exception:
    FONT = ImageFont.load_default()


def detect(n):
    im = Image.open(f'{raw}/p-{n-1:03d}.jpg').convert('RGB').rotate(90, expand=True)
    a = np.asarray(im)
    H, W = a.shape[:2]
    hsv = cv2.cvtColor(a, cv2.COLOR_RGB2HSV)
    mn = a.min(axis=2)
    nonwhite = ((mn < 185) | ((hsv[..., 1] > 70) & (hsv[..., 2] < 235))).astype(np.uint8)
    # photo = thick regions
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    thick = cv2.morphologyEx(nonwhite, cv2.MORPH_OPEN, k)
    # also near-white photo parts: anything not pure white, closed
    soft = (mn < 238).astype(np.uint8)
    soft = cv2.morphologyEx(soft, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))
    photo = ((thick | soft) > 0).astype(np.uint8)
    num, lab, st, _ = cv2.connectedComponentsWithStats(photo, 8)
    keep = np.zeros_like(photo)
    for i in range(1, num):
        if st[i, cv2.CC_STAT_AREA] > 0.01 * H * W:
            keep[lab == i] = 1
    # fill holes
    cnts, _ = cv2.findContours(keep, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    photo = np.zeros_like(keep)
    cv2.drawContours(photo, cnts, -1, 1, -1)
    photo_d = cv2.dilate(photo, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    ink = ((mn < 170) | ((hsv[..., 1] > 80) & (hsv[..., 2] < 200))).astype(np.uint8)
    ink[photo_d > 0] = 0
    # remove specks
    num, lab, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    clean = np.zeros_like(ink)
    for i in range(1, num):
        if st[i, cv2.CC_STAT_AREA] >= 12:
            clean[lab == i] = 1
    ink = clean
    # remove long straight leader-line segments
    lines = cv2.HoughLinesP(ink * 255, 1, np.pi / 180, threshold=40, minLineLength=55, maxLineGap=3)
    txt = ink.copy()
    if lines is not None:
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            cv2.line(txt, (int(x1), int(y1)), (int(x2), int(y2)), 0, 7)
    # drop thin leftovers of lines (components that are long and very thin)
    num, lab, st, _ = cv2.connectedComponentsWithStats(txt, 8)
    for i in range(1, num):
        x, y, w, h, area = st[i]
        if area < 10 or (max(w, h) > 40 and area < 0.12 * max(w, h) * 6 and min(w, h) < 8):
            txt[lab == i] = 0
    # cluster letters into words / text lines
    grow = cv2.dilate(txt, cv2.getStructuringElement(cv2.MORPH_RECT, (45, 9)))
    num, lab, st, _ = cv2.connectedComponentsWithStats(grow, 8)
    boxes = []
    for i in range(1, num):
        x, y, w, h, area = st[i]
        sub = txt[y:y + h, x:x + w] * (lab[y:y + h, x:x + w] == i)
        if int(sub.sum()) < 60 or (w < 30 and h < 30):
            continue
        # split cluster into text rows using the horizontal projection
        prof = np.convolve(sub.sum(axis=1).astype(float), np.ones(3) / 3, mode='same')
        nz = prof[prof > 0]
        thr = max(3.0, 0.13 * np.percentile(nz, 90)) if len(nz) else 3.0
        rows = prof > thr
        segs, s = [], None
        for r, v in enumerate(rows):
            if v and s is None:
                s = r
            if not v and s is not None:
                segs.append([s, r]); s = None
        if s is not None:
            segs.append([s, len(rows)])
        merged = []
        for sg in segs:  # join segments separated by tiny gaps or very thin slices
            if merged and (sg[0] - merged[-1][1] < 4 or sg[1] - sg[0] < 8):
                merged[-1][1] = sg[1]
            else:
                merged.append(sg)
        if merged and len(merged) > 1 and merged[-1][1] - merged[-1][0] < 10:
            merged[-2][1] = merged[-1][1]; merged.pop()
        for a0, a1 in merged:
            part = sub[a0:a1]
            cols = np.where(part.sum(axis=0) > 0)[0]
            if len(cols) == 0 or part.sum() < 40:
                continue
            boxes.append([int(x + cols[0]), int(y + a0), int(cols[-1] - cols[0] + 1), int(a1 - a0)])
    # sort: left column top->bottom, then right
    boxes.sort(key=lambda b: (b[0] + b[2] / 2 > W / 2, b[1], b[0]))
    return im, photo, boxes


for n in pages:
    im, photo, boxes = detect(n)
    im.save(f'{out}/p{n:02d}.jpg', quality=92)
    json.dump({'w': im.width, 'h': im.height, 'boxes': boxes}, open(f'{out}/p{n:02d}.json', 'w'))
    dbg = im.copy()
    ov = Image.new('RGBA', im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    cnts, _ = cv2.findContours(photo, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts:
        d.line([tuple(p[0]) for p in c] + [tuple(c[0][0])], fill=(0, 120, 255, 160), width=3)
    for i, (x, y, w, h) in enumerate(boxes):
        d.rectangle([x, y, x + w, y + h], outline=(255, 0, 0, 255), width=2)
        tx = x - 34 if x > 40 else x + w + 2
        d.rectangle([tx, y, tx + 32, y + 28], fill=(255, 255, 0, 230))
        d.text((tx + 1, y), str(i), fill=(200, 0, 0, 255), font=FONT)
    dbg = Image.alpha_composite(dbg.convert('RGBA'), ov).convert('RGB')
    dbg.save(f'{out}/dbg_p{n:02d}.jpg', quality=85)
    print(n, im.size, len(boxes))
