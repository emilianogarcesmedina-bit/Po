"""Build game data from detector output + label transcriptions.

usage: python3 -I build.py WORK_DIR LABELS_DIR OUT_DIR [CHECK_DIR]
Writes OUT_DIR/img/pNN.jpg and OUT_DIR/data.js; optional CHECK_DIR gets
overlay images (covered labels) for visual verification.
"""
import sys, os, re, json
import numpy as np
from PIL import Image, ImageDraw

work, labdir, out = sys.argv[1:4]
check = sys.argv[4] if len(sys.argv) > 4 else None
os.makedirs(f'{out}/img', exist_ok=True)
if check:
    os.makedirs(check, exist_ok=True)

SECTIONS = [
    ('Espalda', [1, 2, 3]),
    ('Pared toracoabdominal e ingle', [4, 5, 6, 7, 8, 21]),
    ('Tórax', [9, 10, 11, 12, 13, 14, 15, 16, 18, 19, 20]),
    ('Abdomen', [22, 23, 24, 25, 26, 27, 28, 31, 32]),
    ('Pelvis y retroperitoneo', [29, 30, 33, 34, 35, 36, 37, 38, 39, 40]),
]
PAD = 7
PADT = 13
PADB = 8
MAXW = 1700


def ink_mask(a):
    mn = a.min(axis=2).astype(int)
    r, g, b = a[..., 0].astype(int), a[..., 1].astype(int), a[..., 2].astype(int)
    blue = (b - r > 40) & (b < 200)
    return (mn < 170) | blue


def split_box(ink, box, k):
    """Split box into k horizontal bands at the emptiest rows."""
    x, y, w, h = box
    prof = ink[y:y + h, x:x + w].sum(axis=1).astype(float)
    prof = np.convolve(prof, np.ones(3) / 3, mode='same')
    cuts = [0]
    for i in range(1, k):
        c = h * i / k
        lo, hi = int(c - 0.3 * h / k), int(c + 0.3 * h / k)
        lo, hi = max(lo, cuts[-1] + 4), min(hi, h - 4)
        cut = lo + int(np.argmin(prof[lo:hi + 1])) if hi > lo else int(c)
        cuts.append(cut)
    cuts.append(h)
    parts = []
    for i in range(k):
        a0, a1 = cuts[i], cuts[i + 1]
        sub = ink[y + a0:y + a1, x:x + w]
        cols = np.where(sub.sum(axis=0) > 0)[0]
        rows = np.where(sub.sum(axis=1) > 0)[0]
        if len(cols) == 0:
            parts.append([x, y + a0, w, a1 - a0])
        else:
            parts.append([x + int(cols[0]), y + a0 + int(rows[0]),
                          int(cols[-1] - cols[0] + 1), int(rows[-1] - rows[0] + 1)])
    return parts


def parse(n):
    path = f'{labdir}/p{n:02d}.txt'
    title, items = None, []
    for line in open(path, encoding='utf-8'):
        line = line.rstrip('\n')
        if not line.strip():
            continue
        if line.startswith('#'):
            title = line.lstrip('#').strip()
            continue
        m = re.match(r'^(.*?):\s*(.+)$', line)
        if not m or not re.match(r'^[\d\.\+\[\], ]+$', m.group(1)):
            raise ValueError(f'p{n}: bad line {line!r}')
        items.append((m.group(1).strip(), m.group(2).strip()))
    return title, items


pages = []
for sec, nums in SECTIONS:
    for n in nums:
        meta = json.load(open(f'{work}/p{n:02d}.json'))
        im = Image.open(f'{work}/p{n:02d}.jpg').convert('RGB')
        a = np.asarray(im)
        H, W = a.shape[:2]
        ink = ink_mask(a)
        boxes = meta['boxes']
        title, items = parse(n)
        # how many parts each split box needs
        kmax = {}
        for ref, _ in items:
            for tok in re.findall(r'(?<![\[\d,])(\d+)\.(\d+)', ref):
                kmax[int(tok[0])] = max(kmax.get(int(tok[0]), 0), int(tok[1]))
        splits = {b: split_box(ink, boxes[b], k) for b, k in kmax.items()}
        labels = []
        for ref, name in items:
            rects = []
            for tok in re.findall(r'\[[^\]]+\]|[\d\.]+', ref):
                if tok.startswith('['):
                    rects.append([int(v) for v in tok[1:-1].split(',')])
                elif '.' in tok:
                    b, p = tok.split('.')
                    rects.append(splits[int(b)][int(p) - 1])
                else:
                    rects.append(list(boxes[int(tok)]))
            labels.append({'name': name, 'rects': rects})
        # pad every rect, but never let the padding of one label run into another label
        allr = [(li, r) for li, L in enumerate(labels) for r in L['rects']]
        for L_i, L in enumerate(labels):
            padded = []
            for x, y, w, h in L['rects']:
                x0, y0 = max(0, x - PAD), max(0, y - PADT)
                x1, y1 = min(W, x + w + PAD), min(H, y + h + PADB)
                for oi, (ox, oy, ow, oh) in allr:
                    if oi == L_i or ox >= x1 or ox + ow <= x0 or oy >= y1 or oy + oh <= y0:
                        continue
                    if oy >= y + h:            # other label lies below
                        y1 = min(y1, (y + h + oy) // 2 + 1)
                    elif oy + oh <= y:         # other label lies above
                        y0 = max(y0, (oy + oh + y) // 2)
                    elif ox >= x + w:          # to the right
                        x1 = min(x1, (x + w + ox) // 2 + 1)
                    elif ox + ow <= x:         # to the left
                        x0 = max(x0, (ox + ow + x) // 2)
                padded.append([x0, y0, x1 - x0, y1 - y0])
            L['rects'] = padded
        # content bounding box: dark-ish pixels, ignoring sparse specks
        nonwhite = a.min(axis=2) < 215
        rowc = nonwhite.sum(axis=1)
        colc = nonwhite.sum(axis=0)
        rows = np.where(rowc > 6)[0]
        cols = np.where(colc > 6)[0]
        cx0, cy0, cx1, cy1 = int(cols[0]), int(rows[0]), int(cols[-1]), int(rows[-1])
        for L in labels:
            for x, y, w, h in L['rects']:
                cx0, cy0 = min(cx0, x), min(cy0, y)
                cx1, cy1 = max(cx1, x + w), max(cy1, y + h)
        M = 16
        cx0, cy0 = max(0, cx0 - M), max(0, cy0 - M)
        cx1, cy1 = min(W, cx1 + M), min(H, cy1 + M)
        crop = im.crop((cx0, cy0, cx1, cy1))
        cw, ch = crop.size
        scale = min(1.0, MAXW / cw)
        if scale < 1:
            crop = crop.resize((round(cw * scale), round(ch * scale)), Image.LANCZOS)
        crop.save(f'{out}/img/p{n:02d}.jpg', quality=74, optimize=True, progressive=True)
        for L in labels:
            L['rects'] = [[round((x - cx0) / cw * 100, 2), round((y - cy0) / ch * 100, 2),
                           round(w / cw * 100, 2), round(h / ch * 100, 2)] for x, y, w, h in L['rects']]
        pages.append({'n': n, 'title': title, 'section': sec, 'img': f'img/p{n:02d}.jpg',
                      'w': crop.width, 'h': crop.height, 'labels': labels})
        if check:
            ov = crop.copy()
            d = ImageDraw.Draw(ov)
            for L in labels:
                for x, y, w, h in L['rects']:
                    X, Y = x / 100 * crop.width, y / 100 * crop.height
                    d.rectangle([X, Y, X + w / 100 * crop.width, Y + h / 100 * crop.height],
                                fill=(255, 200, 0), outline=(200, 0, 0))
            ov.save(f'{check}/c{n:02d}.jpg', quality=70)
        print(n, crop.size, len(labels), title)

with open(f'{out}/data.js', 'w', encoding='utf-8') as f:
    f.write('window.ATLAS = ')
    json.dump({'sections': [s for s, _ in SECTIONS], 'pages': pages}, f, ensure_ascii=False, separators=(',', ':'))
    f.write(';\n')
print('labels total', sum(len(p['labels']) for p in pages))
