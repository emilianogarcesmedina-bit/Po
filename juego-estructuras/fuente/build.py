"""Build game data for the 3er parcial PDF (vector handwriting).

usage: python3 -I build.py PDF WORK_DIR rotulos OUT_DIR [CHECK_DIR]
Label files: 'ids: Name' where ids are polygon numbers from lineas.py joined
with '+', or explicit [x,y,w,h] rectangles in render pixels.
Writes OUT_DIR/img/pNN.jpg and OUT_DIR/data.js. Each cover is
[cx, cy, w, h, angle] with cx, cy, w, h in percent of the image.
"""
import sys, os, re, json
import numpy as np
import cv2
import pymupdf
from PIL import Image, ImageDraw

pdf, work, labdir, out = sys.argv[1:5]
check = sys.argv[5] if len(sys.argv) > 5 else None
os.makedirs(f'{out}/img', exist_ok=True)
if check:
    os.makedirs(check, exist_ok=True)

SECTIONS = [
    ('Espalda', [1, 2, 3]),
    ('Tórax', [4, 5, 8, 9, 10]),
    ('Abdomen e ingle', [11, 12]),
    ('Pelvis', [14, 16, 17]),
]
PAD = 7
MAXW = 1700
doc = pymupdf.open(pdf)


def parse(n):
    title, items, keep = None, [], set()
    for line in open(f'{labdir}/p{n:02d}.txt', encoding='utf-8'):
        line = line.rstrip('\n')
        if not line.strip():
            continue
        if line.startswith('#'):
            title = line.lstrip('#').strip()
            continue
        if line.startswith('incluir:'):
            keep |= {int(v) for v in re.findall(r'\d+', line)}
            continue
        m = re.match(r'^([\d\+\[\], ]+):\s*(.+)$', line)
        if not m:
            raise ValueError(f'p{n}: bad line {line!r}')
        items.append((m.group(1).strip(), m.group(2).strip()))
    return title, items, keep


pages = []
for sec, nums in SECTIONS:
    for n in nums:
        meta = json.load(open(f'{work}/p{n:02d}.json'))
        polys = meta['polys']
        im = Image.open(f'{work}/p{n:02d}.jpg').convert('RGB')
        W, H = im.size
        title, items, keep = parse(n)
        used = {int(t) for ref, _ in items for t in re.findall(r'(?<![\[\d,])\d+(?![\d,\]])', ref)}
        labels = []
        for ref, name in items:
            rects = []
            for tok in re.findall(r'\[[^\]]+\]|\d+', ref):
                if tok.startswith('['):
                    x, y, w, h = [int(v) for v in tok[1:-1].split(',')]
                    rects.append([x + w / 2, y + h / 2, w, h, 0.0])
                else:
                    rects.append(list(polys[int(tok)]))
            rects = [[cx, cy, w + 2 * PAD, h + 2 * PAD, a] for cx, cy, w, h, a in rects]
            labels.append({'name': name, 'rects': rects})
        # crop to the photo plus every label
        pg = doc[n - 1]
        S = W / pg.rect.width
        xs, ys, photos = [], [], []
        for info in pg.get_image_info():
            x0, y0, x1, y1 = info['bbox']
            xs += [x0 * S, x1 * S]; ys += [y0 * S, y1 * S]
            photos.append((x0 * S - 4, y0 * S - 4, x1 * S + 4, y1 * S + 4))
        # erase handwriting that is not a label (signature, notes) when it lies off the photo
        dr = ImageDraw.Draw(im); erased = []
        for k, (cx, cy, w, h, a) in enumerate(polys):
            if k in used:
                continue
            box = cv2.boxPoints(((cx, cy), (w + 8, h + 8), a))
            bx0, by0, bx1, by1 = box[:, 0].min(), box[:, 1].min(), box[:, 0].max(), box[:, 1].max()
            if k in keep:
                xs += [bx0, bx1]; ys += [by0, by1]
                continue
            # paint white only the part that lies off every photo, and only when most of it does
            m = np.zeros((H, W), np.uint8)
            cv2.fillPoly(m, [box.astype(np.int32)], 1)
            tot = int(m.sum())
            for px0, py0, px1, py1 in photos:
                m[max(0, int(py0)):int(py1) + 1, max(0, int(px0)):int(px1) + 1] = 0
            if tot == 0 or m.sum() < 0.6 * tot:
                continue
            # never touch a label: its text must be there when the cover is lifted
            for L in labels:
                for r in L['rects']:
                    cv2.fillPoly(m, [cv2.boxPoints(((r[0], r[1]), (r[2], r[3]), r[4])).astype(np.int32)], 0)
            arr = np.array(im)
            arr[m.astype(bool)] = 255
            im = Image.fromarray(arr)
            dr = ImageDraw.Draw(im)
            erased.append(k)
        for L in labels:
            for cx, cy, w, h, a in L['rects']:
                box = cv2.boxPoints(((cx, cy), (w, h), a))
                xs += list(box[:, 0]); ys += list(box[:, 1])
        M = 14
        cx0, cy0 = max(0, int(min(xs)) - M), max(0, int(min(ys)) - M)
        cx1, cy1 = min(W, int(max(xs)) + M), min(H, int(max(ys)) + M)
        crop = im.crop((cx0, cy0, cx1, cy1))
        cw, ch = crop.size
        if cw > MAXW:
            crop = crop.resize((MAXW, round(ch * MAXW / cw)), Image.LANCZOS)
        crop.save(f'{out}/img/p{n:02d}.jpg', quality=78, optimize=True, progressive=True)
        for L in labels:
            L['rects'] = [[round((cx - cx0) / cw * 100, 2), round((cy - cy0) / ch * 100, 2),
                           round(w / cw * 100, 2), round(h / ch * 100, 2), round(a, 1)]
                          for cx, cy, w, h, a in L['rects']]
        pages.append({'n': n, 'title': title, 'section': sec, 'img': f'img/p{n:02d}.jpg',
                      'w': crop.width, 'h': crop.height, 'labels': labels})
        if check:
            ov = crop.copy()
            d = ImageDraw.Draw(ov)
            for L in labels:
                for cx, cy, w, h, a in L['rects']:
                    box = cv2.boxPoints(((cx / 100 * crop.width, cy / 100 * crop.height),
                                         (w / 100 * crop.width, h / 100 * crop.height), a))
                    d.polygon([tuple(p) for p in box.tolist()], fill=(255, 200, 0), outline=(200, 0, 0))
            ov.save(f'{check}/c{n:02d}.jpg', quality=70)
        print(n, crop.size, len(labels), "borrados:", erased, title)

with open(f'{out}/data.js', 'w', encoding='utf-8') as f:
    f.write('window.ATLAS = ')
    json.dump({'sections': [s for s, _ in SECTIONS], 'pages': pages}, f, ensure_ascii=False, separators=(',', ':'))
    f.write(';\n')
print('labels total', sum(len(p['labels']) for p in pages))
