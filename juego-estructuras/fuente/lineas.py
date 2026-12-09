"""Group handwriting strokes (text_pNN.npy from detect.py) into tilted text lines.

usage: python3 -I lineas.py WORK_DIR [pages...]
Writes WORK_DIR/pNN.json with 'polys': one rotated rectangle per text line,
[cx, cy, w, h, angle_deg] in render pixels, and dbg2_pNN.jpg for transcription.
"""
import sys, json, math
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

work = sys.argv[1]
pages = [int(x) for x in sys.argv[2:]] or list(range(1, 18))
FONT = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 22)


def rect_of(pts):
    (cx, cy), (w, h), a = cv2.minAreaRect(pts.astype(np.float32))
    if w < h:
        w, h, a = h, w, a + 90
    a = ((a + 90) % 180) - 90
    return [cx, cy, w, h, a]


for n in pages:
    textm = np.load(f'{work}/text_p{n:02d}.npy')
    H, W = textm.shape
    grow = cv2.dilate(textm, cv2.getStructuringElement(cv2.MORPH_RECT, (13, 3)))
    num, lab, st, _ = cv2.connectedComponentsWithStats(grow, 8)
    comps = {}
    for i in range(1, num):
        x, y, w, h, _ = st[i]
        m = (lab[y:y + h, x:x + w] == i) & (textm[y:y + h, x:x + w] > 0)
        ys, xs = np.nonzero(m)
        if len(xs) == 0:
            continue
        comps[i] = np.stack([xs + x, ys + y], 1)
    # attach dots / accents to the word underneath
    def bb(p):
        return p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()
    small = [k for k, p in comps.items() if (bb(p)[2] - bb(p)[0]) < 14 and (bb(p)[3] - bb(p)[1]) < 14]
    for k in small:
        x0, y0, x1, y1 = bb(comps[k])
        cx = (x0 + x1) / 2
        best, bd = None, 1e9
        for j, p in comps.items():
            if j == k or j in small:
                continue
            a0, b0, a1, b1 = bb(p)
            if a0 - 6 <= cx <= a1 + 6 and b0 - 30 <= y1 <= b1:
                d = abs(b0 - y1)
                if d < bd:
                    best, bd = j, d
        if best is not None:
            comps[best] = np.concatenate([comps[best], comps.pop(k)])
    keys = list(comps)
    info = {k: rect_of(comps[k]) for k in keys}
    parent = {k: k for k in keys}

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    def proj(k, u):
        v = comps[k] @ u
        return np.percentile(v, 6), np.percentile(v, 94), v.min(), v.max()

    def same_line(i, j):
        ri, rj = info[i], info[j]
        lead = ri if ri[2] >= rj[2] else rj
        ang = math.radians(lead[4]) if lead[2] > 2.5 * lead[3] else 0.0
        u = np.array([math.cos(ang), math.sin(ang)])
        nv = np.array([-math.sin(ang), math.cos(ang)])
        ui, uj = proj(i, u), proj(j, u)
        if max(ui[2], uj[2]) - min(ui[3], uj[3]) > 46:
            return False
        ni, nj = proj(i, nv), proj(j, nv)
        ov = min(ni[1], nj[1]) - max(ni[0], nj[0])
        return ov > 0.45 * max(4.0, min(ni[1] - ni[0], nj[1] - nj[0]))

    pairs = []
    for a in range(len(keys)):
        for b in range(a + 1, len(keys)):
            i, j = keys[a], keys[b]
            ai, aj = bb(comps[i]), bb(comps[j])
            if max(ai[0], aj[0]) - min(ai[2], aj[2]) > 46 or max(ai[1], aj[1]) - min(ai[3], aj[3]) > 40:
                continue
            pairs.append((math.dist(info[i][:2], info[j][:2]), i, j))
    for _, i, j in sorted(pairs):
        if find(i) != find(j) and same_line(i, j):
            parent[find(i)] = find(j)
    groups = {}
    for k in keys:
        groups.setdefault(find(k), []).append(k)
    polys = []
    for g in groups.values():
        pts = np.concatenate([comps[k] for k in g])
        if len(pts) < 25:
            continue
        polys.append([round(v, 1) for v in rect_of(pts)])
    polys.sort(key=lambda r: (r[0] > W / 2, r[1], r[0]))
    meta = json.load(open(f'{work}/p{n:02d}.json'))
    meta['polys'] = polys
    json.dump(meta, open(f'{work}/p{n:02d}.json', 'w'))
    im = Image.open(f'{work}/p{n:02d}.jpg').convert('RGBA')
    ov = Image.new('RGBA', im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    for i, (cx, cy, w, h, a) in enumerate(polys):
        box = cv2.boxPoints(((cx, cy), (w, h), a))
        d.polygon([tuple(p) for p in box.tolist()], outline=(255, 0, 0, 255), width=2)
        x0 = box[:, 0].min()
        tx = x0 - 30 if x0 > 40 else box[:, 0].max() + 2
        ty = cy - 13
        d.rectangle([tx, ty, tx + 28, ty + 24], fill=(255, 255, 0, 235))
        d.text((tx + 1, ty), str(i), fill=(200, 0, 0, 255), font=FONT)
    Image.alpha_composite(im, ov).convert('RGB').save(f'{work}/dbg2_p{n:02d}.jpg', quality=85)
    print(n, len(polys))
