"""Find handwritten labels in a PDF whose handwriting is vector strokes.

usage: python3 -I detect.py PDF WORK_DIR
Each blue stroke is classed as a leader line (long and nearly straight) or as
handwriting. Handwriting strokes are grouped into text rows. Writes
OUT_DIR/pNN.jpg (page render), OUT_DIR/pNN.json (boxes) and OUT_DIR/dbg_pNN.jpg.
"""
import sys, os, json, math
import numpy as np
import cv2
import pymupdf
from PIL import Image, ImageDraw, ImageFont

pdf, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
WIDTH = 2048
try:
    FONT = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 24)
except Exception:
    FONT = ImageFont.load_default()


def bez(p0, p1, p2, p3, n=12):
    pts = []
    for i in range(n + 1):
        t = i / n
        a, b, c, d = (1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t * t * (1 - t), t ** 3
        pts.append((a * p0.x + b * p1.x + c * p2.x + d * p3.x, a * p0.y + b * p1.y + c * p2.y + d * p3.y))
    return pts


def polylines(d):
    """Split a drawing into continuous polylines (list of point lists, in PDF points)."""
    lines, cur, last = [], [], None
    for it in d['items']:
        if it[0] == 'l':
            a, b = it[1], it[2]
            seg = [(a.x, a.y), (b.x, b.y)]
        elif it[0] == 'c':
            seg = bez(*it[1:5])
        elif it[0] == 're':
            r = it[1]
            seg = [(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1), (r.x0, r.y0)]
        else:
            continue
        if last is None or math.dist(last, seg[0]) > 0.3:
            if cur:
                lines.append(cur)
            cur = list(seg)
        else:
            cur.extend(seg[1:])
        last = seg[-1]
    if cur:
        lines.append(cur)
    return lines


doc = pymupdf.open(pdf)
for pno in range(len(doc)):
    n = pno + 1
    pg = doc[pno]
    S = WIDTH / pg.rect.width
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(S, S), alpha=False)
    im = Image.frombytes('RGB', (pix.width, pix.height), pix.samples)
    W, H = im.size
    textm = np.zeros((H, W), np.uint8)
    leaders = []
    for d in pg.get_drawings():
        if d['type'] != 's' or not d.get('color'):
            continue
        for pl in polylines(d):
            if len(pl) < 2:
                continue
            length = sum(math.dist(pl[i], pl[i + 1]) for i in range(len(pl) - 1))
            xs, ys = [p[0] for p in pl], [p[1] for p in pl]
            diag = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
            # end-to-end distance vs length: leader lines are long and barely bend
            chord = math.dist(pl[0], pl[-1])
            pts = np.array([[x * S, y * S] for x, y in pl], np.int32)
            turn = 0.0
            for k in range(1, len(pl) - 1):
                a1 = math.atan2(pl[k][1] - pl[k - 1][1], pl[k][0] - pl[k - 1][0])
                a2 = math.atan2(pl[k + 1][1] - pl[k][1], pl[k + 1][0] - pl[k][0])
                da = abs((a2 - a1 + math.pi) % (2 * math.pi) - math.pi)
                if math.dist(pl[k], pl[k - 1]) > 0.05 and math.dist(pl[k + 1], pl[k]) > 0.05:
                    turn += da
            if length > 22 and (chord > 0.8 * length or turn < 2.2):
                leaders.append(pts)
            else:
                cv2.polylines(textm, [pts], False, 1, 3)
    # group handwriting into words / rows
    grow = cv2.dilate(textm, cv2.getStructuringElement(cv2.MORPH_RECT, (41, 9)))
    num, lab, st, _ = cv2.connectedComponentsWithStats(grow, 8)
    boxes = []
    for i in range(1, num):
        x, y, w, h, area = st[i]
        sub = textm[y:y + h, x:x + w] * (lab[y:y + h, x:x + w] == i)
        if int(sub.sum()) < 40:
            continue
        prof = np.convolve(sub.sum(axis=1).astype(float), np.ones(3) / 3, mode='same')
        nz = prof[prof > 0]
        thr = max(2.0, 0.12 * np.percentile(nz, 90)) if len(nz) else 2.0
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
        for sg in segs:
            if merged and (sg[0] - merged[-1][1] < 4 or sg[1] - sg[0] < 8):
                merged[-1][1] = sg[1]
            else:
                merged.append(sg)
        if len(merged) > 1 and merged[-1][1] - merged[-1][0] < 10:
            merged[-2][1] = merged[-1][1]; merged.pop()
        for a0, a1 in merged:
            part = sub[a0:a1]
            cols = np.where(part.sum(axis=0) > 0)[0]
            if len(cols) == 0 or part.sum() < 30:
                continue
            boxes.append([int(x + cols[0]), int(y + a0), int(cols[-1] - cols[0] + 1), int(a1 - a0)])
    boxes.sort(key=lambda b: (b[0] + b[2] / 2 > W / 2, b[1], b[0]))
    im.save(f'{out}/p{n:02d}.jpg', quality=92)
    np.save(f'{out}/text_p{n:02d}.npy', textm)
    json.dump({'w': W, 'h': H, 'boxes': boxes}, open(f'{out}/p{n:02d}.json', 'w'))
    ov = Image.new('RGBA', im.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    for pts in leaders:
        dr.line([tuple(p) for p in pts.tolist()], fill=(0, 200, 0, 255), width=4)
    for i, (x, y, w, h) in enumerate(boxes):
        dr.rectangle([x, y, x + w, y + h], outline=(255, 0, 0, 255), width=2)
        tx = x - 32 if x > 40 else x + w + 2
        dr.rectangle([tx, y, tx + 30, y + 26], fill=(255, 255, 0, 230))
        dr.text((tx + 1, y), str(i), fill=(200, 0, 0, 255), font=FONT)
    Image.alpha_composite(im.convert('RGBA'), ov).convert('RGB').save(f'{out}/dbg_p{n:02d}.jpg', quality=85)
    print(n, im.size, len(boxes), 'leaders', len(leaders))
