"""Orthojets EP48 - CLASSIFIED #13 - Radial head fracture: sling or fix? Mason types I-III
Sources (verified on PubMed abstracts / metadata, 2026-12-22; PubMed is the only verification source):
  Mason ML. Some observations on fractures of the head of the radius with a review of one hundred cases. Br J Surg
    1954;42(172):123-32. PMID 13209035, doi 10.1002/bjs.18004217203 (the classification; no abstract on PubMed).
  Jordan RW, Jones AD. Radial head fractures. Open Orthop J 2017;11:1405-16. PMID 29290880, PMC5721345,
    doi 10.2174/1874325001711011405 (review). Mason type I: non-operative, splinting + early mobilisation. Type II: less
    clear, evidence for both non-operative and internal fixation; acceptable displacement not conclusively defined.
    Radial head excision: valgus instability, only for low functional demands. Fixation poorer, more complications if more
    than three fragments. Arthroplasty when fixation not feasible / complex injuries. Overstuffing the radiocapitellar
    joint is a frequent technical fault. Frequently associated soft tissue and bone injuries.
  Akesson T, Herbertsson P, Josefsson PO, et al. Primary nonoperative treatment of moderately displaced two-part fractures
    of the radial head. J Bone Joint Surg Am 2006;88(9):1909-14. PMID 16951104, doi 10.2106/JBJS.E.01052.
    49 patients, mean age 49, Mason IIa: two fragments, displaced 2-5 mm, at least 30% of the joint surface, non-operative.
    Mean 19 years: 40 of 49 no complaints, 8 occasional pain, 1 daily pain. 6 delayed radial head excision.
    Flexion 137 vs 139 deg (slightly impaired). Degenerative changes 82% vs 21% uninjured side. Level IV.
  Goy C, van de Wall BJM, Beeres FJP, et al. Operative vs. nonoperative treatment in Mason type II fractures: a
    meta-analysis. JSES Rev Rep Tech 2026;6(3):100773. PMID 42292030, doi 10.1016/j.xrrt.2026.100773.
    4 studies (1 RCT), 181 patients. No significant difference in MEPS (MD 2.67, 95% CI -4.48 to 9.83). Complications
    non-operative 9.2% vs operative 23.4% (OR 2.66, CI 0.83-8.49, not significant). Long-term OA effect uncertain.
  Kaas L, Struijs PAA, Ring D, et al. J Hand Surg Am 2012;37(7):1416-21. PMID 22622090, doi 10.1016/j.jhsa.2012.03.042.
    Systematic review, isolated Mason II, 9 level IV series, 224 patients: non-op success 80% (114/142), ORIF 93% (76/82).
  Li N, Chen S. Eur J Orthop Surg Traumatol 2014;24(6):851-5. PMID 24253960, doi 10.1007/s00590-013-1367-y.
    Mason III, 1 RCT + 1 comparative study, 67 patients: complications 13.9% replacement vs 58.1% ORIF; satisfactory
    91.7% vs 51.6% (follow-up 5 years or less).
  Meacher H, et al. Cureus 2020;12(4):e7501. PMID 32373405, doi 10.7759/cureus.7501: radial head fractures account for
    one-third of elbow fractures.
  Diagram: right elbow, AP view (lateral = viewer's left: capitellum + radial head on the left, trochlea + ulna on the
  right; olecranon superimposed in the fossa). Radial head ~ 144 px wide (~22 mm, ~6.5 px per mm). Schematic, labelled.
"""
import os, sys, math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageChops
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'kit'))
from ep_common import *

TL = Timeline(50.0, [(9.8, 1.6), (13.7, 0.8), (15.9, 0.8), (18.6, 1.2), (27.6, 1.6), (35.8, 1.5), (42.2, 1.4),
                     (48.8, 0.8)])
XC = 510
XRAY = (170, 210, 242)
METAL = (214, 224, 236)

def catmull(pts, n=10, closed=True):
    P = pts + pts[:3] if closed else [pts[0]] + pts + [pts[-1], pts[-1]]
    out = []
    for i in (range(len(pts)) if closed else range(len(pts) - 1)):
        if closed: p0, p1, p2, p3 = pts[i - 1], P[i], P[i + 1], P[i + 2]
        else: p0, p1, p2, p3 = P[i], P[i + 1], P[i + 2], P[i + 3]
        for k in range(n):
            t = k / n; t2, t3 = t * t, t ** 3
            out.append(tuple(0.5 * (2 * p1[j] + (-p0[j] + p2[j]) * t + (2 * p0[j] - 5 * p1[j] + 4 * p2[j] - p3[j]) * t2 +
                                    (-p0[j] + 3 * p1[j] - 3 * p2[j] + p3[j]) * t3) for j in range(2)))
    if not closed: out.append(pts[-1])
    return out

# ------------------------------------------------------------------ right elbow, AP (canvas DW x DH)
DW, DH = 1000, 900
HUM = [(424, -30), (580, -30), (586, 140), (606, 240), (650, 310), (716, 362), (742, 392), (728, 418), (684, 430), (660, 462),
       (652, 506), (636, 530), (606, 534), (574, 516), (552, 506), (528, 512), (500, 524), (478, 520), (462, 508), (430, 502),
       (396, 500), (362, 496), (336, 482), (318, 456), (300, 424), (288, 396), (314, 344), (366, 262), (404, 150)]
FOSSA = [(488, 330), (540, 314), (590, 330), (604, 380), (586, 430), (540, 446), (494, 430), (476, 380)]
RAD = [(326, 512), (360, 518), (396, 522), (430, 518), (460, 510), (466, 540), (462, 574), (446, 590), (432, 608), (430, 640),
       (446, 670), (452, 700), (444, 730), (438, 800), (436, 940), (368, 940), (366, 800), (364, 700), (366, 640), (364, 608),
       (346, 590), (326, 574), (320, 540)]
ULNA = [(482, 534), (514, 530), (550, 520), (598, 540), (636, 548), (654, 572), (646, 606), (618, 646), (594, 700), (580, 800),
        (576, 940), (502, 940), (498, 800), (488, 700), (480, 646), (478, 604), (484, 570)]
OLEC = [(500, 360), (546, 340), (590, 362), (604, 420), (590, 500), (546, 520), (502, 500), (488, 430)]
HEAD_Y = 592                                                           # head + neck junction (head = above this line)

def poly_mask(pts, smooth=True, w=DW, h=DH, SS=2):
    big = Image.new('L', (w * SS, h * SS)); d = ImageDraw.Draw(big)
    d.polygon([(x * SS, y * SS) for x, y in (catmull(pts, 8) if smooth else pts)], fill=255)
    return big.resize((w, h), Image.LANCZOS)

def edge_fade(im, left=50, right=50, top=60, bottom=170):
    yy, xx = np.mgrid[0:im.height, 0:im.width].astype(np.float32); w, h = im.width, im.height
    f = np.clip(xx / left, 0, 1) * np.clip((w - xx) / right, 0, 1) * np.clip(yy / top, 0, 1) * np.clip((h - yy) / bottom, 0, 1)
    im = im.copy(); im.putalpha(Image.fromarray((np.asarray(im.getchannel('A'), np.float32) * f).astype(np.uint8))); return im

def build():
    hm = np.asarray(poly_mask(HUM), np.float32)
    fo = np.asarray(poly_mask(FOSSA).filter(ImageFilter.GaussianBlur(14)), np.float32)
    hum = Image.fromarray(np.clip(hm - 0.5 * fo, 0, 255).astype(np.uint8))
    stat = Image.new('RGBA', (DW, DH))
    stat.alpha_composite(bone_xray(hum, XRAY, alpha=0.95, seed=11))
    stat.alpha_composite(bone_xray(poly_mask(ULNA), XRAY, alpha=0.92, seed=12))
    stat.alpha_composite(bone_xray(poly_mask(OLEC), XRAY, alpha=0.30, seed=13))
    rad = poly_mask(RAD)
    cut = Image.new('L', (DW, DH)); ImageDraw.Draw(cut).rectangle((0, 0, DW, HEAD_Y), fill=255)
    head = ImageChops.multiply(rad, cut)                               # hard cut: head + shaft alphas add up exactly
    radx = bone_xray(rad, XRAY, alpha=1.0, seed=14)                    # one render: no seam at the head-neck cut
    shaft = radx.copy(); shaft.putalpha(ImageChops.multiply(radx.getchannel('A'), ImageChops.invert(cut)))
    stat.alpha_composite(shaft)
    return stat, head, radx

STAT, HEADM, RADX = build()

# fracture patterns: list of (region polygon, dx, dy, rot deg) cut out of the head; the rest of the head stays put
def region(poly):
    return ImageChops.multiply(HEADM, poly_mask(poly, smooth=False))
TYPES = {
    1: [([(0, 0), (378, 0), (384, 700), (0, 700)], 0, 0, 0), ([(378, 0), (1000, 0), (1000, 700), (384, 700)], 0, 0, 0)],
    2: [([(0, 0), (376, 0), (384, 700), (0, 700)], -8, 22, -4), ([(376, 0), (1000, 0), (1000, 700), (384, 700)], 0, 0, 0)],
    3: [([(0, 0), (372, 0), (366, 700), (0, 700)], -14, 20, -7), ([(372, 0), (420, 0), (424, 552), (370, 556)], -2, -6, 3),
        ([(370, 556), (424, 552), (418, 700), (366, 700)], 0, 7, 0), ([(420, 0), (1000, 0), (1000, 700), (418, 700)], 10, 12, 6)],
}
LINE_W = 9
_pieces = {}
def pieces(k):
    if k in _pieces: return _pieces[k]
    out = []
    for poly, dx, dy, rot in TYPES[k]:
        m = region(poly)
        # carve a dark crack along every internal cut so the line shows even before displacement
        crack = Image.new('L', (DW * 2, DH * 2)); dc = ImageDraw.Draw(crack)
        dc.polygon([(x * 2, y * 2) for x, y in poly], outline=255, width=LINE_W)
        crack = crack.resize((DW, DH), Image.LANCZOS)
        m = ImageChops.subtract(m, crack)
        bb = m.getbbox() or (0, 0, 1, 1); c = ((bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2)
        pc = RADX.copy(); pc.putalpha(ImageChops.multiply(RADX.getchannel('A'), m))
        out.append((pc, dx, dy, rot, c))
    _pieces[k] = out; return out
WHOLE_HEAD = RADX.copy(); WHOLE_HEAD.putalpha(ImageChops.multiply(RADX.getchannel('A'), HEADM))

def build_implant():
    out = Image.new('RGBA', (DW, DH))
    stem = Image.new('L', (DW * 2, DH * 2)); ImageDraw.Draw(stem).polygon([(388 * 2, 560 * 2), (432 * 2, 560 * 2), (424 * 2, 780 * 2), (396 * 2, 780 * 2)], fill=255)
    out.alpha_composite(volume(stem.resize((DW, DH), Image.LANCZOS), (176, 190, 210), 1.0, r=5, relief=0.9))
    hd = poly_mask([(328, 514), (396, 524), (458, 512), (464, 546), (458, 578), (330, 578), (324, 546)], smooth=False)
    out.alpha_composite(volume(hd, METAL, 1.0, r=8, relief=0.9))
    return out
IMPLANT = build_implant()

def build_screws():
    out = Image.new('RGBA', (DW, DH)); m = Image.new('L', (DW * 2, DH * 2)); d = ImageDraw.Draw(m)
    for y in (536, 562):
        d.line([(334 * 2, y * 2), (452 * 2, (y + 2) * 2)], fill=255, width=12)
        for x in range(344, 452, 8): d.line([(x * 2, (y - 8) * 2), (x * 2, (y + 8) * 2)], fill=255, width=4)
    out.alpha_composite(volume(m.resize((DW, DH), Image.LANCZOS), METAL, 1.0, r=3, relief=0.9))
    return out
SCREWS = build_screws()

TFADE = np.clip((HEAD_Y + 4 - np.mgrid[0:DH, 0:DW][0].astype(np.float32)) / 40, 0, 1)   # tint fades into the neck
_gc = {}
def elbow_img(kind, d, hl, extra, box, s):
    key = (kind, round(d, 2), round(hl, 1), extra, box, round(s, 3))
    if key in _gc: return _gc[key]
    if len(_gc) > 40: _gc.clear()
    out = STAT.copy(); head = Image.new('RGBA', (DW, DH))
    if extra == 'implant':
        head.alpha_composite(IMPLANT)
    elif kind == 0:
        head.alpha_composite(WHOLE_HEAD)
    else:
        dd = 0.25 if extra == 'orif' else d
        for im, dx, dy, rot, c in pieces(kind):
            p = im.rotate(-rot * dd, Image.BICUBIC, center=c) if rot else im
            o = Image.new('RGBA', (DW, DH)); o.alpha_composite(p, (int(round(dx * dd)), int(round(dy * dd))) if (dx or dy) else (0, 0))
            head.alpha_composite(o)
        if extra == 'orif': head.alpha_composite(SCREWS)
    if hl > 0:
        t = Image.new('RGBA', (DW, DH), SKY + (0,))
        t.putalpha(Image.fromarray((np.asarray(head.getchannel('A'), np.float32) * 0.38 * hl * TFADE).astype(np.uint8)))
        head.alpha_composite(t)
    out.alpha_composite(head)
    out = drop_shadow(out, dx=8, dy=14, blur=12, opacity=0.6)
    if box:
        out = out.crop(box); w, h = out.size
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32); e = 40.0
        f = np.clip(np.minimum(np.minimum(xx, w - xx), np.minimum(yy, h - yy)) / e, 0, 1)
        out.putalpha(Image.fromarray((np.asarray(out.getchannel('A'), np.float32) * f).astype(np.uint8)))
    else: out = edge_fade(out)
    _gc[key] = out.resize((int(out.width * s), int(out.height * s)), Image.LANCZOS)
    return _gc[key]

def elbow(main, cx, cy, s, a, kind=0, d=0.0, hl=0.0, extra=None, box=None):
    if a > 0: put(main, elbow_img(kind, d, hl, extra, box, s), cx, cy, a)
def wp(q, cx, cy, s, box=None):
    bx, by, bw, bh = (box[0], box[1], box[2] - box[0], box[3] - box[1]) if box else (0, 0, DW, DH)
    return cx - bw * s / 2 + (q[0] - bx) * s, cy - bh * s / 2 + (q[1] - by) * s

# ------------------------------------------------------------------ drawing helpers
def fit(txt, font, size, col, maxw, track=0):
    im = tl(txt, font, size, col, track=track)
    while im.width > maxw and size > 28:
        size -= 2; im = tl(txt, font, size, col, track=track)
    return im

def pointer(main, a, tip, lx, ly, txt, col=ICE, size=30):
    if a <= 0: return
    lay = aa_image(W, H); d = ImageDraw.Draw(lay)
    lab = tl(txt, 'MontXB', size, col, track=2)
    ex = lx - lab.width / 2 + 14 if lx > tip[0] else lx + lab.width / 2 - 14
    d.line([tip, (ex, ly)], fill=ICE + (int(210 * a),), width=3)
    d.ellipse((tip[0] - 6, tip[1] - 6, tip[0] + 6, tip[1] + 6), fill=ICE + (int(255 * a),))
    main.alpha_composite(lay)
    put(main, lab, lx, ly, a)

def bar(main, glow, x0, y0, x1, y1, col, a, r=16):
    if a <= 0 or x1 - x0 < 4 or y1 - y0 < 4: return
    lay = aa_image(W, H); d = ImageDraw.Draw(lay)
    rr = min(r, (x1 - x0) / 2, (y1 - y0) / 2)
    d.rounded_rectangle((x0 + 6, y0 + 8, x1 + 6, y1 + 8), rr, fill=(8, 18, 32, int(150 * a)))
    d.rounded_rectangle((x0, y0, x1, y1), rr, fill=col + (int(235 * a),))
    if x1 - x0 > 24 and y1 - y0 > 24:
        d.rounded_rectangle((x0 + 6, y0 + 6, x1 - 6, y0 + 6 + min(12, (y1 - y0) / 4)), 5, fill=(255, 255, 255, int(70 * a)))
    main.alpha_composite(lay)
    ImageDraw.Draw(glow).rounded_rectangle((x0, y0, x1, y1), rr, fill=col + (int(60 * a),))

def title(main, txt, sub, a, t, t0, col=WHITE, size=72):
    p = eo(prog(t, t0, t0 + 0.5))
    put(main, fit(txt, 'MontBlack', size, col, 850, track=2), XC, 250, a * p, 1, 10 * (1 - p))
    put(main, fit(sub, 'MontXB', 33, SKY, 850), XC, 328, a * eo(prog(t, t0 + 0.2, t0 + 0.7)))

HBOX = (230, 330, 790, 790)                                            # close-up on the radiocapitellar joint

# ------------------------------------------------------------------ scenes
def s1(t, main, glow, fx):                                     # HOOK / cover
    a = win(t, 0, 3.4, 0.0, 0.4)
    if a <= 0: return
    put(main, pill('CLASSIFIED  #13', 'MontXB', 34, NAVY, SKY + (255,), h=70), XC, 400, a * eo(prog(t, 0.0, 0.3)))
    q = eo(prog(t, 0.0, 0.25))
    put(main, fit('Radial head fracture:', 'MontXB', 54, ICE, 860), XC, 495, a * q)
    p = R.eback(prog(t, 0.05, 0.5))
    k1 = fit('SLING OR FIX?', 'MontBlack', 130, WHITE, 890)
    put(glow, k1, XC, 625, a * 0.3 * clamp(p), clamp(p, 0, 1.2)); put(main, k1, XC, 625, a * clamp(p), clamp(p, 0, 1.2))
    fx['flash'] += 0.2 * math.exp(-((t - 0.45) / 0.08) ** 2)
    q2 = eo(prog(t, 0.5, 1.0))
    put(main, pill('MASON II NON-OP: 40/49 NO COMPLAINTS', 'MontBlack', 28, NAVY, GOOD + (255,), padx=22, h=76), XC, 768 + 20 * (1 - q2), a * q2)
    elbow(main, XC, 1210, 1.0, a * eo(prog(t, 0.0, 0.3)), kind=2, d=eio(prog(t, 0.35, 1.2)), hl=0.9, box=(200, 280, 800, 860))

def s2(t, main, glow, fx):                                     # anatomy
    a = win(t, 3.3, 11.2, 0.35, 0.4)
    if a <= 0: return
    title(main, 'THE RADIOCAPITELLAR JOINT', 'right elbow  ·  AP view', a, t, 3.4)
    cx, cy, s = XC, 880, 0.9
    elbow(main, cx, cy, s, a * eo(prog(t, 3.6, 4.3)), kind=0, hl=eo(prog(t, 6.4, 7.0)))
    P = lambda q: wp(q, cx, cy, s)
    pointer(main, a * eo(prog(t, 4.2, 4.6)), P((392, 480)), 170, 470, 'CAPITELLUM', ICE, 30)
    pointer(main, a * eo(prog(t, 4.6, 5.0)), P((610, 500)), 860, 470, 'TROCHLEA', ICE, 30)
    pointer(main, a * eo(prog(t, 5.0, 5.4)), P((620, 640)), 860, 1060, 'ULNA', ICE, 30)
    pointer(main, a * eo(prog(t, 6.4, 6.8)), P((340, 548)), 190, 1060, 'RADIAL HEAD', SKY, 32)
    q = eo(prog(t, 7.6, 8.1))
    if q > 0:
        y = 1440 + 20 * (1 - q)
        put(main, card(880, 210, outline=SKY + (140,)), XC, y, a * q)
        label(main, '1 IN 3 ELBOW FRACTURES', XC, y - 45, a * q, WHITE, 50, 'MontBlack', 0)
        label(main, 'is a radial head fracture', XC, y + 30, a * q, ICE, 36, 'MontXB', 0)
    label(main, 'Meacher et al. Cureus 2020 (review)', XC, 1600, a * eo(prog(t, 7.8, 8.3)), SUB, 30, 'MontXB', 0)

TYPESC = [('MASON I', 'UNDISPLACED', 'splint + early motion', GOOD),
          ('MASON II', 'DISPLACED, PARTIAL HEAD', 'debated: sling or fix?', SKY),
          ('MASON III', 'COMMINUTED, WHOLE HEAD', 'fix or replace', WARN)]
def s3(t, main, glow, fx):                                     # Mason, type by type
    a = win(t, 11.0, 19.8, 0.35, 0.4)
    if a <= 0: return
    title(main, 'MASON TYPES', 'one fracture line  ·  a displaced piece  ·  many pieces', a, t, 11.1)
    T = [11.7, 13.8, 16.0]
    k = 0 if t < T[1] else (1 if t < T[2] else 2)
    d = eio(prog(t, T[k] + 0.1, T[k] + 0.8)) if k else 0.0
    elbow(main, XC, 735, 1.15, a * eo(prog(t, 11.2, 11.8)), kind=k + 1, d=d, hl=0.6, box=HBOX)
    if k == 1:                                                  # the 2-5 mm step
        q = eo(prog(t, T[1] + 0.8, T[1] + 1.2))
        if q > 0:
            P = lambda p_: wp(p_, XC, 735, 1.15, HBOX)
            x0, y0 = P((300, 514)); _, y1 = P((300, 536))
            lay = aa_image(W, H); dd = ImageDraw.Draw(lay); c = WHITE + (int(240 * a * q),)
            dd.line([(x0 - 30, y0), (x0 + 60, y0)], fill=c, width=4); dd.line([(x0 - 30, y1 - 6), (x0 + 6, y1 - 6)], fill=c, width=4)
            dd.line([(x0 - 14, y0), (x0 - 14, y1 - 6)], fill=c, width=4)
            main.alpha_composite(lay)
            lab = tl('2–5 mm', 'MontBlack', 32, WHITE, track=1); put(main, lab, x0 - 40 - lab.width / 2, (y0 + y1) / 2, a * q)
    z, nm, sub, col = TYPESC[k]
    q = eo(prog(t, T[k] + 0.2, T[k] + 0.6))
    y = 1270
    put(main, card(880, 270, outline=col + (210,)), XC, y + 10 * (1 - q), a * q)
    put(main, fit(z, 'MontBlack', 44, col, 840, track=2), XC, y - 80, a * q)
    put(main, fit(nm, 'MontBlack', 54, WHITE, 840), XC, y - 8, a * q)
    put(main, fit(sub, 'MontXB', 36, ICE, 840), XC, y + 74, a * q)
    for i in range(3):                                          # progress chips
        on = i == k; c = TYPESC[i][3]
        put(main, pill(['I', 'II', 'III'][i], 'MontBlack', 32, NAVY if on else ICE, c + (255,) if on else (44, 70, 102, 255), padx=46, h=62),
            XC + (i - 1) * 190, 1465, a * eo(prog(t, 11.6, 12.0)))
    label(main, 'Mason, Br J Surg 1954  ·  Jordan & Jones 2017', XC, 1600, a * eo(prog(t, 11.6, 12.1)), SUB, 30, 'MontXB', 0)

def s4(t, main, glow, fx):                                     # Mason II evidence
    a = win(t, 19.6, 28.4, 0.35, 0.4)
    if a <= 0: return
    title(main, 'MASON II WITHOUT SURGERY', '49 patients  ·  2 fragments  ·  2–5 mm  ·  30%+ of the surface', a, t, 19.7)
    q = eo(prog(t, 20.0, 20.5))
    elbow(main, 250, 560, 0.62, a * q, kind=2, d=1.0, hl=0.6, box=HBOX)
    q = eo(prog(t, 20.3, 20.8))
    if q > 0:
        x = 690; y = 560 + 20 * (1 - q)
        put(main, card(470, 330, outline=GOOD + (190,)), x, y, a * q)
        label(main, 'MEAN 19 YEARS', x, y - 115, a * q, GOOD, 36, 'MontBlack', 1)
        g = eio(prog(t, 20.8, 21.6))
        label(main, f'{round(40 * g)}/49', x, y - 15, a * q, WHITE, 100, 'MontBlack', 0)
        label(main, 'no complaints', x, y + 80, a * q, ICE, 34, 'MontXB', 0)
        label(main, '6 had a late excision', x, y + 125, a * q, SUB, 30, 'MontXB', 0)
    q = eo(prog(t, 22.0, 22.5))
    if q > 0:
        y = 905 + 20 * (1 - q)
        put(main, card(880, 180, outline=WARN + (170,)), XC, y, a * q)
        label(main, 'X-RAY ARTHROSIS: 82% VS 21%', XC, y - 34, a * q, WHITE, 44, 'MontBlack', 0)
        label(main, 'injured vs uninjured elbow  ·  flexion 137° vs 139°', XC, y + 36, a * q, ICE, 31, 'MontXB', 0)
    q = eo(prog(t, 23.4, 23.9))
    if q > 0:
        yc = 1220 + 20 * (1 - q)
        put(main, card(880, 380, outline=SKY + (140,)), XC, yc + 22, a * q)
        label(main, 'META-ANALYSIS  ·  181 PATIENTS', XC, yc - 115, a * q, SKY, 36, 'MontBlack', 1)
        label(main, 'Elbow score (MEPS): no significant difference', XC, yc - 55, a * q, WHITE, 34, 'MontXB', 0)
        for j, (nm, v, col) in enumerate([('NON-OP', 9.2, GOOD), ('SURGERY', 23.4, WARN)]):
            g = eio(prog(t, 24.0 + 0.3 * j, 24.7 + 0.3 * j)); yy = yc + 25 + j * 75
            nl = tl(nm, 'MontBlack', 30, ICE); put(main, nl, 100 + nl.width / 2 - 15, yy, a * q)
            bar(main, glow, 300, yy - 25, 300 + 460 * v / 23.4 * g, yy + 25, col, a * q)
            if g > 0.6: label(main, f'{v}%', 860, yy, a * q, col, 38, 'MontBlack', 0)
        label(main, 'complications (difference not significant)', XC, yc + 168, a * q * eo(prog(t, 24.8, 25.2)), SUB, 28, 'MontXB', 0)
    put(main, fit('Akesson et al. JBJS Am 2006  ·  Goy et al. JSES RRT 2026', 'MontXB', 30, SUB, 870), XC, 1600, a * eo(prog(t, 20.6, 21.0)))

def s5(t, main, glow, fx):                                     # Mason III: fix or replace
    a = win(t, 28.2, 36.6, 0.35, 0.4)
    if a <= 0: return
    title(main, 'MASON III: FIX OR REPLACE?', '67 patients  ·  1 RCT + 1 comparative study', a, t, 28.3)
    for j, (x, nm, ex, comp, sat, col) in enumerate([(285, 'ORIF', 'orif', 58.1, 51.6, WARN), (735, 'REPLACEMENT', 'implant', 13.9, 91.7, GOOD)]):
        q = eo(prog(t, 28.7 + 0.4 * j, 29.2 + 0.4 * j)); y = 720 + 20 * (1 - q)
        if q <= 0: continue
        put(main, card(430, 640, outline=col + (180,)), x, y, a * q)
        label(main, nm, x, y - 280, a * q, col, 40, 'MontBlack', 2)
        elbow(main, x, y - 85, 0.62, a * q, kind=3, d=1.0, hl=0.0, extra=ex, box=(250, 400, 770, 800))
        g = eio(prog(t, 29.8 + 0.4 * j, 30.6 + 0.4 * j))
        label(main, f'{comp * g:.1f}%', x, y + 140, a * q, col, 72, 'MontBlack', 0)
        label(main, 'complications', x, y + 200, a * q, ICE, 30, 'MontXB', 0)
        label(main, f'satisfactory {sat}%', x, y + 252, a * q * eo(prog(t, 31.4, 31.9)), WHITE, 30, 'MontBlack', 0)
    q = eo(prog(t, 32.4, 32.9))
    if q > 0:
        y = 1260 + 20 * (1 - q)
        put(main, card(880, 190, outline=SKY + (140,)), XC, y, a * q)
        label(main, 'MORE THAN 3 FRAGMENTS:', XC, y - 36, a * q, WHITE, 44, 'MontBlack', 0)
        label(main, 'fixation results poorer, more complications', XC, y + 36, a * q, ICE, 32, 'MontXB', 0)
    q = eo(prog(t, 33.6, 34.1))
    if q > 0:
        y = 1450 + 20 * (1 - q)
        label(main, 'follow-up 5 years or less', XC, y, a * q, SUB, 32, 'MontXB', 0)
    put(main, fit('Li & Chen, Eur J Orthop Surg Traumatol 2014  ·  Jordan 2017', 'MontXB', 30, SUB, 870), XC, 1600, a * eo(prog(t, 29.2, 29.6)))

TIPS = [('Excision: low demand only', ['Removing the head risks valgus', 'instability'], 'Jordan & Jones 2017 (review)'),
        ('Don’t overstuff the joint', ['Overstuffing the radiocapitellar joint:', 'a frequent technical fault'], 'Jordan & Jones 2017 (review)'),
        ('Look for the other injury', ['Radial head fractures frequently', 'come with soft-tissue + bone injuries'], 'Jordan & Jones 2017 (review)')]
def s6(t, main, glow, fx):
    a = win(t, 36.4, 43.0, 0.4, 0.4)
    if a <= 0: return
    label(main, 'TIPS  &  TRICKS', XC, 290, a * eo(prog(t, 36.5, 37.0)), SKY, 56, 'MontBlack', 6)
    for i, (h_, sub, ref) in enumerate(TIPS):
        t0 = 37.0 + 1.6 * i; q = eo(prog(t, t0, t0 + 0.5))
        if q <= 0: continue
        y = 560 + i * 365 + 30 * (1 - q)
        put(main, card(880, 325), XC, y, a * q)
        nm = tl(f'0{i + 1}', 'MontBlack', 60, SKY); put(main, nm, 940 - nm.width / 2, y - 95, a * q)
        lab = fit(h_, 'MontBlack', 44, WHITE, 690); put(main, lab, 90 + lab.width / 2, y - 92, a * q)
        for j, l_ in enumerate(sub):
            lab = fit(l_, 'MontXB', 34, ICE, 830); put(main, lab, 90 + lab.width / 2, y - 16 + 46 * j, a * q)
        lab = fit(ref, 'MontXB', 30, SKY, 790, track=1); put(main, lab, 90 + lab.width / 2, y + 110, a * q)

def s7(t, main, glow, fx):                                     # takeaway + references
    a = win(t, 42.8, 50.0, 0.4, 0.45)
    if a <= 0: return
    label(main, 'REMEMBER', XC, 300, a * eo(prog(t, 42.9, 43.4)), SKY, 48, 'MontBlack', 14)
    p = R.eback(prog(t, 43.1, 43.7))
    big = fit('MASON II: NON-OP IS VALID', 'MontBlack', 100, WHITE, 880)
    put(glow, big, XC, 415, a * 0.35 * clamp(p), clamp(p, 0, 1.2)); put(main, big, XC, 415, a * clamp(p), clamp(p, 0, 1.2))
    put(main, fit('Mason I: splint + early motion', 'MontBlack', 42, GOOD, 860), XC, 515, a * eo(prog(t, 43.5, 44.0)))
    put(main, fit('Mason II: non-op or fix, both supported', 'MontBlack', 42, SKY, 860), XC, 585, a * eo(prog(t, 43.8, 44.3)))
    put(main, fit('Mason III, more than 3 pieces: think replacement', 'MontBlack', 38, WARN, 870), XC, 655, a * eo(prog(t, 44.1, 44.6)))
    q = eo(prog(t, 44.4, 45.0))
    refs = ['Mason ML. Br J Surg 1954;42:123–32', 'Akesson T, et al. JBJS Am 2006;88:1909–14',
            'Goy C, et al. JSES Rev Rep Tech 2026;6:100773', 'Kaas L, et al. J Hand Surg Am 2012;37:1416–21',
            'Li N, Chen S. Eur J Orthop Surg Traumatol 2014;24:851–5', 'Jordan RW, Jones AD. Open Orthop J 2017;11:1405–16',
            'Meacher H, et al. Cureus 2020;12:e7501']
    put(main, card(880, 540, fill=(24, 44, 70, 160), outline=SKY + (80,)), XC, 1020, a * q)
    for i, r_ in enumerate(refs):
        put(main, fit(r_, 'MontXB', 30, ICE, 815), XC, 806 + i * 70, a * q)
    label(main, 'Save it  ·  Share it with a colleague', XC, 1400, a * eo(prog(t, 45.0, 45.6)), WHITE, 38, 'MontXB', 1)

SCENES = [s1, s2, s3, s4, s5, s6, s7]
if __name__ == '__main__':
    main_cli(TL, SCENES, hook_end=2.8, resume=3.4)
