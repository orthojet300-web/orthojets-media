"""Orthojets EP53 - CLASSIFIED #15 - Humeral shaft fracture: brace or fix? FISH trial
Sources (verified on PubMed abstracts / metadata, 2026-12-27; PubMed is the only verification source):
  Ramo L, Sumrein BO, Lepola V, et al. (FISH Investigators). Effect of surgery vs functional bracing on functional
    outcome among patients with closed displaced humeral shaft fractures: the FISH randomized clinical trial.
    JAMA 2020;323(18):1792-1801. PMID 32396179, doi 10.1001/jama.2020.3182. 2 university trauma centres, Finland.
    82 adults, closed unilateral displaced humeral shaft fracture: plate ORIF n = 38 vs functional bracing n = 44.
    Mean age 48.9. DASH at 12 months 8.9 (surgery) vs 12.0 (bracing), difference -3.1 (95% CI -9.6 to 3.3), P = .34;
    MCID 10 points. 13 (30%) of the bracing group had surgery within 12 months; 11 (25%) of the bracing group developed
    nonunion; 3 (8%) of the surgery group had a temporary radial nerve palsy.
  Ramo L, Paavola M, Sumrein BO, et al. Outcomes with surgery vs functional bracing ... need for secondary surgery:
    prespecified secondary analysis of the FISH RCT. JAMA Surg 2021;156(6). PMID 33851991, doi 10.1001/jamasurg.2021.0906.
    Bracing group split: healed 30 (bracing group) vs secondary surgery 14. DASH at 2 years: initial surgery 6.8,
    bracing (healed) 6.0, secondary surgery 17.5. Difference -10.7 (95% CI -19.1 to -2.3; P = .01) initial vs secondary
    surgery; -11.5 (P = .009) bracing vs secondary surgery. Two-thirds heal in the brace, one-third need secondary surgery.
  Shao YC, Harwood P, Grotz MR, Limb D, Giannoudis PV. Radial nerve palsy associated with fractures of the shaft of the
    humerus: a systematic review. J Bone Joint Surg Br 2005;87(12):1647-52. PMID 16326879, doi 10.1302/0301-620X.87B12.16132.
    Prevalence 11.8% (532 palsies in 4517 fractures). Middle and middle-distal shaft fractures significantly more
    associated; transverse and spiral more than oblique and comminuted (p under 0.001). Recovery 88.1% overall;
    spontaneous recovery 70.7% (411 of 581) with conservative care; early exploration vs expectant: no difference.
  Driesman AS, Fisher N, Karia R, Konda S, Egol KA. Fracture site mobility at 6 weeks after humeral shaft fracture
    predicts nonunion without surgery. J Orthop Trauma 2017;31(12):657-62. PMID 28708781, doi 10.1097/BOT.0000000000000960.
    84 non-op patients; mobile at 6 weeks: 82% sensitivity, 99% specificity for nonunion.
  Papasoulis E, et al. Functional bracing of humeral shaft fractures. A review of clinical studies. Injury 2010;41(7):
    e21-7. PMID 19523625, doi 10.1016/j.injury.2009.05.004. Union 94.5%, mean 10.7 weeks; proximal third and AO type A
    fractures had a higher nonunion rate (not statistically significant).
  Orapiriyakul W, et al. Humerus shaft fractures, approaches and management. J Clin Orthop Trauma 2023;43:102230.
    PMID 37588079, doi 10.1016/j.jcot.2023.102230. ORIF with a compression plate has a role in simple or AO/OTA type A.
  Diagram: right humerus, AP view (lateral = viewer's left). Head medial-proximal, greater tuberosity lateral, deltoid
  tuberosity lateral mid-shaft, capitellum lateral and trochlea medial distally, prominent medial epicondyle, olecranon
  fossa above the trochlea. Radial nerve: spiral groove, posterior, from medial-proximal to lateral at the middle-distal
  shaft (dashed where behind the bone). Schematic, labelled.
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
BRACE = (150, 172, 200)
NERVE = (250, 226, 150)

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

# ------------------------------------------------------------------ right humerus, AP view (canvas DW x DH)
DW, DH = 600, 1500
HEAD = ((365, 188), 106)
BODY = [(232, 118), (196, 160), (184, 215), (196, 268), (232, 318), (248, 380), (246, 520), (238, 572), (229, 610),
        (236, 650), (252, 700), (258, 900), (254, 1080), (238, 1160), (204, 1225), (168, 1268), (148, 1300), (158, 1328),
        (194, 1342), (204, 1396), (250, 1428), (298, 1410), (338, 1440), (396, 1436), (430, 1398), (444, 1345),
        (470, 1316), (480, 1286), (462, 1254), (418, 1196), (374, 1130), (352, 1040), (348, 800), (350, 600),
        (356, 440), (372, 330), (376, 270), (330, 236), (284, 150), (262, 112)]
FOSSA = ((318, 1268), 52, 40)
NERVEP = [(380, 500), (358, 570), (318, 650), (282, 720), (256, 790), (228, 850), (208, 920), (200, 1020), (206, 1120),
          (224, 1210)]

def poly_mask(pts, smooth=True, w=DW, h=DH, SS=2):
    big = Image.new('L', (w * SS, h * SS)); d = ImageDraw.Draw(big)
    d.polygon([(x * SS, y * SS) for x, y in (catmull(pts, 8) if smooth else pts)], fill=255)
    return big.resize((w, h), Image.LANCZOS)

def ell_mask(c, rx, ry, w=DW, h=DH, SS=2):
    big = Image.new('L', (w * SS, h * SS))
    ImageDraw.Draw(big).ellipse(((c[0] - rx) * SS, (c[1] - ry) * SS, (c[0] + rx) * SS, (c[1] + ry) * SS), fill=255)
    return big.resize((w, h), Image.LANCZOS)

def build():
    m = ImageChops.lighter(poly_mask(BODY), ell_mask(HEAD[0], HEAD[1], HEAD[1]))
    fo = np.asarray(ell_mask(*FOSSA).filter(ImageFilter.GaussianBlur(10)), np.float32)
    m = Image.fromarray(np.clip(np.asarray(m, np.float32) - 0.30 * fo, 0, 255).astype(np.uint8))
    return m, bone_xray(m, XRAY, alpha=0.96, seed=31)
HM, HX = build()

def _crack(polys, w=8):
    c = Image.new('L', (DW * 2, DH * 2)); d = ImageDraw.Draw(c)
    for pl in polys: d.line([(x * 2, y * 2) for x, y in pl], fill=255, width=w * 2 // 2 * 1)
    return c.resize((DW, DH), Image.LANCZOS).filter(ImageFilter.MaxFilter(3))

def piece(m):
    pc = HX.copy(); pc.putalpha(ImageChops.multiply(HX.getchannel('A'), m)); return pc

# fracture patterns -> (proximal piece, distal piece, extra fragments [(img, centre)], pivot)
def make_type(kind):
    if kind == 'transverse':
        reg = poly_mask([(0, 726), (600, 746), (600, 1500), (0, 1500)], smooth=False)
        cr = _crack([[(200, 732.7), (400, 739.3)]])
        prox = piece(ImageChops.subtract(ImageChops.multiply(HM, ImageChops.invert(reg)), cr))
        dist = piece(ImageChops.subtract(ImageChops.multiply(HM, reg), cr))
        return prox, dist, [], (300, 736)
    if kind == 'spiral':
        SP_ = [(240, 790), (300, 884), (300, 960), (352, 1032)]
        reg = poly_mask([(0, 790)] + SP_ + [(600, 1032), (600, 1500), (0, 1500)], smooth=False)
        cr = _crack([[(222, 762)] + SP_ + [(372, 1060)]])
        prox = piece(ImageChops.subtract(ImageChops.multiply(HM, ImageChops.invert(reg)), cr))
        dist = piece(ImageChops.subtract(ImageChops.multiply(HM, reg), cr))
        return prox, dist, [], (300, 920)
    # comminuted: transverse line + lateral butterfly wedge
    reg = poly_mask([(0, 740), (600, 760), (600, 1500), (0, 1500)], smooth=False)
    wedge = [(200, 660), (345, 752), (200, 844)]
    wm = poly_mask(wedge, smooth=False)
    cr = _crack([[(200, 746.7), (400, 753.3)], [(242, 686), (345, 752), (242, 818)]])
    body = ImageChops.subtract(HM, ImageChops.lighter(wm, cr))
    prox = piece(ImageChops.multiply(body, ImageChops.invert(reg)))
    dist = piece(ImageChops.multiply(body, reg))
    wp_ = piece(ImageChops.subtract(ImageChops.multiply(HM, wm), cr))
    return prox, dist, [wp_], (300, 750)

TYPES = {k: make_type(k) for k in ('transverse', 'spiral', 'comminuted')}
DISP = {'transverse': (26, 0, 8), 'spiral': (-12, 14, 0), 'comminuted': (20, 0, 6)}   # distal dx, dy, varus rot (deg)

def build_plate():
    out = Image.new('RGBA', (DW, DH)); m = Image.new('L', (DW * 2, DH * 2)); d = ImageDraw.Draw(m); S = 2
    d.rounded_rectangle((226 * S, 560 * S, 258 * S, 930 * S), 14 * S, fill=255)
    sc = Image.new('L', (DW * 2, DH * 2)); ds = ImageDraw.Draw(sc)
    for y in range(585, 925, 46):
        if abs(y - 744) < 20: continue
        ds.line([(242 * S, y * S), (346 * S, (y + 2) * S)], fill=150, width=7 * S)
        d.ellipse(((242 - 9) * S, (y - 9) * S, (242 + 9) * S, (y + 9) * S), fill=255)
    mm, ss = m.resize((DW, DH), Image.LANCZOS), sc.resize((DW, DH), Image.LANCZOS)
    out.alpha_composite(volume(ss, METAL, 0.8, r=2, relief=0.6))
    sh = Image.new('RGBA', (DW, DH), (10, 20, 36, 0)); sh.putalpha(mm.filter(ImageFilter.MaxFilter(5)).point(lambda v: int(v * 0.8)))
    out.alpha_composite(sh); out.alpha_composite(volume(mm, METAL, 1.0, r=4, relief=0.9))
    return out
PLATE = build_plate()

def build_brace():
    m = Image.new('L', (DW * 2, DH * 2)); d = ImageDraw.Draw(m); S = 2
    d.rounded_rectangle((140 * S, 430 * S, 460 * S, 1090 * S), 120 * S, fill=255)
    inner = Image.new('L', (DW * 2, DH * 2)); ImageDraw.Draw(inner).rounded_rectangle((170 * S, 460 * S, 430 * S, 1060 * S), 100 * S, fill=255)
    shell = ImageChops.subtract(m, inner.point(lambda v: int(v * 0.72))).resize((DW, DH), Image.LANCZOS)
    out = volume(shell, BRACE, 0.75, r=10, relief=0.8)
    st = Image.new('L', (DW * 2, DH * 2)); ds = ImageDraw.Draw(st)
    for y in (560, 940):
        ds.rounded_rectangle((130 * S, (y - 22) * S, 470 * S, (y + 22) * S), 18 * S, fill=255)
    out.alpha_composite(volume(st.resize((DW, DH), Image.LANCZOS), (96, 120, 156), 0.95, r=5, relief=0.9))
    return out
BRACEL = build_brace()

def _rs(im, dx, dy, rot, c):
    p = im.rotate(rot, Image.BICUBIC, center=c) if rot else im
    o = Image.new('RGBA', (DW, DH)); o.alpha_composite(p, (int(round(dx)), int(round(dy)))); return o

def nerve_layer(a=1.0, hl=0.0):
    lay = Image.new('RGBA', (DW * 2, DH * 2)); d = ImageDraw.Draw(lay); S = 2
    pts = catmull(NERVEP, 8, closed=False)
    col = tuple(int(c * (1 - hl) + s * hl) for c, s in zip(NERVE, SKY))
    for i in range(len(pts) - 1):
        (x0, y0), (x1, y1) = pts[i], pts[i + 1]
        behind = 250 < (x0 + x1) / 2 < 352 and (y0 + y1) / 2 < 900
        if behind and (i // 3) % 2: continue
        d.line([(x0 * S, y0 * S), (x1 * S, y1 * S)], fill=col + (int(255 * a * (0.75 if behind else 1)),), width=(9 if behind else 12) * S)
    return lay.resize((DW, DH), Image.LANCZOS)
NERVEL = nerve_layer(); NERVEH = nerve_layer(hl=1.0)

_gc = {}
def hum_img(kind, d, hl, extra, box, s):
    key = (kind, round(d, 2), round(hl, 1), extra, box, round(s, 3))
    if key in _gc: return _gc[key]
    if len(_gc) > 40: _gc.clear()
    out = Image.new('RGBA', (DW, DH))
    if kind is None:
        out.alpha_composite(HX)
    else:
        prox, dist, frags, c = TYPES[kind]
        dd = 0.0 if extra in ('plate',) else d
        dx, dy, rot = DISP[kind]
        out.alpha_composite(prox)
        dp = _rs(dist, dx * dd, dy * dd, rot * dd, c)
        out.alpha_composite(dp)
        for f in frags: out.alpha_composite(_rs(f, -22 * dd, 2 * dd, 0, c))
        if hl > 0:
            t = Image.new('RGBA', (DW, DH), SKY + (0,))
            t.putalpha(Image.fromarray((np.asarray(dp.getchannel('A'), np.float32) * 0.40 * hl).astype(np.uint8)))
            out.alpha_composite(t)
    if extra == 'plate': out.alpha_composite(PLATE)
    if extra == 'brace': out.alpha_composite(BRACEL)
    if extra == 'nerve': out.alpha_composite(NERVEL)
    if extra == 'nerveh': out.alpha_composite(NERVEH)
    out = drop_shadow(out, dx=8, dy=14, blur=12, opacity=0.6)
    if box:
        out = out.crop(box); w, h = out.size
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32); e = 50.0
        f = np.clip(np.minimum(yy, h - yy) / e, 0, 1)
        out.putalpha(Image.fromarray((np.asarray(out.getchannel('A'), np.float32) * f).astype(np.uint8)))
    _gc[key] = out.resize((int(out.width * s), int(out.height * s)), Image.LANCZOS)
    return _gc[key]

def hum(main, cx, cy, s, a, kind=None, d=0.0, hl=0.0, extra=None, box=None):
    if a > 0: put(main, hum_img(kind, d, hl, extra, box, s), cx, cy, a)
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

def bracket(main, a, x, y0, y1, txt):
    if a <= 0: return
    lay = aa_image(W, H); d = ImageDraw.Draw(lay); c = SKY + (int(220 * a),)
    d.line([(x, y0 + 6), (x, y1 - 6)], fill=c, width=5)
    d.line([(x - 16, y0 + 6), (x, y0 + 6)], fill=c, width=5); d.line([(x - 16, y1 - 6), (x, y1 - 6)], fill=c, width=5)
    main.alpha_composite(lay)
    lab = tl(txt, 'MontXB', 30, ICE, track=2); put(main, lab, x + 22 + lab.width / 2, (y0 + y1) / 2, a)

SHAFT = (90, 300, 510, 1200)                                           # crop on the diaphysis

# ------------------------------------------------------------------ scenes
def s1(t, main, glow, fx):                                     # HOOK / cover
    a = win(t, 0, 3.4, 0.0, 0.4)
    if a <= 0: return
    put(main, pill('CLASSIFIED  #15', 'MontXB', 34, NAVY, SKY + (255,), h=70), XC, 400, a * eo(prog(t, 0.0, 0.3)))
    q = eo(prog(t, 0.0, 0.25))
    put(main, fit('Humeral shaft fracture:', 'MontXB', 56, ICE, 860), XC, 495, a * q)
    p = R.eback(prog(t, 0.05, 0.5))
    k1 = fit('BRACE OR FIX?', 'MontBlack', 130, WHITE, 890)
    put(glow, k1, XC, 625, a * 0.3 * clamp(p), clamp(p, 0, 1.2)); put(main, k1, XC, 625, a * clamp(p), clamp(p, 0, 1.2))
    fx['flash'] += 0.2 * math.exp(-((t - 0.45) / 0.08) ** 2)
    q2 = eo(prog(t, 0.5, 1.0))
    put(main, pill('FISH RCT: 25% NONUNION IN THE BRACE', 'MontBlack', 28, NAVY, WARN + (255,), padx=24, h=76), XC, 768 + 20 * (1 - q2), a * q2)
    hum(main, XC, 1280, 0.86, a * eo(prog(t, 0.0, 0.3)), kind='transverse', d=eio(prog(t, 0.3, 1.1)), hl=0.9, box=(60, 330, 560, 1230))

def s2(t, main, glow, fx):                                     # anatomy
    a = win(t, 3.3, 11.2, 0.35, 0.4)
    if a <= 0: return
    title(main, 'THE HUMERAL SHAFT', 'right humerus  ·  AP view', a, t, 3.4)
    cx, cy, s = 400, 900, 0.70
    hum(main, cx, cy, s, a * eo(prog(t, 3.6, 4.3)), extra='nerve')
    P = lambda q: wp(q, cx, cy, s)
    pointer(main, a * eo(prog(t, 4.2, 4.6)), P((400, 170)), 800, 450, 'HUMERAL HEAD', ICE, 30)
    pointer(main, a * eo(prog(t, 4.5, 4.9)), P((232, 612)), 205, 690, 'DELTOID TUB.', ICE, 28)
    pointer(main, a * eo(prog(t, 4.9, 5.3)), P((212, 960)), 195, 800, 'RADIAL NERVE', NERVE, 28)
    pointer(main, a * eo(prog(t, 5.3, 5.7)), P((318, 1268)), 770, 1420, 'OLECRANON FOSSA', ICE, 28)
    for i, (y0, y1, nm) in enumerate([(320, 597, 'PROXIMAL'), (597, 873, 'MIDDLE'), (873, 1150, 'DISTAL')]):
        x, ya = P((372, y0)); _, yb = P((372, y1))
        bracket(main, a * eo(prog(t, 5.8 + 0.3 * i, 6.2 + 0.3 * i)), x + 40, ya, yb, nm + ' 1/3')
    q = eo(prog(t, 7.0, 7.5))
    if q > 0:
        y = 1568 + 16 * (1 - q)
        put(main, card(880, 230, outline=SKY + (140,)), XC, y, a * q)
        label(main, 'RADIAL NERVE PALSY: 11.8%', XC, y - 60, a * q, WHITE, 46, 'MontBlack', 0)
        label(main, '532 of 4,517 fractures  ·  Shao et al. JBJS Br 2005', XC, y + 10, a * q, ICE, 31, 'MontXB', 0)
        label(main, 'commonest: middle and middle-distal shaft', XC, y + 72, a * q * eo(prog(t, 7.6, 8.1)), SKY, 30, 'MontXB', 0)

TYPESC = [('SIMPLE  ·  AO/OTA TYPE A', 'IF FIXED: PLATE ORIF', 'compression plating still has a role', 'transverse', GOOD),
          ('SPIRAL', 'MIDDLE-DISTAL SHAFT', 'a high-risk level + pattern for radial palsy', 'spiral', SKY),
          ('COMMINUTED', 'WITH A BUTTERFLY WEDGE', 'nerve palsy less common than transverse', 'comminuted', WARN)]
def s3(t, main, glow, fx):                                     # patterns, type by type
    a = win(t, 11.0, 19.8, 0.35, 0.4)
    if a <= 0: return
    title(main, 'READ THE PATTERN', 'level  ·  pattern  ·  radial nerve', a, t, 11.1)
    T = [11.7, 13.8, 16.0]
    k = 0 if t < T[1] else (1 if t < T[2] else 2)
    z, nm, sub, kind, col = TYPESC[k]
    d = eio(prog(t, T[k] + 0.1, T[k] + 0.8))
    cy, s = 740, 0.82
    hum(main, XC, cy, s, a * eo(prog(t, 11.2, 11.8)), kind=kind, d=d, hl=0.6, extra='nerve' if k == 1 else None, box=SHAFT)
    q = eo(prog(t, T[k] + 0.2, T[k] + 0.6))
    y = 1270
    put(main, card(880, 270, outline=col + (210,)), XC, y + 10 * (1 - q), a * q)
    put(main, fit(z, 'MontBlack', 50, col, 840, track=2), XC, y - 80, a * q)
    put(main, fit(nm, 'MontBlack', 46, WHITE, 840), XC, y - 8, a * q)
    put(main, fit(sub, 'MontXB', 36, ICE, 840), XC, y + 74, a * q)
    for i in range(3):                                          # progress chips
        on = i == k; c = TYPESC[i][4]
        put(main, pill(['1', '2', '3'][i], 'MontBlack', 32, NAVY if on else ICE, c + (255,) if on else (44, 70, 102, 255), padx=46, h=62),
            XC + (i - 1) * 190, 1465, a * eo(prog(t, 11.6, 12.0)))
    label(main, 'braced: proximal 1/3 + type A heal less (trend)', XC, 1540, a * eo(prog(t, 12.2, 12.7)), ICE, 31, 'MontXB', 0)
    label(main, 'Shao JBJS Br 2005  ·  Papasoulis Injury 2010', XC, 1610, a * eo(prog(t, 11.6, 12.1)), SUB, 30, 'MontXB', 0)

def s4(t, main, glow, fx):                                     # FISH RCT, 12 months
    a = win(t, 19.6, 28.4, 0.35, 0.4)
    if a <= 0: return
    title(main, 'FISH RCT: 82 ADULTS', 'closed, displaced  ·  plate vs functional brace', a, t, 19.7)
    for j, (x, nm, ex, col, v) in enumerate([(285, 'PLATE', 'plate', SKY, 8.9), (735, 'BRACE', 'brace', SUB, 12.0)]):
        q = eo(prog(t, 20.0 + 0.4 * j, 20.5 + 0.4 * j)); y = 640 + 20 * (1 - q)
        if q <= 0: continue
        put(main, card(430, 520, outline=col + (180,)), x, y, a * q)
        label(main, nm, x, y - 215, a * q, col, 40, 'MontBlack', 2)
        hum(main, x, y - 20, 0.42, a * q, kind='transverse', d=0.0 if ex == 'plate' else 0.25, extra=ex, box=(80, 380, 520, 1160))
        g = eio(prog(t, 21.2 + 0.3 * j, 21.9 + 0.3 * j))
        label(main, f'DASH {v * g:.1f}', x, y + 205, a * q, WHITE, 50, 'MontBlack', 0)
    label(main, 'at 12 months  ·  difference −3.1  ·  p = 0.34', XC, 960, a * eo(prog(t, 22.2, 22.7)), ICE, 34, 'MontXB', 0)
    q = eo(prog(t, 23.4, 23.9))
    if q > 0:
        y = 1230 + 20 * (1 - q)
        put(main, card(880, 340, outline=WARN + (170,)), XC, y, a * q)
        label(main, 'BUT IN THE BRACE', XC, y - 115, a * q, WARN, 44, 'MontBlack', 3)
        g = eio(prog(t, 23.8, 24.6))
        label(main, f'{round(11 * g)} of 44 NONUNION', XC, y - 10, a * q, WHITE, 80, 'MontBlack', 0)
        label(main, '25%  ·  13 (30%) had surgery within 12 months', XC, y + 92, a * q, ICE, 33, 'MontXB', 0)
    label(main, 'plate: 3 (8%) temporary radial nerve palsy', XC, 1480, a * eo(prog(t, 25.0, 25.5)), SUB, 32, 'MontXB', 0)
    put(main, fit('Rämö et al. JAMA 2020 (FISH)', 'MontXB', 30, SUB, 870), XC, 1600, a * eo(prog(t, 20.6, 21.0)))

def s5(t, main, glow, fx):                                     # FISH, 2 years
    a = win(t, 28.2, 36.6, 0.35, 0.4)
    if a <= 0: return
    title(main, 'WHEN THE BRACE FAILS', 'FISH at 2 years  ·  bracing group split by outcome', a, t, 28.3)
    q = eo(prog(t, 28.7, 29.2))
    if q > 0:
        y = 660 + 20 * (1 - q)
        put(main, card(880, 460, outline=SKY + (150,)), XC, y, a * q)
        label(main, 'DASH AT 2 YEARS  (lower = better)', XC, y - 175, a * q, SKY, 34, 'MontBlack', 1)
        rows = [('EARLY PLATE', 6.8, SKY), ('BRACE HEALED', 6.0, GOOD), ('LATE SURGERY', 17.5, WARN)]
        for j, (nm, v, col) in enumerate(rows):
            g = eio(prog(t, 29.3 + 0.35 * j, 30.0 + 0.35 * j)); yy = y - 105 + j * 98
            nl = fit(nm, 'MontBlack', 30, ICE, 260); put(main, nl, 100 + nl.width / 2 - 15, yy, a * q)
            bar(main, glow, 360, yy - 30, 360 + 380 * v / 17.5 * g, yy + 30, col, a * q)
            if g > 0.6: label(main, f'{v}', 840 if v > 12 else 360 + 380 * v / 17.5 + 60, yy, a * q, col if v < 12 else WHITE, 44, 'MontBlack', 0)
        label(main, 'healed in the brace: 30 of 44 (68%)  ·  late surgery: 14', XC, y + 180, a * q * eo(prog(t, 30.8, 31.3)), WHITE, 30, 'MontXB', 0)
    q = eo(prog(t, 31.8, 32.3))
    if q > 0:
        y = 1100 + 20 * (1 - q)
        put(main, card(880, 210, outline=WARN + (170,)), XC, y, a * q)
        label(main, '10.7 POINTS WORSE', XC, y - 42, a * q, WARN, 54, 'MontBlack', 2)
        label(main, 'late surgery vs early plate  ·  p = 0.01', XC, y + 42, a * q, ICE, 33, 'MontXB', 0)
    q = eo(prog(t, 32.9, 33.4))
    if q > 0:
        y = 1340 + 20 * (1 - q)
        put(main, card(880, 200, outline=GOOD + (150,)), XC, y, a * q)
        label(main, '2 IN 3 HEALED IN THE BRACE', XC, y - 40, a * q, WHITE, 48, 'MontBlack', 0)
        label(main, '1 in 3 needed surgery later, and did worse', XC, y + 40, a * q, ICE, 33, 'MontXB', 0)
    put(main, fit('Rämö et al. JAMA Surg 2021 (FISH, 2 years)', 'MontXB', 30, SUB, 870), XC, 1600, a * eo(prog(t, 29.2, 29.6)))

TIPS = [('Test for motion at 6 weeks', ['Still mobile at 6 weeks: nonunion,', 'sensitivity 82%, specificity 99%'], 'Driesman et al. J Orthop Trauma 2017'),
        ('Radial nerve palsy: watch first', ['70.7% recover with conservative care;', 'early exploration did no better'], 'Shao et al. JBJS Br 2005'),
        ('Counsel before you brace', ['DASH gap not significant at 1 year, but', '1 in 4 braced went to nonunion (FISH)'], 'Rämö et al. JAMA 2020')]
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
    for j, txt in enumerate(['BRACE OR PLATE:', 'NO SIGNIFICANT GAP']):
        big = fit(txt, 'MontBlack', 96, WHITE, 880)
        put(glow, big, XC, 400 + 100 * j, a * 0.35 * clamp(p), clamp(p, 0, 1.2)); put(main, big, XC, 400 + 100 * j, a * clamp(p), clamp(p, 0, 1.2))
    put(main, fit('in DASH at 1 year  ·  plate 8.9 vs brace 12.0, p = 0.34', 'MontBlack', 38, ICE, 870), XC, 590, a * eo(prog(t, 43.4, 43.9)))
    put(main, fit('Brace: 25% nonunion, 30% crossed to surgery', 'MontBlack', 40, WARN, 870), XC, 650, a * eo(prog(t, 43.5, 44.0)))
    put(main, fit('Late surgery: worse DASH at 2 years', 'MontBlack', 40, WHITE, 870), XC, 708, a * eo(prog(t, 43.8, 44.3)))
    put(main, fit('Check fracture motion at 6 weeks', 'MontBlack', 42, GOOD, 860), XC, 766, a * eo(prog(t, 43.9, 44.4)))
    put(main, fit('Radial palsy: 70.7% recover without surgery', 'MontBlack', 42, SKY, 860), XC, 824, a * eo(prog(t, 44.1, 44.6)))
    q = eo(prog(t, 44.4, 45.0))
    refs = ['Rämö L, et al. JAMA 2020;323:1792–1801', 'Rämö L, et al. JAMA Surg 2021;156(6)',
            'Shao YC, et al. JBJS Br 2005;87:1647–52', 'Driesman AS, et al. J Orthop Trauma 2017;31:657–62',
            'Papasoulis E, et al. Injury 2010;41:e21–7', 'Orapiriyakul W, et al. J Clin Orthop Trauma 2023;43']
    put(main, card(880, 480, fill=(24, 44, 70, 160), outline=SKY + (80,)), XC, 1150, a * q)
    for i, r_ in enumerate(refs):
        put(main, fit(r_, 'MontXB', 30, ICE, 815), XC, 966 + i * 70, a * q)
    label(main, 'Save it  ·  Share it with a colleague', XC, 1490, a * eo(prog(t, 45.0, 45.6)), WHITE, 38, 'MontXB', 1)

SCENES = [s1, s2, s3, s4, s5, s6, s7]
if __name__ == '__main__':
    main_cli(TL, SCENES, hook_end=2.8, resume=3.4)
