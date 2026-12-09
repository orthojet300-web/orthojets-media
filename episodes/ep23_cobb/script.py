"""Orthojets EP23 - ORTHO NUMBERS #10 - Cobb angle in adolescent idiopathic scoliosis: brace or watch? (20-40 degrees)
Sources (verified on PubMed abstracts / PMC full text, 2026-12-09; PubMed is the only verification source):
  Weinstein SL, Dolan LA, Wright JG, Dobbs MB. Effects of bracing in adolescents with idiopathic scoliosis.
    N Engl J Med 2013;369(16):1512-21. PMID 24047455, PMC3913566, doi 10.1056/NEJMoa1307337. (BrAIST)
    - AIS = lateral curvature with a Cobb angle of more than 10 degrees and vertebral rotation (introduction).
    - Curves larger than 50 degrees: high risk of continued worsening throughout adulthood, usually indicate surgery.
    - 25 institutions (USA and Canada). Inclusion (= typical brace indications): age 10-15 years, Risser grade 0, 1 or 2,
      Cobb angle of the largest curve 20-40 degrees, no previous treatment.
    - Brace: rigid TLSO prescribed for at least 18 hours per day. Outcome: progression to 50 degrees or more (failure)
      vs skeletal maturity without it (success). Trial stopped early owing to efficacy of bracing.
    - Primary (as-treated, randomized + preference cohorts) analysis, 242 patients: success 72% (105/146) braced vs
      48% (46/96) observed, adjusted OR 1.93 (95% CI 1.08-3.46).
    - Intention-to-treat (randomized, 116): 75% (38/51) vs 42% (27/65), OR 4.11 (1.85-9.16). NNT 3.0 (2.0-6.2) to
      prevent one case of curve progression warranting surgery; relative risk reduction 56%.
    - Dose-response (temperature logger, 116 patients): mean wear 12.1 h/day in the first 6 months. Lowest quartile
      (0-6.0 h/day) success 41% (results text; figure legend says 42%), similar to observation (48%); at least 12.9 h/day
      on average: success 90-93%.
    - Baseline mean age 12.7 years, mean Cobb of the largest curve about 30 degrees.
  Weinstein SL, Ponseti IV. Curve progression in idiopathic scoliosis. J Bone Joint Surg Am 1983;65(4):447-55.
    PMID 6833318 (no DOI on PubMed). 133 curves in 102 patients followed an average of 40.5 years: 68% of curves
    progressed after skeletal maturity; curves under 30 degrees at maturity tended not to progress; curves of 50-75
    degrees at maturity, particularly thoracic curves, progressed the most.
  Diagram: posterior-anterior schematic of the spine T1-L5 (vertebral bodies with pedicles and spinous processes, faint
  posterior ribs). A single thoracic curve built as a smooth centreline whose inflection points are the centres of T5
  (upper end vertebra) and T12 (lower end vertebra), so those two are the most tilted vertebrae of the curve. Each end
  vertebra is tilted exactly 15 degrees, in opposite directions, so the true geometric Cobb angle of the drawing is 30
  degrees: lines along the superior endplate of T5 and the inferior endplate of T12, their perpendiculars meet at 30.
"""
import os, sys, math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'kit'))
from ep_common import *

TL = Timeline(50.0, [(10.6, 1.4), (16.2, 1.0), (20.4, 1.4), (25.4, 0.8), (28.6, 1.4), (35.6, 1.6), (42.6, 1.6),
                     (49.0, 0.8)])

XRAY = (168, 208, 242)
SS = 2
CWD = 720
X0 = 360
COBB = 30.0
XC = 515

# ------------------------------------------------------------------ spine geometry (bone space)
NAMES = [f'T{i}' for i in range(1, 13)] + [f'L{i}' for i in range(1, 6)]
HTS = [34 + 1.4 * i for i in range(12)] + [53, 56, 58, 60, 61]
WDS = [68 + 3.4 * i for i in range(12)] + [112, 117, 122, 126, 130]
DSC = [9 + 0.27 * i for i in range(12)] + [13, 13.5, 14, 14.5, 15]
_cy = []; _y = 40.0
for h_, d_ in zip(HTS, DSC):
    _cy.append(_y + h_ / 2); _y += h_ + d_
CHT = int(_y + 70)
IU, IL = NAMES.index('T5'), NAMES.index('T12')
YU, YL = _cy[IU], _cy[IL]
LEN = YL - YU
S0 = math.tan(math.radians(COBB / 2))        # tilt slope of each end vertebra
AMP = LEN * S0 / math.pi
L2 = 1.6 * (YU - _cy[0]); A2 = AMP * L2 / LEN
L3 = 1.5 * (_cy[-1] - YL); A3 = AMP * L3 / LEN

def cx_of(y):
    if y < YU: d = YU - y; return X0 - A2 * math.sin(math.pi * d / L2)
    if y > YL: d = y - YL; return X0 - A3 * math.sin(math.pi * d / L3)
    return X0 + AMP * math.sin(math.pi * (y - YU) / LEN)

def slope(y):
    if y < YU: d = YU - y; return AMP * math.pi / LEN * math.cos(math.pi * d / L2)
    if y > YL: d = y - YL; return -AMP * math.pi / LEN * math.cos(math.pi * d / L3)
    return AMP * math.pi / LEN * math.cos(math.pi * (y - YU) / LEN)

def frame(i):
    """centre, tangent (down the spine) and endplate direction of vertebra i"""
    y = _cy[i]; s = slope(y); n = math.hypot(s, 1)
    return (cx_of(y), y), (s / n, 1 / n), (1 / n, -s / n)

def vpoly(i, scale=1.0):
    c, tv, e = frame(i); w, h = WDS[i] * scale, HTS[i] * scale
    pts = []
    for u, v in [(-0.5, -0.5), (0.5, -0.5)]:
        pass
    # body outline with slightly waisted sides and rounded corners
    for k in range(9):                        # top edge, left -> right
        u = -0.46 + 0.92 * k / 8; pts.append((u * w, -0.5 * h))
    for k in range(9):                        # right side, top -> bottom (waist)
        v = -0.42 + 0.84 * k / 8; pts.append(((0.5 - 0.05 * math.cos(v * math.pi)) * w, v * h))
    for k in range(9):                        # bottom edge, right -> left
        u = 0.46 - 0.92 * k / 8; pts.append((u * w, 0.5 * h))
    for k in range(9):                        # left side, bottom -> top
        v = 0.42 - 0.84 * k / 8; pts.append((-(0.5 - 0.05 * math.cos(v * math.pi)) * w, v * h))
    return [(c[0] + u * e[0] + v * tv[0], c[1] + u * e[1] + v * tv[1]) for u, v in pts]

def local(i, u, v):
    c, tv, e = frame(i); w, h = WDS[i], HTS[i]
    return (c[0] + u * w * e[0] + v * h * tv[0], c[1] + u * w * e[1] + v * h * tv[1])

def endplate(i, top):
    c, tv, e = frame(i); h = HTS[i]
    m = (c[0] - tv[0] * h / 2, c[1] - tv[1] * h / 2) if top else (c[0] + tv[0] * h / 2, c[1] + tv[1] * h / 2)
    return m, e

def big_canvas(): return Image.new('L', (CWD * SS, CHT * SS))
def down(im): return np.asarray(im.resize((CWD, CHT), Image.LANCZOS), np.float32) / 255
def S(p): return (p[0] * SS, p[1] * SS)
def img(a): return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))

def body_mask():
    im = big_canvas(); d = ImageDraw.Draw(im)
    for i in range(len(NAMES)): d.polygon([S(p) for p in vpoly(i)], fill=255)
    return down(im)

def post_mask():
    """pedicles (oval rings) and spinous processes (teardrop) projected on the bodies"""
    im = big_canvas(); d = ImageDraw.Draw(im)
    for i in range(len(NAMES)):
        w, h = WDS[i], HTS[i]
        for sg in (-1, 1):
            c = local(i, sg * 0.30, -0.12); rx, ry = 0.085 * w, 0.24 * h
            d.ellipse((S((c[0] - rx, c[1] - ry)) + S((c[0] + rx, c[1] + ry))), outline=255, width=int(3.2 * SS))
        sp = [local(i, -0.05, 0.05), local(i, 0.05, 0.05), local(i, 0.02, 0.62), local(i, -0.02, 0.62)]
        d.polygon([S(p) for p in sp], fill=200)
    return down(im)

def rib_mask():
    im = big_canvas(); d = ImageDraw.Draw(im)
    for i in range(12):
        lr = 100 + 125 * math.sin(math.pi * (i + 1.2) / 13.5)
        for sg in (-1, 1):
            c, tv, e = frame(i); w = WDS[i]
            pts = []
            for k in range(14):
                u = k / 13
                px = c[0] + sg * (w / 2 + 10 + lr * math.sin(u * math.pi / 2) * 0.98)
                py = c[1] - 14 * math.sin(u * math.pi) + 78 * u ** 2 * lr / 270
                pts.append(S((px, py)))
            d.line(pts, fill=255, width=int(9 * SS), joint='curve')
    return down(im)

BODY_M = body_mask()
POST_M = post_mask()
RIB_M = rib_mask() * (1 - np.clip(BODY_M * 1.5, 0, 1))
_yy = np.mgrid[0:CHT, 0:CWD][0].astype(np.float32)

def build():
    lay = Image.new('RGBA', (CWD, CHT))
    lay.alpha_composite(bone_xray(img(RIB_M), XRAY, alpha=0.34, seed=5, cortex=3))
    lay.alpha_composite(bone_xray(img(BODY_M), XRAY, alpha=0.97, seed=11, cortex=5))
    lay.alpha_composite(bone_xray(img(POST_M), (230, 242, 255), alpha=0.55, seed=7, cortex=2))
    fa = np.asarray(lay).copy()
    fa[..., 3] = (fa[..., 3] * np.clip((CHT - 10 - _yy) / 90, 0, 1)).astype(np.uint8)
    return drop_shadow(Image.fromarray(fa), dx=8, dy=14, blur=12, opacity=0.5)

_base = None
_sc = {}
def spine(s):
    global _base
    if _base is None: _base = build()
    k = round(s, 3)
    if k not in _sc:
        _sc[k] = _base.resize((int(CWD * s), int(CHT * s)), Image.LANCZOS)
        if len(_sc) > 40: _sc.clear()
    return _sc[k]

def bp(cx, cy, s, q): return cx - CWD * s / 2 + q[0] * s, cy - CHT * s / 2 + q[1] * s

def fit(txt, font, size, col, maxw, track=0):
    im = tl(txt, font, size, col, track=track)
    while im.width > maxw and size > 30:
        size -= 2; im = tl(txt, font, size, col, track=track)
    return im

def lerp(a_, b_, r): return a_ + (b_ - a_) * r

def pointer(main, a, tip, lx, ly, txt, col=ICE, size=30):
    if a <= 0: return
    lay = aa_image(W, H); d = ImageDraw.Draw(lay)
    lab = tl(txt, 'MontXB', size, col, track=2)
    ex = lx - lab.width / 2 + 14 if lx > tip[0] else lx + lab.width / 2 - 14
    d.line([tip, (ex, ly)], fill=col + (int(200 * a),), width=3)
    d.ellipse((tip[0] - 6, tip[1] - 6, tip[0] + 6, tip[1] + 6), fill=col + (int(255 * a),))
    main.alpha_composite(lay)
    put(main, lab, lx, ly, a)

def outline_vert(main, glow, cx, cy, s, i, a, col):
    if a <= 0: return
    pts = [bp(cx, cy, s, p) for p in vpoly(i, 1.12)]
    lay = aa_image(W, H); d = ImageDraw.Draw(lay)
    d.line(pts + [pts[0]], fill=col + (int(255 * a),), width=4, joint='curve')
    ImageDraw.Draw(glow).line(pts + [pts[0]], fill=col + (int(140 * a),), width=12)
    main.alpha_composite(lay)

def cobb_lines(main, glow, cx, cy, s, t, t0, a, col=None, angle_lab=True, lab_size=44):
    """end-plate lines (T5 superior, T12 inferior), their perpendiculars and the 30 degree angle"""
    if a <= 0: return
    col = col or SKY
    lay = aa_image(W, H); d = ImageDraw.Draw(lay); g = ImageDraw.Draw(glow)
    (m1, e1), (m2, e2) = endplate(IU, True), endplate(IL, False)
    D = 210
    q1 = eio(prog(t, t0, t0 + 0.6)); q2 = eio(prog(t, t0 + 0.4, t0 + 1.0))
    for (m, e), q in (((m1, e1), q1), ((m2, e2), q2)):
        if q <= 0: continue
        pa = (m[0] - e[0] * 70, m[1] - e[1] * 70); pb = (m[0] + e[0] * (D + 40), m[1] + e[1] * (D + 40))
        pe = (lerp(pa[0], pb[0], q), lerp(pa[1], pb[1], q))
        d.line([bp(cx, cy, s, pa), bp(cx, cy, s, pe)], fill=WHITE + (int(235 * a),), width=4)
    # perpendiculars
    P1 = (m1[0] + e1[0] * D, m1[1] + e1[1] * D); n1 = (-e1[1], e1[0]) if e1[0] * 0 - e1[1] > 0 else (e1[1], -e1[0])
    n1 = (abs(e1[1]), abs(e1[0]))                      # down-right
    P2 = (m2[0] + e2[0] * D, m2[1] + e2[1] * D); n2 = (abs(e2[1]), -abs(e2[0]))  # up-right
    # intersection P1 + a*n1 = P2 + b*n2
    det = n1[0] * (-n2[1]) - n1[1] * (-n2[0])
    rx, ry = P2[0] - P1[0], P2[1] - P1[1]
    al = (rx * (-n2[1]) - ry * (-n2[0])) / det
    X = (P1[0] + al * n1[0], P1[1] + al * n1[1])
    q3 = eio(prog(t, t0 + 1.0, t0 + 1.6))
    if q3 > 0:
        for P, n in ((P1, n1), (P2, n2)):
            L = math.hypot(X[0] - P[0], X[1] - P[1]) + 80
            E = (P[0] + n[0] * L * q3, P[1] + n[1] * L * q3)
            d.line([bp(cx, cy, s, P), bp(cx, cy, s, E)], fill=col + (int(255 * a),), width=4)
            g.line([bp(cx, cy, s, P), bp(cx, cy, s, E)], fill=col + (int(110 * a),), width=10)
    q4 = eo(prog(t, t0 + 1.6, t0 + 2.0))
    if q4 > 0:
        Xc = bp(cx, cy, s, X); r = 62 * s
        a0 = math.degrees(math.atan2(n1[1], n1[0])); a1 = math.degrees(math.atan2(-n2[1], -n2[0]))
        d.arc((Xc[0] - r, Xc[1] - r, Xc[0] + r, Xc[1] + r), min(a0, a1), max(a0, a1), fill=WHITE + (int(255 * a * q4),), width=5)
        main.alpha_composite(lay)
        if angle_lab:
            lb = tl(f'{int(COBB)}°', 'MontBlack', lab_size, WHITE)
            put(glow, lb, Xc[0], Xc[1] + r + lab_size * 0.9, a * q4 * 0.3)
            put(main, lb, Xc[0], Xc[1] + r + lab_size * 0.9, a * q4)
        return
    main.alpha_composite(lay)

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

# ------------------------------------------------------------------ scenes
def s1(t, main, glow, fx):                                     # HOOK / cover
    a = win(t, 0, 3.4, 0.0, 0.4)
    if a <= 0: return
    put(main, pill('ORTHO NUMBERS  #10', 'MontXB', 34, NAVY, SKY + (255,), h=70), W / 2, 410, a * eo(prog(t, 0.0, 0.3)))
    q = eo(prog(t, 0.0, 0.25))
    put(main, fit('Age 12, Risser 0, Cobb 30°:', 'MontXB', 46, ICE, 900), W / 2, 500, a * q)
    put(main, fit('brace or watch?', 'MontXB', 46, ICE, 900), W / 2, 560, a * q)
    p = R.eback(prog(t, 0.05, 0.5))
    k1 = fit('20–40°', 'MontBlack', 200, WHITE, 840)
    put(glow, k1, W / 2, 700, a * 0.3 * clamp(p), clamp(p, 0, 1.2)); put(main, k1, W / 2, 700, a * clamp(p), clamp(p, 0, 1.2))
    fx['flash'] += 0.2 * math.exp(-((t - 0.45) / 0.08) ** 2)
    p2 = R.eback(prog(t, 0.2, 0.65))
    put(main, fit('THE BRACE WINDOW', 'MontBlack', 60, SKY, 860, track=2), W / 2, 845, a * clamp(p2), clamp(p2, 0, 1.2))
    q = eo(prog(t, 0.6, 1.1))
    put(main, pill('NNT 3 TO STAY UNDER 50°', 'MontBlack', 36, NAVY, GOOD + (255,), h=74), W / 2, 950 + 20 * (1 - q), a * q)
    hq = eo(prog(t, 0.0, 0.3)); s = 0.52; cx, cy = 520, 1370
    put(main, spine(s), cx, cy, a * hq)
    cobb_lines(main, glow, cx, cy, s, t, 0.25, a * hq, angle_lab=False)

def s2(t, main, glow, fx):                                     # centrepiece: measuring the Cobb angle
    a = win(t, 3.3, 11.2, 0.35, 0.4)
    if a <= 0: return
    p = eo(prog(t, 3.4, 3.9))
    put(main, fit('MEASURE THE COBB', 'MontBlack', 66, WHITE, 900, track=3), W / 2, 250, a * p, 1, 10 * (1 - p))
    label(main, 'scoliosis = Cobb over 10° + vertebral rotation', W / 2, 325, a * eo(prog(t, 3.6, 4.1)), SKY, 32, 'MontXB', 0)
    cx, cy, s = 580, 900, 0.92
    q = eo(prog(t, 3.6, 4.3))
    put(main, spine(s), cx, cy + 20 * (1 - q), a * q)
    oy = 20 * (1 - q)
    for i, t0, lab_ in ((IU, 4.6, 'UPPER END'), (IL, 5.4, 'LOWER END')):
        qa = a * eo(prog(t, t0, t0 + 0.5))
        outline_vert(main, glow, cx, cy + oy, s, i, qa, SKY)
        c = frame(i)[0]
        tip = bp(cx, cy + oy, s, (c[0] - WDS[i] * 0.58, c[1]))
        ly = tip[1] - 22
        pointer(main, qa, tip, 218, ly, lab_, SKY, 32)
        label(main, f'VERTEBRA  ·  {NAMES[i]}', 218, ly + 44, qa, ICE, 30, 'MontBlack', 1)
    label(main, 'the most tilted vertebra at each end of the curve', XC, 1440, a * eo(prog(t, 5.9, 6.4)), ICE, 30, 'MontXB', 0)
    cobb_lines(main, glow, cx, cy + oy, s, t, 6.6, a, lab_size=48)
    q = eo(prog(t, 8.9, 9.4))
    if q > 0:
        put(main, pill('COBB ANGLE  30°', 'MontBlack', 46, NAVY, SKY + (255,), h=86), XC, 1560 + 16 * (1 - q), a * q)
        label(main, 'end-plate lines  ·  their perpendiculars meet', XC, 1660, a * q, SUB, 31, 'MontXB', 0)

# gauge 0..60 degrees
GX0, GX1, GMAX = 110, 910, 60
def gx(v): return GX0 + (GX1 - GX0) * v / GMAX
def s3(t, main, glow, fx):                                     # the numbers on one ruler
    a = win(t, 11.0, 21.0, 0.35, 0.4)
    if a <= 0: return
    p = R.eback(prog(t, 11.1, 11.6))
    put(main, tl('THE NUMBERS', 'MontBlack', 80, WHITE, track=3), W / 2, 255, a * clamp(p), clamp(p, 0, 1.2))
    label(main, 'largest curve, skeletally immature patient', W / 2, 335, a * eo(prog(t, 11.3, 11.8)), SKY, 32, 'MontXB', 0)
    y = 560
    q = eio(prog(t, 11.4, 12.2))
    if q > 0:
        bar(main, glow, GX0, y - 20, lerp(GX0, GX1, q), y + 20, (70, 96, 128), a, 20)
        segs = [(10, 20, ICE, 12.6), (20, 40, SKY, 13.0), (50, 60, WARN, 13.6)]
        for v0, v1, col, t0 in segs:
            g = eio(prog(t, t0, t0 + 0.5))
            if g > 0: bar(main, glow, gx(v0), y - 20, gx(v0) + (gx(v1) - gx(v0)) * g, y + 20, col, a, 14)
        d = ImageDraw.Draw(main)
        for v in (0, 10, 20, 30, 40, 50, 60):
            if gx(v) > lerp(GX0, GX1, q) + 1: continue
            d.line([(gx(v), y - 34), (gx(v), y + 34)], fill=WHITE + (int(220 * a),), width=3)
            label(main, f'{v}°', gx(v), y + 68, a, WHITE if v in (10, 20, 40, 50) else SUB, 32, 'MontBlack', 0)
    rows = [(12.6, '10°+', 'scoliosis (with rotation)', ICE),
            (13.0, '20–40°', 'BRACE: age 10–15, Risser 0–2', SKY),
            (13.6, '50°+', 'usual surgical threshold', WARN)]
    for i, (t0, num, txt, col) in enumerate(rows):
        qq = eo(prog(t, t0 + 0.3, t0 + 0.8))
        if qq <= 0: continue
        yy = 760 + i * 120 + 16 * (1 - qq)
        put(main, card(880, 100, outline=col + (150,)), XC, yy, a * qq)
        put(main, tl(num, 'MontBlack', 46, col), 215, yy, a * qq)
        lab = fit(txt, 'MontXB', 32, WHITE, 560); put(main, lab, 365 + lab.width / 2, yy, a * qq)
    q = eo(prog(t, 15.2, 15.7))
    if q > 0:
        yc = 1310 + 20 * (1 - q)
        put(main, card(880, 340, outline=SKY + (150,)), XC, yc, a * q)
        label(main, 'AFTER MATURITY  ·  MEAN 40.5 YEARS', XC, yc - 125, a * q, WHITE, 34, 'MontBlack', 1)
        label(main, '68% of curves kept progressing', XC, yc - 60, a * q, ICE, 32, 'MontXB', 0)
        q2 = eo(prog(t, 15.8, 16.2))
        label(main, 'under 30° at maturity: tended not to progress', XC, yc + 10, a * q2, GOOD, 32, 'MontBlack', 0)
        q3 = eo(prog(t, 16.6, 17.0))
        label(main, '50–75° at maturity: progressed the most', XC, yc + 75, a * q3, WARN, 32, 'MontBlack', 0)
        label(main, '133 curves  ·  102 patients', XC, yc + 132, a * q, SUB, 28, 'MontXB', 0)
    label(main, 'Weinstein et al. NEJM 2013  ·  Weinstein & Ponseti 1983', XC, 1655,
          a * eo(prog(t, 13.2, 13.6)), SUB, 28, 'MontXB', 0)

def s4(t, main, glow, fx):                                     # BrAIST: brace or watch
    a = win(t, 20.8, 29.4, 0.35, 0.4)
    if a <= 0: return
    label(main, 'BRACE OR WATCH?', W / 2, 255, a * eo(prog(t, 20.9, 21.4)), WHITE, 72, 'MontBlack', 2)
    label(main, 'BrAIST  ·  25 centres  ·  242 patients', W / 2, 335, a * eo(prog(t, 21.1, 21.6)), SKY, 34, 'MontXB', 0)
    q = eo(prog(t, 21.4, 21.9))
    if q > 0:
        yc = 480 + 16 * (1 - q)
        put(main, card(880, 150, outline=GOOD + (150,)), XC, yc, a * q)
        label(main, 'SUCCESS = SKELETAL MATURITY', XC, yc - 30, a * q, WHITE, 36, 'MontBlack', 1)
        label(main, 'with the curve still under 50°', XC, yc + 30, a * q, GOOD, 32, 'MontXB', 0)
    rows = [(22.2, 'ALL 242 (AS TREATED)', 72, 48, 'adjusted OR 1.93'), (23.6, 'RANDOMISED 116', 75, 42, 'OR 4.11')]
    for i, (t0, head, v1, v2, stat) in enumerate(rows):
        q = eo(prog(t, t0, t0 + 0.45))
        if q <= 0: continue
        yc = 770 + i * 340 + 20 * (1 - q)
        put(main, card(880, 310, outline=SKY + (140,)), XC, yc, a * q)
        label(main, head, XC, yc - 110, a * q, WHITE, 38, 'MontBlack', 1)
        for j, (nm, v, col) in enumerate([('BRACE', v1, GOOD), ('WATCH', v2, WARN)]):
            g = eio(prog(t, t0 + 0.2 + 0.4 * j, t0 + 0.9 + 0.4 * j)); yy = yc - 25 + j * 90
            label(main, nm, 195, yy, a * q, ICE, 30, 'MontBlack', 0)
            bar(main, glow, 300, yy - 26, 300 + 440 * v / 100 * g, yy + 26, col, a * q)
            if g > 0.05: label(main, f'{round(v * g)}%', 830, yy, a * q, col, 44, 'MontBlack', 0)
        label(main, stat, XC, yc + 120, a * q * eo(prog(t, t0 + 1.0, t0 + 1.3)), SUB, 28, 'MontXB', 0)
    pk = R.eback(prog(t, 25.6, 26.1))
    put(main, pill('NNT 3', 'MontBlack', 64, NAVY, GOOD + (255,), h=104), XC, 1450, a * clamp(pk), clamp(pk, 0, 1.2))
    label(main, 'to prevent one curve reaching 50°', XC, 1545, a * eo(prog(t, 26.0, 26.5)), WHITE, 34, 'MontXB', 0)
    label(main, 'trial stopped early for efficacy', XC, 1600, a * eo(prog(t, 26.4, 26.9)), ICE, 30, 'MontXB', 0)
    label(main, 'Weinstein et al.  ·  NEJM 2013', XC, 1665, a * eo(prog(t, 22.2, 22.6)), SUB, 28, 'MontXB', 0)

def s5(t, main, glow, fx):                                     # dose-response: hours in the brace
    a = win(t, 29.2, 36.6, 0.35, 0.4)
    if a <= 0: return
    label(main, 'HOURS MATTER', W / 2, 255, a * eo(prog(t, 29.3, 29.8)), WHITE, 76, 'MontBlack', 3)
    label(main, 'wear logged by a brace sensor  ·  116 patients', W / 2, 335,
          a * eo(prog(t, 29.5, 30.0)), SKY, 32, 'MontXB', 0)
    q = eo(prog(t, 29.8, 30.3))
    if q > 0:
        yc = 500 + 16 * (1 - q)
        put(main, card(880, 170, outline=SKY + (140,)), XC, yc, a * q)
        for x, num, lab_, col in [(300, '18 h+', 'prescribed per day', ICE), (730, '12.1 h', 'mean wear, first 6 mo', WARN)]:
            put(main, tl(num, 'MontBlack', 60, col), x, yc - 18, a * q)
            label(main, lab_, x, yc + 45, a * q, ICE, 28, 'MontXB', 0)
    q = eo(prog(t, 30.8, 31.3))
    if q > 0:
        yc = 960 + 20 * (1 - q)
        put(main, card(880, 560, outline=SKY + (140,)), XC, yc, a * q)
        label(main, 'REACHED MATURITY UNDER 50°', XC, yc - 225, a * q, WHITE, 38, 'MontBlack', 1)
        rows = [('NO BRACE', 'observation', 48, '48%', WARN, 31.2),
                ('0–6 H/DAY', 'lowest quartile', 41, '41%', WARN, 31.9),
                ('12.9+ H/DAY', 'average wear', 91.5, '90–93%', GOOD, 32.8)]
        for j, (nm, sub, v, txt, col, t0) in enumerate(rows):
            g = eio(prog(t, t0, t0 + 0.7)); yy = yc - 120 + j * 145
            qq = eo(prog(t, t0 - 0.2, t0 + 0.2))
            label(main, nm, 300, yy - 34, a * q * qq, ICE, 30, 'MontBlack', 0)
            label(main, sub, 300, yy + 6, a * q * qq, SUB, 28, 'MontXB', 0)
            bar(main, glow, 120, yy + 30, 120 + 560 * v / 100 * g, yy + 72, col, a * q)
            if g > 0.05: label(main, txt, 830, yy + 20, a * q, col, 44, 'MontBlack', 0)
    pk = R.eback(prog(t, 33.8, 34.3))
    put(main, pill('WEAR IT AS PRESCRIBED', 'MontBlack', 44, NAVY, GOOD + (255,), h=84), XC, 1395, a * clamp(pk), clamp(pk, 0, 1.2))
    label(main, 'low wear: similar to no brace at all', XC, 1490, a * eo(prog(t, 34.2, 34.7)), ICE, 32, 'MontXB', 0)
    label(main, 'Weinstein et al.  ·  NEJM 2013', XC, 1600, a * eo(prog(t, 30.9, 31.3)), SUB, 28, 'MontXB', 0)

TIPS = [('Brace window: Cobb 20–40°', 'AGE 10–15  ·  RISSER 0–2  ·  NOT YET TREATED', 'BrAIST  ·  Weinstein et al. NEJM 2013'),
        ('Hours decide the result', '12.9+ H/DAY: 90–93% SUCCESS VS 41%', 'Wear logged by a temperature sensor'),
        ('Goal: maturity under 50°', '50–75° AT MATURITY PROGRESSED THE MOST', 'Weinstein & Ponseti  ·  JBJS Am 1983')]
def s6(t, main, glow, fx):
    a = win(t, 36.4, 43.4, 0.4, 0.4)
    if a <= 0: return
    label(main, 'TIPS  &  TRICKS', W / 2, 300, a * eo(prog(t, 36.5, 37.0)), SKY, 56, 'MontBlack', 6)
    for i, (h_, sub, ref) in enumerate(TIPS):
        t0 = 37.0 + 1.6 * i; q = eo(prog(t, t0, t0 + 0.5))
        if q <= 0: continue
        y = 580 + i * 340 + 30 * (1 - q)
        put(main, card(880, 290), XC, y, a * q)
        nm = tl(f'0{i + 1}', 'MontBlack', 64, SKY); put(main, nm, 905 - nm.width / 2 + 20, y - 76, a * q)
        lab = fit(h_, 'MontBlack', 42, WHITE, 690); put(main, lab, 125 + lab.width / 2, y - 56, a * q)
        lab = fit(sub, 'MontXB', 30, ICE, 790, track=1); put(main, lab, 125 + lab.width / 2, y + 20, a * q)
        lab = fit(ref, 'MontXB', 30, SKY, 790, track=1); put(main, lab, 125 + lab.width / 2, y + 82, a * q)

def s7(t, main, glow, fx):                                     # takeaway + references
    a = win(t, 43.2, 50.0, 0.4, 0.45)
    if a <= 0: return
    label(main, 'REMEMBER', XC, 330, a * eo(prog(t, 43.3, 43.8)), SKY, 48, 'MontBlack', 14)
    p = R.eback(prog(t, 43.5, 44.1))
    big = fit('COBB 20–40°', 'MontBlack', 120, WHITE, 880)
    put(glow, big, XC, 470, a * 0.35 * clamp(p), clamp(p, 0, 1.2)); put(main, big, XC, 470, a * clamp(p), clamp(p, 0, 1.2))
    label(main, 'immature spine: brace it, NNT 3', XC, 590, a * eo(prog(t, 43.9, 44.4)), GOOD, 40, 'MontBlack', 0)
    label(main, 'wear as prescribed  ·  50°+ = surgical range', XC, 660, a * eo(prog(t, 44.2, 44.7)), ICE, 34, 'MontXB', 0)
    q = eo(prog(t, 44.6, 45.2))
    refs = ['Weinstein SL, et al. N Engl J Med', '2013;369(16):1512–21', 'Weinstein SL, Ponseti IV.',
            'J Bone Joint Surg Am 1983;65(4):447–55']
    put(main, card(880, 330, fill=(24, 44, 70, 160), outline=SKY + (80,)), XC, 926, a * q)
    for i, r_ in enumerate(refs):
        put(main, fit(r_, 'MontXB', 30, ICE, 820), XC, (830, 885, 965, 1020)[i], a * q)
    label(main, 'Save it  ·  Share it with a colleague', XC, 1260, a * eo(prog(t, 45.2, 45.8)), WHITE, 38, 'MontXB', 1)

SCENES = [s1, s2, s3, s4, s5, s6, s7]
if __name__ == '__main__':
    main_cli(TL, SCENES, hook_end=2.8, resume=3.4)
