"""Orthojets EP38 - CLINICAL RULES #9 - Knee injury after a fall: X-ray or not? The Pittsburgh knee rules.
Sources (verified on PubMed abstracts / metadata, 2026-12-08; PubMed is the only verification source):
  Seaberg DC, Jackson R. Clinical decision rule for knee radiographs. Am J Emerg Med 1994;12(5):541-3. PMID 8060409,
    doi 10.1016/0735-6757(94)90274-7. Phase I: retrospective, 201 patients; phase II: prospective validation, 133 patients.
    Rule: a fall or blunt trauma mechanism WITH EITHER inability to ambulate OR age younger than 12 or older than 50 years.
    Prospective: sensitivity 100%, specificity 79%; X-rays could have been reduced by 78%.
  Seaberg DC, Yealy DM, Lukens T, Auble T, Mathias S. Multicenter comparison of two clinical decision rules for the use of
    radiography in acute, high-risk knee injuries. Ann Emerg Med 1998;32(1):8-13. PMID 9656942,
    doi 10.1016/s0196-0644(98)70092-7. Prospective, blinded, 3 urban teaching-hospital EDs, 934 patients enrolled.
    Pittsburgh applicable in 745 (91 fractures, 12.2%): missed 1, sensitivity 99% (95% CI 94-100), specificity 60% (56-64).
    Ottawa applicable in 750 (87 fractures, 11.6%): missed 3, sensitivity 97% (90-99), specificity 27% (23-30).
  Cheung TC et al. Diagnostic accuracy and reproducibility of the Ottawa Knee Rule vs the Pittsburgh Decision Rule.
    Am J Emerg Med 2013;31(4):641-5. PMID 23399332, doi 10.1016/j.ajem.2012.11.003. 90 injuries (adults), 7 fractures.
    Pittsburgh: sensitivity 0.86, specificity 0.51; Ottawa: 0.86 / 0.27 (P = .002). Kappa 0.71 (Pittsburgh) vs 0.51 (Ottawa).
  El Ashry SR et al. Ortop Traumatol Rehabil 2016;18(5):470-5. PMID 28102159, doi 10.5604/15093492.1226277.
    District general hospital, before/after implementing the Pittsburgh rules: knee X-ray in 72.12% -> 24% of patients
    (66.7% reduction); fracture yield 6.1% -> 36.8%; sensitivity 100%, specificity 85.3%.
  Kiel CM, Mikkelsen KL, Krogsgaard MR. Why tibial plateau fractures are overlooked. BMC Musculoskelet Disord 2018;19:244.
    PMID 30031386, doi 10.1186/s12891-018-2170-z. 137 patients with a delayed diagnosis (Danish register, 18 years).
    50 of 79 patients who had no X-ray were candidates for radiographs by the Pittsburgh rules. Of 53 not diagnosed on the
    first radiographs, the fracture was visible or suspected in retrospect in 84%. Position worsened by diagnosis in 53%;
    significant disability compensation in 36%. Normal films + clinical suspicion: consider oblique X-rays, MRI or CT.
  Diagram (schematic, labelled): LEFT knee, AP view (patient facing the viewer, so the lateral side and the fibula are on
  the viewer's RIGHT). Distal femur with condyles and intercondylar notch, patella projected over the distal femur with its
  lower pole above the joint line, tibial plateau with the tibial spines, fibular head below and behind the lateral tibial
  condyle (proximal tibiofibular joint), fibular shaft lateral to the tibia.
"""
import os, sys, math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageChops
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'kit'))
from ep_common import *

TL = Timeline(45.4, [(7.8, 1.2), (10.8, 1.2), (13.8, 1.2), (16.6, 1.8), (23.4, 2.0), (25.4, 0.8), (30.6, 2.0),
                     (37.8, 2.2), (44.2, 1.0)])

# ------------------------------------------------------------------ diagram: LEFT knee, AP (canvas DW x DH)
DW, DH = 520, 780
XRAY = (170, 210, 242)
SS = 2

def catmull(pts, n=10):
    P = pts + pts[:3]; out = []
    for i in range(len(pts)):
        p0, p1, p2, p3 = pts[i - 1], P[i], P[i + 1], P[i + 2]
        for k in range(n):
            t = k / n; t2, t3 = t * t, t ** 3
            out.append(tuple(0.5 * (2 * p1[j] + (-p0[j] + p2[j]) * t + (2 * p0[j] - 5 * p1[j] + 4 * p2[j] - p3[j]) * t2 +
                                    (-p0[j] + 3 * p1[j] - 3 * p2[j] + p3[j]) * t3) for j in range(2)))
    return out

def mirror(pts): return [(DW - x, y) for x, y in pts]
# drawn as a right knee (lateral on the left), then mirrored into a LEFT knee (lateral / fibula on the viewer's right)
FEMUR = mirror([(225, 0), (335, 0), (338, 220), (370, 280), (408, 325), (418, 358), (408, 384), (372, 398), (332, 392),
                (304, 376), (280, 364), (256, 376), (228, 392), (186, 398), (152, 384), (142, 358), (152, 325), (190, 280),
                (222, 220)])
TIBIA = mirror([(146, 410), (180, 402), (240, 404), (264, 386), (278, 398), (294, 384), (318, 404), (380, 402), (414, 410),
                (410, 440), (385, 482), (342, 532), (334, 565), (334, 790), (226, 790), (226, 565), (218, 532), (176, 482),
                (150, 440)])
FIBULA = mirror([(116, 478), (126, 450), (156, 438), (182, 448), (192, 476), (182, 508), (171, 530), (170, 790), (144, 790),
                 (144, 530), (128, 510)])
PAT_C, PAT_R = (DW - 280, 300), (60, 76)
FIB_HEAD = (DW - 156, 470)

def poly_mask(pts):
    big = Image.new('L', (DW * SS, DH * SS))
    ImageDraw.Draw(big).polygon([(x * SS, y * SS) for x, y in catmull(pts, 8)], fill=255)
    return big.resize((DW, DH), Image.LANCZOS)

def ell_mask(c, r):
    big = Image.new('L', (DW * SS, DH * SS))
    ImageDraw.Draw(big).ellipse(((c[0] - r[0]) * SS, (c[1] - r[1]) * SS, (c[0] + r[0]) * SS, (c[1] + r[1]) * SS), fill=255)
    return big.resize((DW, DH), Image.LANCZOS)

_yy = np.arange(DH, dtype=np.float32)[:, None] * np.ones((1, DW), np.float32)
_FADE = np.clip((_yy - 10) / 130.0, 0, 1) * np.clip((DH - 20 - _yy) / 140.0, 0, 1)
def faded(m): return Image.fromarray((np.asarray(m, np.float32) * _FADE).astype(np.uint8))

def build():
    masks = [faded(poly_mask(p)) for p in (FIBULA, TIBIA, FEMUR)]
    union = masks[0]
    for m in masks[1:]: union = ImageChops.lighter(union, m)
    soft_m = union.filter(ImageFilter.MaxFilter(45)).filter(ImageFilter.GaussianBlur(20))
    soft_m = faded(soft_m.point(lambda v: 255 if v > 90 else int(v * 255 / 90)))
    lay = Image.new('RGBA', (DW, DH))
    lay.alpha_composite(volume(soft_m, (64, 98, 140), alpha=0.5, r=16, relief=0.6))
    for i, m in enumerate(masks):
        lay.alpha_composite(bone_xray(m, XRAY, alpha=0.95, seed=11 + i))
    lay.alpha_composite(bone_xray(ell_mask(PAT_C, PAT_R), (215, 232, 250), alpha=0.55, seed=21))   # patella over the femur
    pad = 40
    big = Image.new('RGBA', (DW + 2 * pad, DH + 2 * pad)); big.alpha_composite(lay, (pad, pad))
    big = drop_shadow(big, dx=10, dy=16, blur=14, opacity=0.55)
    return big.crop((pad, pad, pad + DW, pad + DH))

KNEE = build()
_dc = {}
def diagram(s):
    k = round(s, 3)
    if k not in _dc: _dc[k] = KNEE.resize((int(DW * s), int(DH * s)), Image.LANCZOS) if abs(s - 1) > 1e-3 else KNEE
    return _dc[k]

def dp(q, cx, cy, s): return cx - DW * s / 2 + q[0] * s, cy - DH * s / 2 + q[1] * s

def fit(txt, font, size, col, maxw, track=0):
    im = tl(txt, font, size, col, track=track)
    while im.width > maxw and size > 28:
        size -= 2; im = tl(txt, font, size, col, track=track)
    return im

def pointer(main, a, tip, lx, ly, lines, col=ICE, size=30, lcol=ICE):
    if a <= 0: return
    if isinstance(lines, str): lines = [lines]
    labs = [tl(s_, 'MontXB', size, col, track=2) for s_ in lines]
    wmax = max(l.width for l in labs)
    lay = aa_image(W, H); d = ImageDraw.Draw(lay)
    ex = lx - wmax / 2 + 10 if lx > tip[0] else lx + wmax / 2 - 10
    d.line([tip, (ex, ly)], fill=lcol + (int(210 * a),), width=3)
    d.ellipse((tip[0] - 6, tip[1] - 6, tip[0] + 6, tip[1] + 6), fill=lcol + (int(255 * a),))
    main.alpha_composite(lay)
    for i, l in enumerate(labs): put(main, l, lx, ly + i * (size + 8), a)

def impact(main, glow, c, t, a, col=WARN, s=1.0):
    """blunt blow / fall: burst on the knee with 4 converging arrows"""
    if a <= 0: return
    lay = aa_image(W, H); d = ImageDraw.Draw(lay)
    k = 0.5 + 0.5 * math.sin(t * 6)
    pts = []
    for i in range(16):
        r = (46 if i % 2 == 0 else 22) * s * (0.9 + 0.15 * k); ang = math.pi * 2 * i / 16 + 0.2
        pts.append((c[0] + r * math.cos(ang), c[1] + r * math.sin(ang)))
    d.polygon(pts, fill=col + (int(200 * a),))
    for ang in (-140, -40, 40, 140):
        ra, r0 = math.radians(ang), (118 - 18 * k) * s
        x0, y0 = c[0] + r0 * math.cos(ra), c[1] + r0 * math.sin(ra)
        x1, y1 = c[0] + 64 * s * math.cos(ra), c[1] + 64 * s * math.sin(ra)
        d.line([(x0, y0), (x1, y1)], fill=col + (int(255 * a),), width=max(3, int(7 * s)))
        ah = math.atan2(y1 - y0, x1 - x0)
        d.polygon([(x1 + 14 * s * math.cos(ah), y1 + 14 * s * math.sin(ah)),
                   (x1 + 14 * s * math.cos(ah + 2.4), y1 + 14 * s * math.sin(ah + 2.4)),
                   (x1 + 14 * s * math.cos(ah - 2.4), y1 + 14 * s * math.sin(ah - 2.4))], fill=col + (int(255 * a),))
    main.alpha_composite(lay)
    ImageDraw.Draw(glow).ellipse((c[0] - 70 * s, c[1] - 70 * s, c[0] + 70 * s, c[1] + 70 * s), fill=col + (int(110 * a),))

def film_frame(main, glow, x0, y0, x1, y1, a, col):
    """dashed X-ray film frame with corner marks"""
    if a <= 0: return
    lay = aa_image(W, H); d = ImageDraw.Draw(lay)
    def dash(p, q):
        n = max(2, int(math.hypot(q[0] - p[0], q[1] - p[1]) / 24))
        for i in range(0, n, 2):
            u0, u1 = i / n, (i + 1) / n
            d.line([(p[0] + (q[0] - p[0]) * u0, p[1] + (q[1] - p[1]) * u0), (p[0] + (q[0] - p[0]) * u1, p[1] + (q[1] - p[1]) * u1)],
                   fill=col + (int(240 * a),), width=5)
    dash((x0, y0), (x1, y0)); dash((x1, y0), (x1, y1)); dash((x1, y1), (x0, y1)); dash((x0, y1), (x0, y0))
    for (x, y, sx, sy) in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
        d.line([(x, y + sy * 50), (x, y), (x + sx * 50, y)], fill=col + (int(255 * a),), width=9)
    main.alpha_composite(lay)
    ImageDraw.Draw(glow).rectangle((x0, y0, x1, y1), outline=col + (int(70 * a),), width=18)

def foot(d, x, y, a, col, left):
    s = -1 if left else 1
    d.ellipse((x - 20, y - 30, x + 20, y + 36), fill=col + (int(255 * a),))
    for dx, dy, r in [(-13, -45, 8), (-2, -50, 7), (8, -48, 6), (15, -41, 5), (20, -33, 4)]:
        d.ellipse((x + s * dx - r, y + dy - r, x + s * dx + r, y + dy + r), fill=col + (int(255 * a),))

# ------------------------------------------------------------------ right-hand panels (x 610-950)
PX = 790
def panel_mech(main, glow, a, t, p):
    if a <= 0: return
    impact(main, glow, (PX, 560), t, a, WARN, 0.8)
    label(main, 'BLUNT TRAUMA', PX, 700, a, WHITE, 36, 'MontBlack', 1)
    q = eo(clamp(p * 2 - 0.4))
    label(main, 'OR', PX, 770, a * q, SKY, 34, 'MontBlack', 2)
    d = ImageDraw.Draw(main)
    y = 830 + 70 * eio(clamp((t * 0.8) % 1.4))
    d.line([(PX, 830), (PX, y)], fill=WARN + (int(255 * a * q),), width=8)
    d.polygon([(PX, y + 26), (PX - 18, y), (PX + 18, y)], fill=WARN + (int(255 * a * q),))
    d.line([(PX - 90, 940), (PX + 90, 940)], fill=ICE + (int(220 * a * q),), width=6)
    for i in range(6):
        x = PX - 80 + i * 32
        d.line([(x, 944), (x - 16, 964)], fill=ICE + (int(160 * a * q),), width=3)
    label(main, 'A FALL', PX, 1010, a * q, WHITE, 36, 'MontBlack', 1)

def panel_age(main, glow, a, t, p):
    if a <= 0: return
    d = ImageDraw.Draw(main); g = ImageDraw.Draw(glow)
    for i, (cy, top, num) in enumerate(((580, 'UNDER', '12'), (880, 'OVER', '50'))):
        q = R.eback(clamp(p * 2.2 - i * 0.9))
        if q <= 0: continue
        r = 102
        d.ellipse((PX - r, cy - r, PX + r, cy + r), outline=WARN + (int(255 * a * clamp(q)),), width=8)
        g.ellipse((PX - r, cy - r, PX + r, cy + r), outline=WARN + (int(80 * a * clamp(q)),), width=18)
        label(main, top, PX, cy - 40, a * clamp(q), SUB, 28, 'MontXB', 2)
        put(main, tl(num, 'MontBlack', 84, WHITE), PX, cy + 22, a * clamp(q), clamp(q, 0, 1.15))
    label(main, 'OR', PX, 730, a * eo(clamp(p * 2.2 - 0.9)), SKY, 34, 'MontBlack', 2)
    label(main, 'YEARS OLD', PX, 1020, a * eo(clamp(p * 2.2 - 1.2)), WHITE, 32, 'MontBlack', 1)

def panel_walk(main, glow, a, t, p):
    if a <= 0: return
    d = ImageDraw.Draw(main)
    pos = [(750, 900), (830, 790), (750, 680), (830, 570)]
    n = p * 4.4
    for i, (x, y) in enumerate(pos):
        q = clamp(n - i)
        if q <= 0: continue
        foot(d, x, y, a * q * (0.55 if i == 3 else 1), WARN, i % 2 == 0)
    q = eo(clamp(p * 1.6 - 0.7))
    if q > 0:
        cross(d, 830, 560, 110, WARN, a * q, 12)
    label(main, "CAN'T WALK", PX, 1000, a * eo(clamp(p * 2 - 0.4)), WARN, 46, 'MontBlack', 1)
    label(main, 'unable to ambulate', PX, 1056, a * eo(clamp(p * 2 - 0.7)), WHITE, 30, 'MontXB', 0)

ROWS = [(5.6, '1', 'Blunt trauma or a fall', 'MECHANISM'), (8.6, '2', 'Age under 12 or over 50', None),
        (11.6, '3', 'Unable to walk', None)]
def crit_row(main, glow, a, y, n, txt, active, col=SKY):
    if a <= 0: return
    fill = (70, 34, 44, 210) if active else (30, 54, 84, 170)
    oc = WARN if active else col
    put(main, card(880, 88, fill=fill, outline=oc + (220,), r=30), XC, y, a)
    put(main, tl(n, 'MontBlack', 46, oc), 125, y, a)
    lab = fit(txt, 'MontBlack', 36, WHITE, 680); put(main, lab, 172 + lab.width / 2, y, a)

def gauge(main, glow, y, a, t0, t, name, v, col, note, txt=None):
    q = eo(prog(t, t0, t0 + 0.4))
    if q <= 0: return
    y = y + 20 * (1 - q)
    put(main, card(880, 230), XC, y, a * q)
    im = fit(name, 'MontBlack', 40, WHITE, 600); put(main, im, 120 + im.width / 2, y - 55, a * q)
    g_ = eio(prog(t, t0 + 0.2, t0 + 1.1))
    s = txt if (txt and g_ >= 1) else f'{round(v * g_)}%'
    nb = tl(s, 'MontBlack', 70, col); put(main, nb, 905 - nb.width / 2, y - 55, a * q)
    d = ImageDraw.Draw(main)
    d.rounded_rectangle((120, y + 10, 910, y + 40), 15, fill=(60, 90, 125, int(200 * a * q)))
    d.rounded_rectangle((120, y + 10, 120 + max(30, 790 * v / 100 * g_), y + 40), 15, fill=col + (int(255 * a * q),))
    ImageDraw.Draw(glow).rounded_rectangle((120, y + 10, 120 + 790 * v / 100 * g_, y + 40), 15, fill=col + (int(60 * a * q),))
    im = fit(note, 'MontXB', 30, SUB, 790); put(main, im, 120 + im.width / 2, y + 82, a * q)

# ------------------------------------------------------------------ scenes
XC = 515
def s1(t, main, glow, fx):                                     # HOOK / cover
    a = win(t, 0, 3.4, 0.0, 0.4)
    if a <= 0: return
    put(main, pill('CLINICAL RULES  #9', 'MontXB', 34, NAVY, SKY + (255,), h=70), W / 2, 420, a * eo(prog(t, 0.0, 0.3)))
    q = eo(prog(t, 0.0, 0.25))
    put(main, fit('Fell on the knee, now in the ED:', 'MontXB', 46, ICE, 860), W / 2, 520, a * q)
    p = R.eback(prog(t, 0.05, 0.5))
    k1 = fit('X-RAY OR NOT?', 'MontBlack', 124, WHITE, 840)
    put(glow, k1, W / 2, 650, a * 0.3 * clamp(p), clamp(p, 0, 1.2)); put(main, k1, W / 2, 650, a * clamp(p), clamp(p, 0, 1.2))
    fx['flash'] += 0.2 * math.exp(-((t - 0.45) / 0.08) ** 2)
    p2 = R.eback(prog(t, 0.2, 0.65))
    put(main, fit('PITTSBURGH KNEE RULES', 'MontBlack', 60, SKY, 880, track=2), W / 2, 790, a * clamp(p2), clamp(p2, 0, 1.2))
    q = eo(prog(t, 0.6, 1.1))
    put(main, fit('2 steps  ·  99% sensitive', 'MontXB', 42, WHITE, 860), W / 2, 880 + 20 * (1 - q), a * q)
    hq = eo(prog(t, 0.0, 0.35)); cx, cy, s = 540, 1300, 0.62
    put(main, diagram(s), cx, cy + 20 * (1 - hq), a * hq)
    P = lambda q_: dp(q_, cx, cy + 20 * (1 - hq), s)
    impact(main, glow, P(PAT_C), t, a * eo(prog(t, 0.3, 0.7)), WARN, 0.62)
    x0, y0 = P((-10, 120)); x1, y1 = P((DW + 10, 740))
    film_frame(main, glow, x0, y0, x1, y1, a * eo(prog(t, 0.5, 0.9)) * 0.85, SKY)

CX, CY, S = 330, 720, 0.82
def s2(t, main, glow, fx):                                     # centrepiece: the rule drawn on the knee
    a = win(t, 3.3, 19.0, 0.35, 0.45)
    if a <= 0: return
    q = eo(prog(t, 3.4, 3.9))
    put(main, fit('PITTSBURGH KNEE RULES', 'MontBlack', 56, WHITE, 880, track=2), XC, 250, a * q, 1, 8 * (1 - q))
    label(main, 'Left knee  ·  AP view  ·  schematic', XC, 322, a * eo(prog(t, 3.6, 4.1)), SKY, 32, 'MontXB', 0)
    bp = eo(prog(t, 3.5, 4.4)); cy = CY + 24 * (1 - bp)
    res = eo(prog(t, 14.6, 15.1))
    put(main, diagram(S), CX, cy, a * bp)
    P = lambda q_: dp(q_, CX, cy, S)
    la = a * eo(prog(t, 4.2, 4.7)) * (1 - eo(prog(t, 5.3, 5.6)))
    pointer(main, la, P((DW - 290, 180)), 760, 440, 'FEMUR', ICE, 31)
    pointer(main, la, P(PAT_C), 760, 580, 'PATELLA', ICE, 31)
    pointer(main, la, P(FIB_HEAD), 790, 760, ['FIBULAR', 'HEAD'], ICE, 31)
    pointer(main, la, P((DW - 280, 650)), 760, 960, 'TIBIA', ICE, 31)
    act = -1
    for i, r in enumerate(ROWS):
        t1 = ROWS[i + 1][0] if i < 2 else 14.6
        if r[0] - 0.2 <= t < t1 - 0.2: act = i
    pa = lambda i: a * win(t, ROWS[i][0] - 0.2, (ROWS[i + 1][0] - 0.2) if i < 2 else 14.6, 0.3, 0.3)
    # mechanism: the blow on the knee stays (dimmer) once shown
    if t >= ROWS[0][0] - 0.2:
        impact(main, glow, P(PAT_C), t, a * (1.0 if act == 0 else 0.45) * eo(prog(t, 5.4, 5.8)) * (1 - 0.6 * res), WARN, 0.8)
    panel_mech(main, glow, pa(0), t, prog(t, 5.4, 6.4))
    panel_age(main, glow, pa(1), t, prog(t, 8.4, 9.6))
    panel_walk(main, glow, pa(2), t, prog(t, 11.4, 12.8))
    for i, (t0, n, txt, _) in enumerate(ROWS):
        ra = a * eo(prog(t, t0 - 0.3, t0 + 0.2))
        crit_row(main, glow, ra, 1150 + i * 108, n, txt, act == i)
    # connectors: "+" between 1 and the pair, "OR" between 2 and 3
    ca = a * eo(prog(t, 8.4, 8.8))
    if ca > 0:
        put(main, pill('AND ONE OF:', 'MontBlack', 28, NAVY, SKY + (255,), padx=20, h=46), 800, 1204, ca)
    ca = a * eo(prog(t, 11.4, 11.8))
    if ca > 0:
        put(main, pill('OR', 'MontBlack', 28, NAVY, ICE + (255,), padx=20, h=46), 860, 1312, ca)
    # result: X-ray film frame around the knee + the rule in one line
    if res > 0:
        x0, y0 = P((-6, 110)); x1, y1 = P((DW + 6, 750))
        film_frame(main, glow, x0, y0, x1, y1, a * res, GOOD)
        pk = R.eback(prog(t, 14.8, 15.3))
        im = tl('X-RAY', 'MontBlack', 80, GOOD)
        put(glow, im, PX, 640, a * res * 0.3, clamp(pk, 0, 1.15)); put(main, im, PX, 640, a * res * clamp(pk), clamp(pk, 0, 1.15))
        label(main, 'if 1 + (2 or 3)', PX, 730, a * eo(prog(t, 15.0, 15.4)), WHITE, 36, 'MontBlack', 0)
        label(main, 'NO X-RAY', PX, 860, a * eo(prog(t, 15.6, 16.0)), SUB, 52, 'MontBlack', 1)
        label(main, 'if the rule', PX, 925, a * eo(prog(t, 15.8, 16.2)), WHITE, 32, 'MontXB', 0)
        label(main, 'is not met', PX, 968, a * eo(prog(t, 15.8, 16.2)), WHITE, 32, 'MontXB', 0)
        put(main, card(880, 150, fill=(24, 60, 60, 190), outline=GOOD + (220,)), XC, 1540, a * res)
        im = fit("Fall or blow  +  age or can't walk  =  X-RAY", 'MontBlack', 40, GOOD, 820); put(main, im, XC, 1515, a * res)
        label(main, 'Seaberg & Jackson, Am J Emerg Med 1994', XC, 1572, a * res, SUB, 28, 'MontXB', 0)

def bars(main, glow, a, t, t0):
    """grouped bars: sensitivity & specificity, Pittsburgh vs Ottawa"""
    d = ImageDraw.Draw(main); g = ImageDraw.Draw(glow)
    OTT = (120, 145, 175)
    base, hmax = 1110, 520
    groups = [('SENSITIVITY', 300, [(99, SKY), (97, OTT)]), ('SPECIFICITY', 720, [(60, SKY), (27, OTT)])]
    for gi, (nm, gx, vals) in enumerate(groups):
        for bi, (v, col) in enumerate(vals):
            tt = t0 + 0.5 * gi + 0.25 * bi
            qq = a * eo(prog(t, tt, tt + 0.35))
            if qq <= 0: continue
            p = eio(prog(t, tt + 0.1, tt + 1.0))
            x = gx - 85 + bi * 170; top = base - hmax * v / 100 * p
            d.rounded_rectangle((x - 70, top, x + 70, base), 22, fill=col + (int(240 * qq),))
            if bi == 0: g.rounded_rectangle((x - 70, top, x + 70, base), 22, fill=col + (int(60 * qq),))
            put(main, tl(f'{round(v * p)}%', 'MontBlack', 50, col if bi == 0 else ICE), x, top - 40, qq)
        label(main, nm, gx, base + 44, a * eo(prog(t, t0 + 0.5 * gi, t0 + 0.5 * gi + 0.35)), WHITE, 34, 'MontBlack', 1)
    lq = a * eo(prog(t, t0 + 1.2, t0 + 1.6))
    if lq > 0:
        d.rounded_rectangle((112, 1205, 148, 1241), 8, fill=SKY + (int(255 * lq),))
        label(main, 'PITTSBURGH', 300, 1223, lq, SKY, 32, 'MontBlack', 1)
        d.rounded_rectangle((540, 1205, 576, 1241), 8, fill=OTT + (int(255 * lq),))
        label(main, 'OTTAWA', 680, 1223, lq, ICE, 32, 'MontBlack', 1)

def s3(t, main, glow, fx):                                     # evidence: head-to-head
    a = win(t, 18.8, 26.0, 0.4, 0.45)
    if a <= 0: return
    label(main, 'PITTSBURGH VS OTTAWA', XC, 262, a * eo(prog(t, 18.9, 19.4)), WHITE, 52, 'MontBlack', 2)
    label(main, 'prospective, blinded  ·  3 EDs  ·  934 patients', XC, 338, a * eo(prog(t, 19.1, 19.6)), SKY, 32, 'MontXB', 0)
    bars(main, glow, a, t, 19.6)
    q = eo(prog(t, 21.6, 22.0))
    if q > 0:
        y = 1400
        put(main, card(880, 200, fill=(24, 60, 60, 190), outline=GOOD + (220,)), XC, y, a * q)
        im = fit('Missed fractures: 1 of 91  vs  3 of 87', 'MontBlack', 40, GOOD, 820); put(main, im, XC, y - 40, a * q)
        label(main, 'More specific, without losing sensitivity', XC, y + 30, a * q, WHITE, 32, 'MontXB', 0)
    label(main, 'Seaberg et al.  ·  Ann Emerg Med 1998', XC, 1540, a * eo(prog(t, 22.2, 22.6)), SUB, 28, 'MontXB', 0)
    fq = a * eo(prog(t, 22.6, 23.0))
    label(main, 'First study (1994): 133 patients', XC, 1610, fq, ICE, 30, 'MontXB', 0)
    label(main, 'sensitivity 100%  ·  specificity 79%', XC, 1655, fq, ICE, 30, 'MontXB', 0)

def s4(t, main, glow, fx):                                     # why not skip it: overlooked plateau fractures
    a = win(t, 25.8, 32.6, 0.4, 0.45)
    if a <= 0: return
    label(main, 'SKIPPED THE X-RAY?', XC, 262, a * eo(prog(t, 25.9, 26.4)), WHITE, 52, 'MontBlack', 2)
    label(main, '137 overlooked tibial plateau fractures', XC, 338, a * eo(prog(t, 26.1, 26.6)), SKY, 34, 'MontXB', 0)
    gauge(main, glow, 540, a, 26.5, t, 'Rule said: X-ray', 63, WARN, 'of the 79 patients with no X-ray met the rule', '50 of 79')
    gauge(main, glow, 800, a, 27.3, t, 'Visible or suspected later', 84, WARN, 'of 53 fractures missed on the first films', '84%')
    gauge(main, glow, 1060, a, 28.1, t, 'Position got worse', 53, WARN, 'by the time of diagnosis', '53%')
    gauge(main, glow, 1320, a, 28.9, t, 'Disability compensation', 36, WARN, 'significant compensation granted', '36%')
    label(main, 'Kiel et al.  ·  BMC Musculoskelet Disord 2018', XC, 1530, a * eo(prog(t, 29.6, 30.1)), SUB, 28, 'MontXB', 0)
    label(main, 'Danish patient compensation register  ·  18 years', XC, 1580, a * eo(prog(t, 29.6, 30.1)), SUB, 28, 'MontXB', 0)

TIPS = [('Doctors agree on it more', 'KAPPA 0.71 VS 0.51 FOR OTTAWA', 'Cheung et al. Am J Emerg Med 2013'),
        ('It cuts X-rays in practice', 'KNEE X-RAY: 72% TO 24% OF PATIENTS', 'El Ashry et al. Ortop Traumatol Rehabil 2016'),
        ('Normal film, still suspicious?', 'PLATEAU: OBLIQUE VIEWS, CT OR MRI', 'Kiel et al. BMC Musculoskelet Disord 2018')]
def s5(t, main, glow, fx):
    a = win(t, 32.4, 39.2, 0.4, 0.4)
    if a <= 0: return
    label(main, 'TIPS  &  TRICKS', XC, 300, a * eo(prog(t, 32.5, 33.0)), SKY, 56, 'MontBlack', 6)
    for i, (h_, sub, ref) in enumerate(TIPS):
        t0 = 33.0 + 1.6 * i; q = eo(prog(t, t0, t0 + 0.5))
        if q <= 0: continue
        y = 640 + i * 350 + 30 * (1 - q)
        put(main, card(880, 280), XC, y, a * q)
        nm = tl(f'0{i + 1}', 'MontBlack', 64, SKY); put(main, nm, 905 - nm.width / 2 + 20, y - 70, a * q)
        lab = fit(h_, 'MontBlack', 42, WHITE, 690); put(main, lab, 125 + lab.width / 2, y - 52, a * q)
        lab = fit(sub, 'MontXB', 30, ICE, 760, track=0); put(main, lab, 125 + lab.width / 2, y + 22, a * q)
        lab = fit(ref, 'MontXB', 28, SKY, 790, track=1); put(main, lab, 125 + lab.width / 2, y + 82, a * q)

def s6(t, main, glow, fx):                                     # takeaway + references
    a = win(t, 39.0, 45.4, 0.4, 0.45)
    if a <= 0: return
    label(main, 'REMEMBER', XC, 330, a * eo(prog(t, 39.1, 39.6)), SKY, 48, 'MontBlack', 14)
    p = R.eback(prog(t, 39.3, 39.9))
    big = fit('FALL OR BLOW', 'MontBlack', 100, WHITE, 880)
    put(glow, big, XC, 450, a * 0.35 * clamp(p), clamp(p, 0, 1.2)); put(main, big, XC, 450, a * clamp(p), clamp(p, 0, 1.2))
    label(main, 'PLUS', XC, 545, a * eo(prog(t, 39.7, 40.1)), SKY, 36, 'MontBlack', 4)
    label(main, 'age under 12 or over 50, or unable to walk', XC, 610, a * eo(prog(t, 39.9, 40.3)), WHITE, 34, 'MontBlack', 0)
    label(main, '= X-RAY THE KNEE', XC, 690, a * eo(prog(t, 40.1, 40.5)), GOOD, 46, 'MontBlack', 2)
    q = eo(prog(t, 40.6, 41.2))
    refs = ['Seaberg DC, Jackson R. Am J Emerg Med 1994;12:541–3', 'Seaberg DC, et al. Ann Emerg Med 1998;32:8–13',
            'Cheung TC, et al. Am J Emerg Med 2013;31:641–5', 'El Ashry SR, et al. Ortop Traumatol Rehabil 2016;18:470–5',
            'Kiel CM, et al. BMC Musculoskelet Disord 2018;19:244']
    put(main, card(880, 440, fill=(24, 44, 70, 160), outline=SKY + (80,)), XC, 1010, a * q)
    for i, r_ in enumerate(refs):
        put(main, fit(r_, 'MontXB', 28, ICE if i % 2 == 0 else SUB, 820), XC, 870 + i * 70, a * q)
    label(main, 'Save it  ·  Share it with a colleague', XC, 1340, a * eo(prog(t, 41.2, 41.8)), WHITE, 38, 'MontXB', 1)

SCENES = [s1, s2, s3, s4, s5, s6]
if __name__ == '__main__':
    main_cli(TL, SCENES, hook_end=2.8, resume=3.4)
