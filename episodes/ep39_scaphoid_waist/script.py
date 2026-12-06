"""Orthojets EP39 - CLASSIFIED #10 - Scaphoid waist fracture: cast or screw? (the 2 mm line)
Sources (verified on PubMed abstracts / metadata, 2026-12-06; PubMed is the only verification source):
  Dias JJ, Brealey SD, Fairhurst C, et al. Surgery versus cast immobilisation for adults with a bicortical fracture of
    the scaphoid waist (SWIFFT): a pragmatic, multicentre, open-label, randomised superiority trial. Lancet
    2020;396(10248):390-401. PMID 32771106, doi 10.1016/S0140-6736(20)30931-4.
    Scaphoid fractures = 90% of carpal fractures, predominantly young men. Adults (16+) with a clear bicortical scaphoid
    waist fracture displaced by 2 mm or less, 31 hospitals in England and Wales. Randomisation stratified by displacement
    (step or gap) of 1-2 mm inclusive on any radiographic view. Surgery (early fixation) vs below-elbow cast with immediate
    fixation if non-union is confirmed. 439 randomised (219 surgery, 220 cast); mean age 33; 363 (83%) men.
    PRWE at 52 weeks: surgery 11.9 vs cast 14.0, adjusted mean difference -2.1 (95% CI -5.8 to 1.6), p = 0.27: no
    significant difference. Potentially serious complication from surgery: 31 (14%) of 219 surgery vs 3 (1%) of 220 cast.
    Cast-related complications: 5 (2%) surgery vs 40 (18%) cast. Interpretation: waist fractures displaced 2 mm or less
    should have initial cast immobilisation; suspected non-unions confirmed and immediately fixed.
  Hinde S, Richardson G, Fairhurst C, et al. Cost-effectiveness of surgery versus cast immobilization for adults with a
    bicortical fracture of the scaphoid waist: an economic evaluation of the SWIFFT trial. Bone Joint J
    2021;103-B(7):1277-1283. PMID 34192942, doi 10.1302/0301-620X.103B7.BJJ-2020-2322.R2.
    Early surgery cost the NHS 1,295 GBP more per patient (p under 0.001); +0.0158 QALY (not significant);
    81,962 GBP per QALY; probability of early surgery being cost-effective only 5.6%.
  Singh HP, Taub N, Dias JJ. Management of displaced fractures of the waist of the scaphoid: meta-analyses of
    comparative studies. Injury 2012;43(6):933-9. PMID 22424701, doi 10.1016/j.injury.2012.02.012.
    Displacement = gap or step of more than 1 mm. Non-operative: 7 studies, 1401 scaphoids, 93% healed in a cast;
    207 (15%) displaced; nonunion in 18% (37/207) of displaced fractures treated in a cast; pooled RR of nonunion 4.4
    (95% CI 2.3-8.7) displaced vs undisplaced. Operative: 157 displaced fractures fixed, only 2 did not heal; odds of
    nonunion 17 times higher with plaster than surgery. Observational studies only (no RCT of displaced fractures).
  Herbert TJ, Fisher WE (J Bone Joint Surg Br 1984, PMID 6693468) proposed a classification, but its types are not in
    the PubMed abstract, so the episode classifies by DISPLACEMENT only (undisplaced / 1-2 mm / over 2 mm) as SWIFFT did.
  Diagram: right wrist, PA view (thumb side on the viewer's left), geometry from EP07. Scaphoid oblique from the proximal
  pole (next to the lunate, over the radius) to the distal pole (next to trapezium/trapezoid); waist fracture across the
  middle. Zoom: ~7.5 px per mm in the wrist canvas; zoom x4 -> 30 px per mm. Gap = distal fragment moved along the
  normal of the fracture line, step = moved along it. Schematic, labelled.
"""
import os, sys, math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageChops
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'kit'))
from ep_common import *

TL = Timeline(50.0, [(9.8, 1.4), (13.4, 0.8), (15.6, 0.8), (18.6, 1.2), (26.2, 1.4), (34.2, 1.4), (42.4, 1.6),
                     (48.8, 0.8)])
XC = 510
XRAY = (170, 210, 242)

def catmull(pts, n=10, closed=True):
    P = pts + pts[:3] if closed else [pts[0]] + pts + [pts[-1], pts[-1]]
    rng_ = range(len(pts)) if closed else range(len(pts) - 1)
    out = []
    for i in rng_:
        if closed: p0, p1, p2, p3 = pts[i - 1], P[i], P[i + 1], P[i + 2]
        else: p0, p1, p2, p3 = P[i], P[i + 1], P[i + 2], P[i + 3]
        for k in range(n):
            t = k / n; t2, t3 = t * t, t ** 3
            out.append(tuple(0.5 * (2 * p1[j] + (-p0[j] + p2[j]) * t + (2 * p0[j] - 5 * p1[j] + 4 * p2[j] - p3[j]) * t2 +
                                    (-p0[j] + 3 * p1[j] - 3 * p2[j] + p3[j]) * t3) for j in range(2)))
    if not closed: out.append(pts[-1])
    return out

# ------------------------------------------------------------------ wrist PA (local canvas DW x DH, from EP07)
DW, DH = 760, 1060
def tube(c0, c1, w0, w1, wm, head=1.0):
    x0, y0 = c0; x1, y1 = c1; L = math.hypot(x1 - x0, y1 - y0); ux, uy = (x1 - x0) / L, (y1 - y0) / L; nx, ny = -uy, ux
    prof = [(0.0, w0), (0.12, w0 * 0.92), (0.35, wm), (0.7, wm * 1.02), (0.9, w1 * 0.95), (1.0, w1 * 0.7)]
    left = [(x0 + ux * L * s + nx * w / 2, y0 + uy * L * s + ny * w / 2) for s, w in prof]
    right = [(x0 + ux * L * s - nx * w / 2, y0 + uy * L * s - ny * w / 2) for s, w in prof]
    tip = (x1 + ux * w1 * 0.18 * head, y1 + uy * w1 * 0.18 * head)
    return left + [tip] + right[::-1]

RADIUS = [(178, 652), (210, 672), (262, 690), (330, 702), (400, 710), (456, 716), (472, 744), (462, 792), (446, 862),
          (440, 1060), (290, 1060), (278, 900), (240, 800), (198, 724)]
ULNA = [(490, 748), (512, 730), (560, 724), (590, 712), (604, 682), (622, 704), (628, 760), (612, 830), (598, 1060),
        (502, 1060), (494, 860), (484, 792)]
SCAPHOID = [(362, 655), (352, 684), (318, 694), (278, 678), (245, 640), (216, 596), (198, 552), (204, 523), (228, 509),
            (256, 518), (274, 544), (290, 577), (318, 610), (346, 630)]
LUNATE = [(375, 625), (400, 602), (440, 598), (470, 615), (468, 660), (452, 702), (410, 706), (374, 692), (364, 662)]
TRIQ = [(482, 612), (520, 588), (560, 592), (578, 626), (552, 664), (506, 680), (480, 656)]
TRAPEZIUM = [(150, 455), (180, 425), (228, 428), (250, 462), (238, 494), (200, 503), (162, 490)]
TRAPEZOID = [(258, 455), (280, 428), (318, 430), (330, 465), (318, 500), (276, 504), (260, 485)]
CAPITATE = [(337, 440), (352, 405), (400, 398), (430, 420), (432, 480), (428, 540), (410, 586), (376, 594), (346, 574),
            (332, 530), (340, 490)]
HAMATE = [(442, 425), (482, 415), (530, 440), (560, 490), (555, 558), (520, 584), (476, 588), (442, 560), (438, 490)]
MC = [tube((178, 418), (92, 222), 50, 44, 30), tube((76, 196), (50, 118), 40, 32, 26),
      tube((290, 420), (268, 60), 50, 44, 30), tube((386, 396), (392, 30), 54, 46, 32),
      tube((488, 414), (504, 70), 48, 42, 28), tube((560, 444), (618, 136), 46, 40, 27)]
F0, F1 = (226, 645), (300, 559)                 # waist fracture line (crosses the whole waist)
PROX_POLE, DIST_POLE, WAIST = (345, 662), (212, 530), (262, 602)
FU = ((F1[0] - F0[0]) / math.hypot(F1[0] - F0[0], F1[1] - F0[1]), (F1[1] - F0[1]) / math.hypot(F1[0] - F0[0], F1[1] - F0[1]))
FN = (-FU[1], FU[0])                            # normal of the fracture line
if (DIST_POLE[0] - WAIST[0]) * FN[0] + (DIST_POLE[1] - WAIST[1]) * FN[1] < 0: FN = (-FN[0], -FN[1])   # -> distal side

def poly_mask(pts, w, h, smooth=True, scale=1.0, off=(0, 0), SS=3):
    big = Image.new('L', (w * SS, h * SS)); d = ImageDraw.Draw(big)
    pp = catmull(pts, 8) if smooth else pts
    d.polygon([((x * scale + off[0]) * SS, (y * scale + off[1]) * SS) for x, y in pp], fill=255)
    return big.resize((w, h), Image.LANCZOS)

def build_wrist():
    parts = [RADIUS, ULNA, LUNATE, TRIQ, TRAPEZIUM, TRAPEZOID, CAPITATE, HAMATE]
    masks = [poly_mask(p, DW, DH) for p in parts]
    mcm = poly_mask(MC[0], DW, DH, False)
    for p in MC[1:]: mcm = ImageChops.lighter(mcm, poly_mask(p, DW, DH, False))
    masks.append(mcm)
    sc = poly_mask(SCAPHOID, DW, DH)
    union = sc
    for m in masks: union = ImageChops.lighter(union, m)
    st = union.filter(ImageFilter.MaxFilter(41)).filter(ImageFilter.GaussianBlur(22))
    lay = Image.new('RGBA', (DW, DH))
    lay.alpha_composite(volume(st.point(lambda v: min(255, int(v * 1.6))), (64, 98, 140), alpha=0.45, r=18, relief=0.6))
    for i, m in enumerate(masks): lay.alpha_composite(bone_xray(m, XRAY, alpha=0.9, seed=3 + i))
    pm = Image.new('L', (DW, DH)); ImageDraw.Draw(pm).ellipse((516, 586, 580, 646), fill=255)
    lay.alpha_composite(bone_xray(pm, XRAY, alpha=0.45, seed=40))
    yy = np.arange(DH)[:, None] * np.ones((1, DW))
    f = np.clip(yy / 130.0, 0, 1) * np.clip((DH - yy) / 160.0, 0, 1)
    lay.putalpha(Image.fromarray((np.asarray(lay.getchannel('A'), np.float32) * f).astype(np.uint8)))
    scaph = bone_xray(sc, XRAY, alpha=1.0, seed=77)
    glow = Image.new('RGBA', (DW, DH), SKY + (0,)); glow.putalpha(sc.filter(ImageFilter.GaussianBlur(5)).point(lambda v: int(v * 0.6)))
    pad = 40
    def shadowed(im):
        big = Image.new('RGBA', (DW + 2 * pad, DH + 2 * pad)); big.alpha_composite(im, (pad, pad))
        return drop_shadow(big, dx=10, dy=16, blur=14, opacity=0.55).crop((pad, pad, pad + DW, pad + DH))
    return shadowed(lay), scaph, glow

WRIST, SCAPH, SCGLOW = build_wrist()

_dc = {}
def wrist_img(s, hl):
    key = (round(s, 3), round(hl, 2))
    if key not in _dc:
        im = WRIST.copy(); im.alpha_composite(SCAPH)
        if hl > 0:
            g = SCGLOW.copy(); g.putalpha(g.getchannel('A').point(lambda v: int(v * hl))); im.alpha_composite(g)
        _dc[key] = im.resize((int(DW * s), int(DH * s)), Image.LANCZOS) if abs(s - 1) > 1e-3 else im
        if len(_dc) > 50: _dc.clear()
    return _dc[key]

def wp(q, cx, cy, s): return cx - DW * s / 2 + q[0] * s, cy - DH * s / 2 + q[1] * s

def wrist(main, glow, t, cx, cy, s, a, hl=0.0, frac_a=0.0):
    if a <= 0: return
    put(main, wrist_img(s, hl), cx, cy, a)
    if frac_a > 0:
        seg(main, glow, wp(F0, cx, cy, s), wp(F1, cx, cy, s), WARN, a * frac_a * (0.8 + 0.2 * math.sin(t * 6)), max(4, int(6 * s)))

# ------------------------------------------------------------------ zoomed scaphoid, split at the waist
Z = 4.0
ZX0, ZY0 = 180, 495                              # wrist-canvas origin of the zoom box
ZW, ZH = int(210 * Z), int(220 * Z)
PX_MM = 7.5 * Z                                  # 30 px per mm in the zoom
def zpt(p): return ((p[0] - ZX0) * Z, (p[1] - ZY0) * Z)

def build_zoom():
    full = poly_mask(SCAPHOID, ZW, ZH, scale=Z, off=(-ZX0 * Z, -ZY0 * Z), SS=2)
    a, b = zpt(F0), zpt(F1)
    ex = 2000
    big = (a[0] - FU[0] * ex, a[1] - FU[1] * ex), (b[0] + FU[0] * ex, b[1] + FU[1] * ex)
    half = Image.new('L', (ZW * 2, ZH * 2)); d = ImageDraw.Draw(half)
    poly = [big[0], big[1], (big[1][0] + FN[0] * ex, big[1][1] + FN[1] * ex), (big[0][0] + FN[0] * ex, big[0][1] + FN[1] * ex)]
    d.polygon([(x * 2, y * 2) for x, y in poly], fill=255)
    half = half.resize((ZW, ZH), Image.LANCZOS)
    dist = ImageChops.multiply(full, half)
    prox = ImageChops.subtract(full, dist)
    # keep a hairline crack so the undisplaced fracture is still visible
    crack = Image.new('L', (ZW * 2, ZH * 2)); ImageDraw.Draw(crack).line([(a[0] * 2, a[1] * 2), (b[0] * 2, b[1] * 2)], fill=255, width=6)
    crack = crack.resize((ZW, ZH), Image.LANCZOS)
    prox = ImageChops.subtract(prox, crack); dist = ImageChops.subtract(dist, crack)
    ZC = (128, 168, 212)
    return bone_xray(prox, ZC, 1.0, cortex=16, seed=11), bone_xray(dist, ZC, 1.0, cortex=16, seed=12)
ZPROX, ZDIST = build_zoom()

def zoom(main, glow, cx, cy, a, gap_mm, step_mm, sc=1.0, screw=0.0):
    """draw the zoomed scaphoid centred at (cx, cy); the distal fragment is displaced by gap (normal) + step (along)."""
    if a <= 0: return None
    dx = (FN[0] * gap_mm + FU[0] * step_mm) * PX_MM
    dy = (FN[1] * gap_mm + FU[1] * step_mm) * PX_MM
    W2, H2 = ZW + 160, ZH + 160
    lay = Image.new('RGBA', (W2, H2))
    lay.alpha_composite(ZPROX, (80, 80))
    lay.alpha_composite(ZDIST, (80 + int(round(dx)), 80 + int(round(dy))))
    if screw > 0:
        d = ImageDraw.Draw(lay)
        p0 = zpt((228, 532)); p1 = zpt((340, 656))
        p0 = (p0[0] + 80 + dx, p0[1] + 80 + dy); p1 = (p1[0] + 80, p1[1] + 80)
        L = math.hypot(p1[0] - p0[0], p1[1] - p0[1]); ux, uy = (p1[0] - p0[0]) / L, (p1[1] - p0[1]) / L
        e = p0[0] + ux * L * screw, p0[1] + uy * L * screw
        d.line([p0, e], fill=(70, 84, 110, 255), width=38)
        d.line([p0, e], fill=(225, 232, 245, 255), width=12)
        for k in range(1, int(L * screw / 26)):
            if 0.28 < k * 26 / L < 0.72: continue                   # headless compression screw: threads at both ends
            c = (p0[0] + ux * k * 26, p0[1] + uy * k * 26)
            d.line([(c[0] - uy * 19, c[1] + ux * 19), (c[0] + uy * 19 + ux * 8, c[1] - ux * 19 + uy * 8)], fill=(40, 52, 76, 255), width=6)
    lay = drop_shadow(lay, dx=10, dy=16, blur=14, opacity=0.55)
    if sc != 1.0: lay = lay.resize((int(W2 * sc), int(H2 * sc)), Image.LANCZOS)
    put(main, lay, cx, cy, a)
    def P(q, moved=False):
        x, y = zpt(q); x += dx if moved else 0; y += dy if moved else 0
        return cx + (x + 80 - W2 / 2) * sc, cy + (y + 80 - H2 / 2) * sc
    return P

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

def seg(main, glow, p0, p1, col, a, w=5, grow=1.0):
    if a <= 0: return
    p1 = (p0[0] + (p1[0] - p0[0]) * grow, p0[1] + (p1[1] - p0[1]) * grow)
    lay = aa_image(W, H); ImageDraw.Draw(lay).line([p0, p1], fill=col + (int(245 * a),), width=w)
    ImageDraw.Draw(glow).line([p0, p1], fill=col + (int(110 * a),), width=w * 3)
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

def caliper(main, glow, p0, p1, col, a, txt, side=1):
    """measurement bracket between two points with a label"""
    if a <= 0: return
    lay = aa_image(W, H); d = ImageDraw.Draw(lay)
    ux, uy = p1[0] - p0[0], p1[1] - p0[1]; L = max(1e-3, math.hypot(ux, uy)); nx, ny = -uy / L * side, ux / L * side
    for p in (p0, p1): d.line([p, (p[0] + nx * 40, p[1] + ny * 40)], fill=col + (int(255 * a),), width=4)
    q0, q1 = (p0[0] + nx * 30, p0[1] + ny * 30), (p1[0] + nx * 30, p1[1] + ny * 30)
    d.line([q0, q1], fill=col + (int(255 * a),), width=5)
    main.alpha_composite(lay)
    m = ((q0[0] + q1[0]) / 2 + nx * 70, (q0[1] + q1[1]) / 2 + ny * 70)
    put(main, pill(txt, 'MontBlack', 34, NAVY, col + (255,), padx=18, h=56), m[0], m[1], a)

# ------------------------------------------------------------------ scenes
def s1(t, main, glow, fx):                                     # HOOK / cover
    a = win(t, 0, 3.4, 0.0, 0.4)
    if a <= 0: return
    put(main, pill('CLASSIFIED  #10', 'MontXB', 34, NAVY, SKY + (255,), h=70), W / 2, 400, a * eo(prog(t, 0.0, 0.3)))
    q = eo(prog(t, 0.0, 0.25))
    put(main, fit('Scaphoid waist fracture:', 'MontXB', 50, ICE, 900), W / 2, 492, a * q)
    p = R.eback(prog(t, 0.05, 0.5))
    k1 = fit('CAST OR SCREW?', 'MontBlack', 124, WHITE, 900)
    put(glow, k1, W / 2, 620, a * 0.3 * clamp(p), clamp(p, 0, 1.2)); put(main, k1, W / 2, 620, a * clamp(p), clamp(p, 0, 1.2))
    fx['flash'] += 0.2 * math.exp(-((t - 0.45) / 0.08) ** 2)
    q2 = eo(prog(t, 0.5, 1.0))
    put(main, pill('2 MM DECIDES', 'MontBlack', 40, NAVY, GOOD + (255,), h=78), W / 2, 760 + 20 * (1 - q2), a * q2)
    hq = eo(prog(t, 0.0, 0.3))
    P = zoom(main, glow, 560, 1170, a * hq, 2.0 * eio(prog(t, 0.3, 1.2)), 0.6 * eio(prog(t, 0.3, 1.2)), sc=0.62)
    if P:
        caliper(main, glow, P(WAIST), P(WAIST, True), WARN, a * eo(prog(t, 1.0, 1.4)), 'GAP', side=-1)

def s2(t, main, glow, fx):                                     # anatomy: find the waist
    a = win(t, 3.3, 11.2, 0.35, 0.4)
    if a <= 0: return
    p = eo(prog(t, 3.4, 3.9))
    put(main, fit('FIND THE WAIST', 'MontBlack', 70, WHITE, 900, track=3), W / 2, 250, a * p, 1, 10 * (1 - p))
    label(main, 'right wrist  ·  PA view  ·  thumb side left', W / 2, 325, a * eo(prog(t, 3.6, 4.1)), SKY, 32, 'MontXB', 0)
    cx, cy, s = 410, 880, 0.86
    hl = eo(prog(t, 5.0, 5.6))
    wrist(main, glow, t, cx, cy + 20 * (1 - eo(prog(t, 3.6, 4.3))), s, a * eo(prog(t, 3.6, 4.3)), hl, eo(prog(t, 6.6, 7.1)))
    P = lambda q: wp(q, cx, cy, s)
    pointer(main, a * eo(prog(t, 4.4, 4.9)), P((300, 900)), 200, 1330, 'RADIUS', ICE, 30)
    pointer(main, a * eo(prog(t, 4.7, 5.2)), P((420, 650)), 800, 1000, 'LUNATE', ICE, 30)
    pointer(main, a * eo(prog(t, 5.2, 5.7)), P((230, 600)), 160, 960, 'SCAPHOID', SKY, 32)
    pointer(main, a * eo(prog(t, 5.8, 6.3)), P(DIST_POLE), 800, 470, 'DISTAL POLE', ICE, 28)
    pointer(main, a * eo(prog(t, 6.1, 6.6)), P(PROX_POLE), 805, 1120, 'PROXIMAL POLE', ICE, 28)
    pointer(main, a * eo(prog(t, 6.8, 7.3)), P((250, 618)), 165, 1180, 'FRACTURE', WARN, 32)
    q = eo(prog(t, 7.6, 8.1))
    if q > 0:
        y = 1500 + 20 * (1 - q)
        put(main, card(880, 190, outline=SKY + (140,)), XC, y, a * q)
        label(main, '90% OF CARPAL FRACTURES', XC, y - 36, a * q, WHITE, 42, 'MontBlack', 1)
        label(main, 'mostly young men  ·  SWIFFT: mean age 33, 83% men', XC, y + 36, a * q, SUB, 30, 'MontXB', 0)

STATES = [(0.0, 0.0, 'UNDISPLACED', '0 MM', GOOD), (1.5, 0.0, 'SWIFFT: CAST', '1–2 MM', GOOD),
          (3.0, 1.2, 'DISPLACED', 'OVER 2 MM', WARN)]
def s3(t, main, glow, fx):                                     # classify by displacement, type by type
    a = win(t, 11.0, 19.8, 0.35, 0.4)
    if a <= 0: return
    p = eo(prog(t, 11.1, 11.6))
    put(main, fit('CLASSIFY BY DISPLACEMENT', 'MontBlack', 60, WHITE, 900, track=2), W / 2, 250, a * p, 1, 10 * (1 - p))
    label(main, 'step or gap  ·  on any view', W / 2, 322, a * eo(prog(t, 11.3, 11.8)), SKY, 34, 'MontXB', 0)
    T = [11.6, 13.6, 15.8]
    k = 0 if t < T[1] else (1 if t < T[2] else 2)
    g0, s0 = (STATES[k - 1][0], STATES[k - 1][1]) if k else (0.0, 0.0)
    m = eio(prog(t, T[k], T[k] + 0.7))
    gap, stp = g0 + (STATES[k][0] - g0) * m, s0 + (STATES[k][1] - s0) * m
    P = zoom(main, glow, 500, 790, a * eo(prog(t, 11.4, 12.0)), gap, stp, sc=0.78)
    if P:
        pointer(main, a * eo(prog(t, 12.0, 12.4)), P((330, 650)), 820, 1050, 'PROXIMAL', ICE, 30)
        pointer(main, a * eo(prog(t, 12.2, 12.6)), P((222, 540), True), 790, 470, 'DISTAL', ICE, 30)
        col = STATES[k][4]
        if k > 0: caliper(main, glow, P(WAIST), P(WAIST, True), col, a * eo(prog(t, T[k] + 0.5, T[k] + 0.9)), STATES[k][3], side=-1)
        else: pointer(main, a * eo(prog(t, 12.4, 12.8)), P((262, 604)), 230, 1080, 'HAIRLINE', GOOD, 32)
    for i, (_, _, nm, mm, col) in enumerate(STATES):
        q = eo(prog(t, T[i] + 0.2, T[i] + 0.6))
        if q <= 0: continue
        x = 215 + i * 295; y = 1300
        act = 1.0 if i == k else 0.55
        put(main, card(270, 170, outline=col + (int(220 * act),)), x, y, a * q)
        put(main, fit(mm, 'MontBlack', 38, col, 230), x, y - 34, a * q * act)
        put(main, fit(nm, 'MontBlack', 30, WHITE, 240), x, y + 34, a * q * act)
    q = eo(prog(t, 16.8, 17.3))
    if q > 0:
        y = 1550 + 20 * (1 - q)
        put(main, card(880, 190, outline=WARN + (160,)), XC, y, a * q)
        label(main, 'DISPLACED, IN A CAST: 18% NONUNION', XC, y - 36, a * q, WHITE, 38, 'MontBlack', 0)
        put(main, fit('gap or step over 1 mm  ·  37 of 207  ·  RR 4.4', 'MontXB', 30, SUB, 840), XC, y + 36, a * q)

def s4(t, main, glow, fx):                                     # SWIFFT design + primary outcome
    a = win(t, 19.6, 28.4, 0.35, 0.4)
    if a <= 0: return
    label(main, 'THE RCT  ·  SWIFFT', W / 2, 255, a * eo(prog(t, 19.7, 20.2)), WHITE, 66, 'MontBlack', 2)
    label(main, '439 adults  ·  31 hospitals  ·  waist, 2 mm or less', W / 2, 335, a * eo(prog(t, 19.9, 20.4)), SKY, 32, 'MontXB', 0)
    for i, (nm, sub1, sub2, col) in enumerate([('SURGERY', 'early surgical', 'fixation', SKY),
                                               ('CAST', 'below-elbow cast,', 'fix if nonunion', GOOD)]):
        q = eo(prog(t, 20.4 + 0.5 * i, 20.9 + 0.5 * i))
        if q <= 0: continue
        x = 290 + i * 440; y = 640 + 20 * (1 - q)
        put(main, card(410, 420, outline=col + (170,)), x, y, a * q)
        label(main, nm, x, y - 160, a * q, col, 40, 'MontBlack', 2)
        zoom(main, glow, x, y - 15, a * q, 0.0, 0.0, sc=0.26, screw=eo(prog(t, 21.0, 21.8)) if i == 0 else 0.0)
        if i == 1:
            lay = aa_image(W, H); d = ImageDraw.Draw(lay)
            d.rounded_rectangle((x - 150, y - 120, x + 150, y + 95), 40, outline=ICE + (int(160 * a * q),), width=8)
            main.alpha_composite(lay)
        label(main, sub1, x, y + 125, a * q, ICE, 30, 'MontXB', 0)
        label(main, sub2, x, y + 165, a * q, ICE, 30, 'MontXB', 0)
    q = eo(prog(t, 22.6, 23.1))
    if q > 0:
        yc = 1180 + 20 * (1 - q)
        put(main, card(880, 330, outline=SKY + (140,)), XC, yc, a * q)
        label(main, 'PRWE AT 52 WEEKS', XC, yc - 120, a * q, WHITE, 40, 'MontBlack', 1)
        label(main, 'lower = better wrist', XC, yc - 72, a * q, SUB, 28, 'MontXB', 0)
        for j, (nm, v, col) in enumerate([('SURGERY', 11.9, SKY), ('CAST', 14.0, GOOD)]):
            g = eio(prog(t, 22.8 + 0.3 * j, 23.5 + 0.3 * j)); yy = yc + 5 + j * 90
            label(main, nm, 205, yy, a * q, ICE, 30, 'MontBlack', 0)
            bar(main, glow, 320, yy - 26, 320 + 410 * v / 14.0 * g, yy + 26, col, a * q)
            if g > 0.05: label(main, f'{v * g:.1f}', 840, yy, a * q, col, 46, 'MontBlack', 0)
    pk = R.eback(prog(t, 24.6, 25.1))
    if pk > 0:
        big = fit('NO SIGNIFICANT DIFFERENCE', 'MontBlack', 64, WHITE, 900)
        put(glow, big, XC, 1440, a * 0.3 * clamp(pk), clamp(pk, 0, 1.2)); put(main, big, XC, 1440, a * clamp(pk), clamp(pk, 0, 1.2))
        label(main, '−2.1 points  ·  95% CI −5.8 to 1.6  ·  p = 0.27', XC, 1515, a * eo(prog(t, 24.9, 25.4)), ICE, 30, 'MontXB', 0)
    label(main, 'Dias et al.  ·  Lancet 2020', XC, 1615, a * eo(prog(t, 20.6, 21.0)), SUB, 30, 'MontXB', 0)

def s5(t, main, glow, fx):                                     # the price of each arm
    a = win(t, 28.2, 36.6, 0.35, 0.4)
    if a <= 0: return
    label(main, 'THE PRICE OF EACH ARM', W / 2, 255, a * eo(prog(t, 28.3, 28.8)), WHITE, 56, 'MontBlack', 2)
    label(main, 'SWIFFT complications  ·  1 year', W / 2, 335, a * eo(prog(t, 28.5, 29.0)), SKY, 32, 'MontXB', 0)
    blocks = [('POTENTIALLY SERIOUS SURGICAL COMPLICATION', 29.0, [('SURGERY', 14, '31 / 219', WARN), ('CAST', 1, '3 / 220', GOOD)]),
              ('CAST-RELATED COMPLICATION', 30.8, [('SURGERY', 2, '5 / 219', GOOD), ('CAST', 18, '40 / 220', WARN)])]
    for b, (ttl, t0, rows) in enumerate(blocks):
        q = eo(prog(t, t0, t0 + 0.5))
        if q <= 0: continue
        yc = 590 + b * 360 + 20 * (1 - q)
        put(main, card(880, 320, outline=SKY + (140,)), XC, yc, a * q)
        put(main, fit(ttl, 'MontBlack', 38, WHITE, 820), XC, yc - 105, a * q)
        for j, (nm, v, n_, col) in enumerate(rows):
            g = eio(prog(t, t0 + 0.3 + 0.3 * j, t0 + 1.0 + 0.3 * j)); yy = yc - 15 + j * 95
            label(main, nm, 205, yy, a * q, ICE, 30, 'MontBlack', 0)
            bar(main, glow, 320, yy - 26, 320 + 330 * v / 18 * g, yy + 26, col, a * q)
            if g > 0.05:
                label(main, f'{round(v * g)}%', 735, yy, a * q, col, 44, 'MontBlack', 0)
                label(main, n_, 875, yy, a * q * g, SUB, 28, 'MontXB', 0)
    q = eo(prog(t, 32.8, 33.3))
    if q > 0:
        yc = 1350 + 20 * (1 - q)
        put(main, card(880, 230, outline=GOOD + (160,)), XC, yc, a * q)
        label(main, 'SURGERY: £1,295 MORE', XC, yc - 55, a * q, WHITE, 46, 'MontBlack', 1)
        label(main, 'mean NHS cost  ·  no significant QALY gain', XC, yc + 10, a * q, SUB, 30, 'MontXB', 0)
        label(main, 'only 5.6% chance it is cost-effective', XC, yc + 62, a * q, GOOD, 32, 'MontBlack', 0)
    label(main, 'Dias et al. Lancet 2020  ·  Hinde et al. Bone Joint J 2021', XC, 1615, a * eo(prog(t, 29.2, 29.6)), SUB, 30, 'MontXB', 0)

TIPS = [('Measure step and gap', '2 MM OR LESS ON EVERY VIEW: CAST FIRST', 'SWIFFT  ·  Lancet 2020'),
        ('Cast, then confirm union', 'NONUNION CONFIRMED: FIX IT IMMEDIATELY', 'the SWIFFT strategy  ·  no 1-year PRWE difference'),
        ('Displaced is different', 'NONUNION ODDS 17x HIGHER IN A CAST', '157 fixed: 2 nonunions  ·  observational')]
def s6(t, main, glow, fx):
    a = win(t, 36.4, 43.0, 0.4, 0.4)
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
    a = win(t, 42.8, 50.0, 0.4, 0.45)
    if a <= 0: return
    label(main, 'REMEMBER', XC, 330, a * eo(prog(t, 42.9, 43.4)), SKY, 48, 'MontBlack', 14)
    p = R.eback(prog(t, 43.1, 43.7))
    big = fit('2 MM OR LESS', 'MontBlack', 120, WHITE, 880)
    put(glow, big, XC, 460, a * 0.35 * clamp(p), clamp(p, 0, 1.2)); put(main, big, XC, 460, a * clamp(p), clamp(p, 0, 1.2))
    label(main, 'cast first, fix the nonunions', XC, 570, a * eo(prog(t, 43.5, 44.0)), GOOD, 44, 'MontBlack', 0)
    put(main, fit('no significant 1-year PRWE gap, fewer surgical risks', 'MontXB', 32, ICE, 860), XC, 640, a * eo(prog(t, 43.8, 44.3)))
    q = eo(prog(t, 44.2, 44.8))
    refs = ['Dias JJ, et al. Lancet 2020;396(10248):390–401', 'Hinde S, et al. Bone Joint J 2021;103-B(7):1277–83',
            'Singh HP, et al. Injury 2012;43(6):933–9']
    put(main, card(880, 270, fill=(24, 44, 70, 160), outline=SKY + (80,)), XC, 890, a * q)
    for i, r_ in enumerate(refs):
        put(main, fit(r_, 'MontXB', 30, ICE, 820), XC, (820, 890, 960)[i], a * q)
    label(main, 'Save it  ·  Share it with a colleague', XC, 1180, a * eo(prog(t, 44.8, 45.4)), WHITE, 38, 'MontXB', 1)

SCENES = [s1, s2, s3, s4, s5, s6, s7]
if __name__ == '__main__':
    main_cli(TL, SCENES, hook_end=2.8, resume=3.4)
