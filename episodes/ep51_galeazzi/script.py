"""Orthojets EP51 - DON'T MISS #13 - Radial shaft fracture near the wrist: is the DRUJ out too? (Galeazzi, 7.5 cm)
Sources (verified on PubMed abstracts / metadata, 2026-12-19; PubMed is the only verification source):
  Rettig ME, Raskin KB. Galeazzi fracture-dislocation: a new treatment-oriented classification. J Hand Surg Am
    2001;26(2):228-35. PMID 11279568, doi 10.1053/jhsu.2001.21523.
    40 Galeazzi fracture-dislocations, ORIF of the radial shaft. Intraoperative DRUJ instability after anatomic reduction:
    wire transfixion of the DRUJ (10) or open reduction + TFCC repair (3). TYPE I = distal third, WITHIN 7.5 cm of the
    midarticular surface of the distal radius: 22, of which 12 had intraoperative DRUJ instability (55%).
    TYPE II = middle third, MORE than 7.5 cm: 18, only 1 unstable (6%).
  Korompilias AV et al. J Hand Surg Am 2011;36(5):847-52. PMID 21435802, doi 10.1016/j.jhsa.2010.12.020.
    95 Galeazzi-type injuries, ORIF. Instability after fixation in 40, treated with a temporary K-wire placed transversely
    proximal to the sigmoid notch. Instability: type I (distal third) 37 of 69, type II (middle) 2 of 17, type III
    (proximal) 1 of 9. Tested intraoperatively by manipulation after radial fixation, compared to the uninjured side.
  Tsismenakis T, Tornetta P 3rd. Injury 2016;47(7):1472-7. PMID 27138839, doi 10.1016/j.injury.2016.04.003.
    66 consecutive isolated radial shaft fractures. Proposed signs: radial shortening over 5 mm, fracture within 7.5 cm.
    7 (11%) had DRUJ instability after fixation. Previous guidelines only moderately accurate. 4 of 7 unstable cases had
    an ulnar styloid fracture (p = 0.02). Rely primarily on intraoperative assessment of the DRUJ after radial fixation.
  Ding BTK, Pillay K, Sechachalam S. J Hand Surg Eur Vol 2018;43(7):732-8. PMID 29466912, doi 10.1177/1753193418756591.
    Radial shaft fracture obliquity over 30 degrees predicts DRUJ instability (p = 0.001); the most sensitive radiological
    parameter (76%).
  Ring D, Rhim R, Carpenter C, Jupiter JB. J Hand Surg Am 2006;31(1):17-21. PMID 16443098, doi 10.1016/j.jhsa.2005.09.003.
    36 isolated radial shaft fractures; DRUJ injury = more than 5 mm ulnar-positive variance before reduction; 9 had DRUJ
    dislocation (25%). Without DRUJ injury: mobilised within 2 weeks. Isolated radial shaft fractures are more common than
    true Galeazzi fractures; do not overlook the DRUJ.
  Moore TM et al. J Bone Joint Surg Am 1985;67(7):1015-21. PMID 4030820 (no DOI in PubMed).
    Galeazzi = 6.8% of 1236 forearm fractures. Operated more than 10 days after injury: 6 of 12 lost motion, vs 3 of 24
    operated within 10 days.
  Garg R, Mudgal C. Hand Clin 2020;36(4):455-62. PMID 33040957, doi 10.1016/j.hcl.2020.07.006.
    Radial shaft fracture + DRUJ disruption; unstable injuries requiring ORIF; assess DRUJ stability intraoperatively.
  Diagram: right forearm PA, thumb side left, distal up. Carpus geometry from EP43. Scale 85 px = 1 cm (distal radius
  width about 3.4 cm). Fracture 5 cm from the radius articular surface, obliquity about 32 degrees. Schematic, labelled.
"""
import os, sys, math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageChops
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'kit'))
from ep_common import *

TL = Timeline(54.0, [(9.6, 1.2), (17.6, 1.2), (25.8, 1.2), (33.0, 1.0), (40.4, 1.0), (47.4, 1.0)])
XC = 510
XRAY = (170, 210, 242)
CM = 85.0                     # local px per cm
Y0 = 380                      # local canvas starts at y = 380 of the EP43 frame
FW, FH = 760, 1320
JOINT_Y = 712                 # radius midarticular level (EP43 frame)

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

def poly_mask(pts, smooth=True, SS=3):
    big = Image.new('L', (FW * SS, FH * SS)); d = ImageDraw.Draw(big)
    pp = catmull(pts, 8) if smooth else pts
    d.polygon([(x * SS, (y - Y0) * SS) for x, y in pp], fill=255)
    return big.resize((FW, FH), Image.LANCZOS)

def shadowed(im, pad=40):
    big = Image.new('RGBA', (im.width + 2 * pad, im.height + 2 * pad)); big.alpha_composite(im, (pad, pad))
    return drop_shadow(big, dx=10, dy=16, blur=14, opacity=0.55).crop((pad, pad, pad + im.width, pad + im.height))

def fade_ends(lay, top=150, bot=170):
    h, w = lay.height, lay.width
    yy = np.arange(h)[:, None] * np.ones((1, w))
    f = np.clip(yy / top, 0, 1) * np.clip((h - yy) / bot, 0, 1)
    lay.putalpha(Image.fromarray((np.asarray(lay.getchannel('A'), np.float32) * f).astype(np.uint8)))
    return lay

def tube(c0, c1, w0, w1, wm):
    x0, y0 = c0; x1, y1 = c1; L = math.hypot(x1 - x0, y1 - y0); ux, uy = (x1 - x0) / L, (y1 - y0) / L; nx, ny = -uy, ux
    prof = [(0.0, w0), (0.12, w0 * 0.92), (0.35, wm), (0.7, wm * 1.02), (1.0, wm)]
    left = [(x0 + ux * L * s + nx * w / 2, y0 + uy * L * s + ny * w / 2) for s, w in prof]
    right = [(x0 + ux * L * s - nx * w / 2, y0 + uy * L * s - ny * w / 2) for s, w in prof]
    return left + right[::-1]

# ---------------------------------------------------------------- geometry (EP43 frame; right forearm PA, thumb left)
RADIUS = [(178, 652), (210, 672), (262, 690), (330, 702), (400, 710), (456, 716), (472, 744), (462, 792), (446, 862),
          (430, 940), (420, 1040), (412, 1200), (408, 1400), (410, 1720), (300, 1720), (298, 1400), (292, 1200),
          (282, 1040), (262, 940), (236, 860), (206, 780), (190, 724)]
ULNA = [(490, 750), (512, 736), (560, 728), (590, 718), (604, 682), (622, 704), (628, 760), (612, 830), (600, 900),
        (594, 1100), (592, 1400), (594, 1720), (514, 1720), (514, 1400), (512, 1100), (506, 900), (494, 840), (484, 792)]
SCAPHOID = [(362, 655), (352, 684), (318, 694), (278, 678), (245, 640), (216, 596), (198, 552), (204, 523), (228, 509),
            (256, 518), (274, 544), (290, 577), (318, 610), (346, 630)]
LUNATE = [(375, 625), (400, 602), (440, 598), (470, 615), (468, 660), (452, 702), (410, 706), (374, 692), (364, 662)]
TRIQ = [(482, 612), (520, 588), (560, 592), (578, 626), (552, 664), (506, 680), (480, 656)]
TRAPEZIUM = [(150, 455), (180, 425), (228, 428), (250, 462), (238, 494), (200, 503), (162, 490)]
TRAPEZOID = [(258, 455), (280, 428), (318, 430), (330, 465), (318, 500), (276, 504), (260, 485)]
CAPITATE = [(337, 440), (352, 405), (400, 398), (430, 420), (432, 480), (428, 540), (410, 586), (376, 594), (346, 574),
            (332, 530), (340, 490)]
HAMATE = [(442, 425), (482, 415), (530, 440), (560, 490), (555, 558), (520, 584), (476, 588), (442, 560), (438, 490)]
MC = [tube((178, 418), (120, 300), 50, 44, 30), tube((290, 420), (280, 300), 50, 44, 30), tube((386, 396), (388, 300), 54, 46, 32),
      tube((488, 414), (494, 300), 48, 42, 28), tube((560, 444), (585, 300), 46, 40, 27)]
FA, FB = (288, 1165), (418, 1084)        # fracture line (ulnar end higher): 5 cm from the joint, about 32 deg oblique
FRAC_Y = (FA[1] + FB[1]) / 2
SHORT = 54                                # px shortening when displaced (about 6 mm)
WIDEN = -10                               # px radial shift of the distal fragment (DRUJ gap opens)

def yline(x): return FA[1] + (FB[1] - FA[1]) * (x - FA[0]) / (FB[0] - FA[0])

def build():
    half = Image.new('L', (FW, FH)); ImageDraw.Draw(half).polygon([(0, 0), (FW, 0), (FW, yline(FW) - Y0), (0, yline(0) - Y0)], fill=255)
    half = half.filter(ImageFilter.GaussianBlur(1))
    rad = poly_mask(RADIUS); uln = poly_mask(ULNA)
    gap = Image.new('L', (FW, FH)); ImageDraw.Draw(gap).line([(0, yline(0) - Y0), (FW, yline(FW) - Y0)], fill=255, width=7)
    gap = ImageChops.invert(gap.filter(ImageFilter.GaussianBlur(1.5)))
    rad = ImageChops.multiply(rad, gap)
    dist = ImageChops.multiply(rad, half); prox = ImageChops.multiply(rad, ImageChops.invert(half))
    carp = [poly_mask(p) for p in (SCAPHOID, LUNATE, TRIQ, TRAPEZIUM, TRAPEZOID, CAPITATE, HAMATE)]
    for p in MC: carp.append(poly_mask(p, False))
    union = ImageChops.lighter(rad, uln)
    for m in carp: union = ImageChops.lighter(union, m)
    st = union.filter(ImageFilter.MaxFilter(41)).filter(ImageFilter.GaussianBlur(22))
    soft = volume(st.point(lambda v: min(255, int(v * 1.6))), (64, 98, 140), alpha=0.45, r=18, relief=0.6)
    static = Image.new('RGBA', (FW, FH)); static.alpha_composite(soft)
    static.alpha_composite(bone_xray(prox, XRAY, alpha=0.95, seed=5))
    moving = Image.new('RGBA', (FW, FH))
    for i, m in enumerate(carp): moving.alpha_composite(bone_xray(m, XRAY, alpha=0.9, seed=11 + i))
    pm = Image.new('L', (FW, FH)); ImageDraw.Draw(pm).ellipse((516, 586 - Y0, 580, 646 - Y0), fill=255)
    moving.alpha_composite(bone_xray(pm, XRAY, alpha=0.45, seed=40))
    moving.alpha_composite(bone_xray(dist, XRAY, alpha=0.95, seed=6))
    ulna = bone_xray(uln, XRAY, alpha=0.92, seed=9)
    head = Image.new('L', (FW, FH)); ImageDraw.Draw(head).rectangle((0, 0, FW, 800 - Y0), fill=255)
    hm = ImageChops.multiply(uln, head.filter(ImageFilter.GaussianBlur(20)))
    hglow = Image.new('RGBA', (FW, FH), SKY + (0,)); hglow.putalpha(hm.filter(ImageFilter.GaussianBlur(6)).point(lambda v: int(v * 0.65)))
    return static, moving, ulna, hglow
STATIC, MOVING, ULNAL, HGLOW = build()

_c = {}
def forearm_img(d, hl, s):
    key = (round(d, 3), round(hl, 2), round(s, 3))
    if key in _c: return _c[key]
    im = STATIC.copy()
    dx, dy = WIDEN * d, SHORT * d
    im.alpha_composite(MOVING.transform(MOVING.size, Image.AFFINE, (1, 0, -dx, 0, 1, -dy), resample=Image.BICUBIC))
    U = ULNAL.copy()
    if hl > 0:
        g = HGLOW.copy(); g.putalpha(g.getchannel('A').point(lambda v: int(v * hl))); U.alpha_composite(g)
    im.alpha_composite(U)
    im = shadowed(fade_ends(im))
    if abs(s - 1) > 1e-3: im = im.resize((int(FW * s), int(FH * s)), Image.LANCZOS)
    if len(_c) > 60: _c.clear()
    _c[key] = im
    return im

class Fa:
    def __init__(self, cx, cy, s, d):
        self.cx, self.cy, self.s, self.d = cx, cy, s, d
    def P(self, q):                                   # static point (ulna, proximal radius)
        return self.cx - FW * self.s / 2 + q[0] * self.s, self.cy - FH * self.s / 2 + (q[1] - Y0) * self.s
    def M(self, q):                                   # point on the distal fragment / carpus
        return self.P((q[0] + WIDEN * self.d, q[1] + SHORT * self.d))

def forearm(main, cx, cy, s, a, d=0.0, hl=0.0):
    if a > 0: put(main, forearm_img(d, hl, s), cx, cy, a)
    return Fa(cx, cy, s, d)

# ---------------------------------------------------------------- helpers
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

def fixed_pill(text, size, fg, bg, w, h):
    t = tl(text, 'MontBlack', size, fg, track=4)
    im = Image.new('RGBA', (w * 3, h * 3)); ImageDraw.Draw(im).rounded_rectangle((0, 0, w * 3 - 1, h * 3 - 1), h * 3 / 2, fill=bg + (255,))
    im = im.resize((w, h), Image.LANCZOS); im.alpha_composite(t, (int(w / 2 - t.width / 2), int(h / 2 - t.height / 2)))
    return im

def seg(main, glow, p0, p1, col, a, w=5, grow=1.0):
    if a <= 0: return
    p1 = (p0[0] + (p1[0] - p0[0]) * grow, p0[1] + (p1[1] - p0[1]) * grow)
    lay = aa_image(W, H); ImageDraw.Draw(lay).line([p0, p1], fill=col + (int(245 * a),), width=w)
    ImageDraw.Draw(glow).line([p0, p1], fill=col + (int(110 * a),), width=w * 3)
    main.alpha_composite(lay)

def dashed(main, glow, p0, p1, col, a, w=4, dash=18, gap=12):
    if a <= 0: return
    L = math.hypot(p1[0] - p0[0], p1[1] - p0[1]); ux, uy = (p1[0] - p0[0]) / L, (p1[1] - p0[1]) / L
    lay = aa_image(W, H); d = ImageDraw.Draw(lay); gd = ImageDraw.Draw(glow); s_ = 0.0
    while s_ < L:
        e = min(L, s_ + dash)
        q0 = (p0[0] + ux * s_, p0[1] + uy * s_); q1 = (p0[0] + ux * e, p0[1] + uy * e)
        d.line([q0, q1], fill=col + (int(240 * a),), width=w); gd.line([q0, q1], fill=col + (int(80 * a),), width=w * 3)
        s_ += dash + gap
    main.alpha_composite(lay)

def frac_line(main, glow, fa, a, col=WARN, grow=1.0):
    seg(main, glow, fa.P(FA), fa.P(FB), col, a, 5, grow)

def plate(main, fa, a):
    """dorsal / volar plate seen en face on the PA: a lit bar with 6 screws, centred on the fracture"""
    if a <= 0: return
    top, bot = fa.M((352, 950)), fa.P((352, 1330))
    w = 46 * fa.s
    m = Image.new('L', (W, H)); ImageDraw.Draw(m).rounded_rectangle((top[0] - w / 2, top[1], bot[0] + w / 2, bot[1]), w / 2, fill=255)
    lay = volume(m, (196, 206, 220), alpha=a, r=6, relief=0.8)
    main.alpha_composite(lay)
    d = ImageDraw.Draw(main)
    for k in range(6):
        u = (k + 0.5) / 6
        x = top[0] + (bot[0] - top[0]) * u; y = top[1] + (bot[1] - top[1]) * u
        if abs(y - fa.P((350, FRAC_Y))[1]) < 18 * fa.s: continue
        d.ellipse((x - 9 * fa.s, y - 9 * fa.s, x + 9 * fa.s, y + 9 * fa.s), fill=(70, 86, 110, int(255 * a)))

def varr(d, x, y0, y1, col, a, w=6):
    d.line([(x, y0 + 14), (x, y1 - 14)], fill=col + (int(255 * a),), width=w)
    d.polygon([(x, y0), (x - 13, y0 + 22), (x + 13, y0 + 22)], fill=col + (int(255 * a),))
    d.polygon([(x, y1), (x - 13, y1 - 22), (x + 13, y1 - 22)], fill=col + (int(255 * a),))

# ---------------------------------------------------------------- scenes
def s1(t, main, glow, fx):                                     # HOOK / cover
    a = win(t, 0, 3.4, 0.0, 0.4)
    if a <= 0: return
    put(main, pill("DON'T MISS  #13", 'MontXB', 34, NAVY, SKY + (255,), h=70), W / 2, 400, a * eo(prog(t, 0.0, 0.3)))
    q = eo(prog(t, 0.0, 0.25))
    put(main, fit('Radial shaft fracture near the wrist:', 'MontXB', 44, ICE, 880), W / 2, 488, a * q)
    p = R.eback(prog(t, 0.05, 0.5))
    k1 = fit('IS THE DRUJ', 'MontBlack', 112, WHITE, 880)
    k2 = fit('OUT TOO?', 'MontBlack', 112, SKY, 880)
    for k, y in ((k1, 600), (k2, 718)):
        put(glow, k, W / 2, y, a * 0.3 * clamp(p), clamp(p, 0, 1.2)); put(main, k, W / 2, y, a * clamp(p), clamp(p, 0, 1.2))
    fx['flash'] += 0.2 * math.exp(-((t - 0.45) / 0.08) ** 2)
    q2 = eo(prog(t, 0.5, 1.0))
    put(main, pill('WITHIN 7.5 CM: 55% UNSTABLE', 'MontBlack', 36, NAVY, WARN + (255,), h=76), W / 2, 845 + 20 * (1 - q2), a * q2)
    hq = eo(prog(t, 0.0, 0.3))
    d = eio(prog(t, 0.4, 1.3))
    fa = forearm(main, 560, 1320, 0.54, a * hq, d, d)
    frac_line(main, glow, fa, a * hq * 0.9)
    label(main, 'GALEAZZI', 270, 1300, a * eo(prog(t, 0.6, 1.0)), SKY, 40, 'MontBlack', 3)
    label(main, 'fracture-dislocation', 270, 1350, a * eo(prog(t, 0.7, 1.1)), SUB, 28, 'MontXB', 0)

def s2(t, main, glow, fx):                                     # anatomy: two injuries
    a = win(t, 3.3, 11.2, 0.35, 0.4)
    if a <= 0: return
    p = eo(prog(t, 3.4, 3.9))
    put(main, fit('GALEAZZI = 2 INJURIES', 'MontBlack', 70, WHITE, 900, track=2), W / 2, 250, a * p, 1, 10 * (1 - p))
    label(main, 'right forearm  ·  PA  ·  thumb side left', W / 2, 325, a * eo(prog(t, 3.6, 4.1)), SKY, 30, 'MontXB', 0)
    d = eio(prog(t, 6.6, 7.5))
    hl = eo(prog(t, 7.0, 7.6))
    q0 = eo(prog(t, 3.6, 4.3))
    fa = forearm(main, 400, 950 + 20 * (1 - q0), 0.78, a * q0, d, hl)
    frac_line(main, glow, fa, a * eo(prog(t, 4.6, 5.0)), WARN, eio(prog(t, 4.6, 5.2)))
    pointer(main, a * eo(prog(t, 4.4, 4.9)), fa.P((350, 1400)), 150, 1400, 'RADIUS', ICE, 30)
    pointer(main, a * eo(prog(t, 4.6, 5.1)), fa.P((555, 1300)), 830, 1300, 'ULNA', ICE, 30)
    pointer(main, a * eo(prog(t, 5.0, 5.5)), fa.P((300, 1150)), 140, 1080, '1  SHAFT', WARN, 30)
    pointer(main, a * eo(prog(t, 5.5, 6.0)), fa.P((520, 740)), 820, 600, '2  DRUJ', SKY, 34)
    q = eo(prog(t, 7.6, 8.0))
    if q > 0:                                                  # ulnar variance lines
        rl = fa.M((380, 716)); ul = fa.P((560, 728))
        seg(main, glow, (rl[0] - 20, rl[1]), (rl[0] + 270 * fa.s, rl[1]), ICE, a * q, 4)
        seg(main, glow, (ul[0] - 120 * fa.s, ul[1]), (ul[0] + 150 * fa.s, ul[1]), WARN, a * q, 4)
        label(main, 'radius short', 830, 760, a * q, ICE, 30, 'MontXB', 0)
        label(main, 'ulna long', 830, 690, a * q, WARN, 30, 'MontXB', 0)
    q = eo(prog(t, 8.0, 8.5))
    if q > 0:
        y = 1560 + 20 * (1 - q)
        put(main, card(880, 210, outline=SKY + (160,)), XC, y, a * q)
        label(main, 'RADIAL SHAFT + DRUJ DISRUPTION', XC, y - 45, a * q, WHITE, 40, 'MontBlack', 0)
        put(main, fit('unstable injury: ORIF  ·  Garg & Mudgal 2020', 'MontXB', 30, SUB, 840), XC, y + 30, a * q)

def s3(t, main, glow, fx):                                     # the 7.5 cm rule
    a = win(t, 11.0, 19.8, 0.35, 0.4)
    if a <= 0: return
    p = eo(prog(t, 11.1, 11.6))
    put(main, fit('THE 7.5 CM RULE', 'MontBlack', 74, WHITE, 900, track=3), W / 2, 250, a * p, 1, 10 * (1 - p))
    label(main, 'Rettig & Raskin 2001  ·  40 Galeazzi, ORIF', W / 2, 325, a * eo(prog(t, 11.3, 11.8)), SKY, 30, 'MontXB', 0)
    fa = forearm(main, 290, 960, 0.72, a * eo(prog(t, 11.2, 11.8)))
    frac_line(main, glow, fa, a * eo(prog(t, 11.6, 12.0)))
    g = eio(prog(t, 12.2, 13.2))
    x = fa.P((680, 0))[0]
    y0 = fa.P((0, JOINT_Y))[1]; y1 = fa.P((0, JOINT_Y + 7.5 * CM))[1]
    if g > 0:
        lay = Image.new('RGBA', (W, H)); dz = ImageDraw.Draw(lay)
        dz.rectangle((fa.P((170, 0))[0], y0, x, y0 + (y1 - y0) * g), fill=WARN + (int(34 * a),))
        main.alpha_composite(lay)
        seg(main, glow, fa.P((170, JOINT_Y)), (x, y0), GOOD, a, 3)
        seg(main, glow, (x, y0), (x, y0 + (y1 - y0) * g), WARN, a, 5)
        dd = ImageDraw.Draw(main)
        for k in range(8):
            yy = y0 + k * CM * fa.s
            if yy <= y0 + (y1 - y0) * g + 1:
                dd.line([(x - 12, yy), (x + 12, yy)], fill=WARN + (int(230 * a),), width=3)
    if g >= 1:
        seg(main, glow, (fa.P((170, 0))[0], y1), (x + 14, y1), WARN, a, 4)
        put(main, fixed_pill('7.5 CM', 30, NAVY, WARN, 150, 52), fa.P((350, 0))[0], y1 + 44, a)
    label(main, 'joint', fa.P((150, 0))[0] + 20, y0 - 44, a * eo(prog(t, 12.0, 12.4)), GOOD, 28, 'MontXB', 0)
    for i, (nm, sub, num, pct, col, t0) in enumerate([('TYPE I', 'within 7.5 cm', '12 of 22', '55%', WARN, 13.6),
                                                       ('TYPE II', 'beyond 7.5 cm', '1 of 18', '6%', GOOD, 15.0)]):
        q = eo(prog(t, t0, t0 + 0.5))
        if q <= 0: continue
        y = 760 + i * 470 + 20 * (1 - q); cx = 760
        put(main, card(380, 400, outline=col + (170,)), cx, y, a * q)
        label(main, nm, cx, y - 140, a * q, col, 44, 'MontBlack', 2)
        label(main, sub, cx, y - 88, a * q, SUB, 30, 'MontXB', 0)
        pk = R.eback(prog(t, t0 + 0.3, t0 + 0.8))
        big = fit(pct, 'MontBlack', 110, WHITE, 340)
        put(main, big, cx, y + 10, a * clamp(pk), clamp(pk, 0, 1.2))
        label(main, 'DRUJ unstable', cx, y + 90, a * q, ICE, 30, 'MontXB', 0)
        label(main, num + ' after ORIF', cx, y + 140, a * q, SUB, 28, 'MontXB', 0)
    q = eo(prog(t, 16.4, 16.9))
    put(main, fit('Korompilias 2011, 95 cases: distal third 37 of 69 unstable', 'MontXB', 30, ICE, 900), XC, 1660, a * q)

FLAGS = [('1', 'FRACTURE WITHIN 7.5 CM', 'of the radius joint  ·  Rettig 2001'),
         ('2', 'RADIUS SHORT, ULNA LONG', 'over 5 mm ulnar-positive  ·  Ring 2006'),
         ('3', 'ULNAR STYLOID FRACTURE', '4 of 7 unstable had one  ·  Tsismenakis 2016'),
         ('4', 'OBLIQUE LINE OVER 30°', 'most sensitive sign, 76%  ·  Ding 2018')]
def s4(t, main, glow, fx):                                     # X-ray red flags
    a = win(t, 19.6, 27.2, 0.35, 0.4)
    if a <= 0: return
    p = eo(prog(t, 19.7, 20.2))
    put(main, fit('4 X-RAY RED FLAGS', 'MontBlack', 72, WHITE, 900, track=3), W / 2, 250, a * p, 1, 10 * (1 - p))
    q0 = eo(prog(t, 19.8, 20.4))
    fa = forearm(main, 520, 770, 0.52, a * q0, 1.0, 0.0)
    frac_line(main, glow, fa, a * q0)
    _r, _u = fa.M((470, 716)), fa.P((540, 728))
    _c = fa.P((353, 1124))
    tips = [fa.P((300, 1150)), ((_r[0] + _u[0]) / 2, (_r[1] + _u[1]) / 2), fa.P((606, 684)), (_c[0] + 54, _c[1] - 15)]
    labs = [(200, 760), (850, 560), (850, 690), (220, 1000)]
    for i, (num, h_, sub) in enumerate(FLAGS):
        t0 = 20.6 + 1.25 * i; q = eo(prog(t, t0, t0 + 0.45))
        if q <= 0: continue
        if i == 2:                                               # styloid base fracture
            seg(main, glow, fa.P((596, 716)), fa.P((630, 702)), (10, 20, 34), a * q, 6)
            seg(main, glow, fa.P((596, 716)), fa.P((630, 702)), WARN, a * q, 3)
        if i == 3:                                               # obliquity angle vs the shaft perpendicular
            c = fa.P((353, 1124))
            seg(main, glow, (c[0] - 70, c[1]), (c[0] + 70, c[1]), GOOD, a * q, 3)
            ImageDraw.Draw(main).arc((c[0] - 56, c[1] - 56, c[0] + 56, c[1] + 56), -32, 0, fill=GOOD + (int(240 * a * q),), width=4)
        if i == 1:
            rl = fa.M((380, 716)); ul = fa.P((560, 728))
            seg(main, glow, (rl[0] - 10, rl[1]), (rl[0] + 230 * fa.s, rl[1]), ICE, a * q, 3)
            seg(main, glow, (ul[0] - 80 * fa.s, ul[1]), (ul[0] + 110 * fa.s, ul[1]), WARN, a * q, 3)
        lx, ly = labs[i]
        lay = aa_image(W, H); ImageDraw.Draw(lay).line([tips[i], (lx, ly)], fill=ICE + (int(190 * a * q),), width=3)
        main.alpha_composite(lay)
        put(main, fixed_pill(num, 30, NAVY, WARN, 60, 52), lx, ly, a * q)
        y = 1210 + i * 108 + 16 * (1 - q)
        put(main, card(880, 96, outline=WARN + (110,)), XC, y, a * q)
        put(main, fixed_pill(num, 30, NAVY, WARN, 60, 52), 125, y, a * q)
        lab = fit(h_, 'MontBlack', 34, WHITE, 760); put(main, lab, 175 + lab.width / 2, y - 18, a * q)
        lab = fit(sub, 'MontXB', 28, SUB, 760); put(main, lab, 175 + lab.width / 2, y + 22, a * q)
    q = eo(prog(t, 25.6, 26.0))
    put(main, fit('red flags, not proof: only moderately accurate', 'MontXB', 30, SKY, 900), XC, 1660, a * q)

def s5(t, main, glow, fx):                                     # how often: dot grid
    a = win(t, 27.0, 34.4, 0.35, 0.4)
    if a <= 0: return
    put(main, fit('66 ISOLATED RADIAL SHAFTS', 'MontBlack', 58, WHITE, 840, track=1), W / 2, 255, a * eo(prog(t, 27.1, 27.6)))
    label(main, 'Tsismenakis & Tornetta, Injury 2016', W / 2, 330, a * eo(prog(t, 27.3, 27.8)), SKY, 30, 'MontXB', 0)
    q = eo(prog(t, 27.6, 28.1))
    if q > 0:
        lay = aa_image(W, H); d = ImageDraw.Draw(lay)
        bad = {8, 19, 27, 38, 46, 53, 62}
        for i in range(66):
            r_, c_ = divmod(i, 11)
            x = 150 + c_ * 78; y = 470 + r_ * 78
            gi = eo(prog(t, 27.6 + 0.012 * i, 27.9 + 0.012 * i))
            col = WARN if (i in bad and t > 29.0) else (96, 126, 166)
            rr = 30 * gi * (1.12 if col == WARN else 1)
            d.ellipse((x - rr, y - rr, x + rr, y + rr), fill=col + (int(225 * a * q),))
        main.alpha_composite(lay)
    pk = R.eback(prog(t, 29.2, 29.7))
    if pk > 0:
        big = fit('7 UNSTABLE: 11%', 'MontBlack', 92, WARN, 900)
        put(glow, big, XC, 1000, a * 0.3 * clamp(pk), clamp(pk, 0, 1.2)); put(main, big, XC, 1000, a * clamp(pk), clamp(pk, 0, 1.2))
        label(main, 'DRUJ unstable after the radius was fixed', XC, 1075, a * eo(prog(t, 29.5, 29.9)), ICE, 32, 'MontXB', 0)
    q = eo(prog(t, 30.4, 30.9))
    if q > 0:
        y = 1310 + 20 * (1 - q)
        put(main, card(880, 300, outline=SKY + (150,)), XC, y, a * q)
        label(main, 'RING 2006: 36 ISOLATED SHAFTS', XC, y - 95, a * q, WHITE, 40, 'MontBlack', 0)
        label(main, '9 had a DRUJ dislocation (25%)', XC, y - 35, a * q, WARN, 36, 'MontBlack', 0)
        label(main, 'isolated shaft fractures are more common', XC, y + 35, a * q, SUB, 30, 'MontXB', 0)
        label(main, 'than true Galeazzi: do not overlook the DRUJ', XC, y + 85, a * q, SUB, 30, 'MontXB', 0)

def s6(t, main, glow, fx):                                     # intraop test
    a = win(t, 34.2, 41.6, 0.35, 0.4)
    if a <= 0: return
    p = eo(prog(t, 34.3, 34.8))
    put(main, fit('PLATE, THEN TEST THE DRUJ', 'MontBlack', 64, WHITE, 840, track=2), W / 2, 250, a * p, 1, 10 * (1 - p))
    put(main, fit('stress it, compare with the other side  ·  Korompilias 2011', 'MontXB', 29, SKY, 840), W / 2, 325, a * eo(prog(t, 34.5, 35.0)))
    q0 = eo(prog(t, 34.4, 35.0))
    fa = forearm(main, 290, 960, 0.66, a * q0, 0.0, eo(prog(t, 36.0, 36.5)))
    plate(main, fa, a * eo(prog(t, 35.0, 35.5)))
    pointer(main, a * eo(prog(t, 35.4, 35.8)), fa.P((352, 1250)), 150, 1460, 'PLATE', ICE, 30)
    q = eo(prog(t, 36.0, 36.4))
    if q > 0:
        h = fa.P((560, 760)); wob = 10 * math.sin(t * 9) * q
        lay = aa_image(W, H); varr(ImageDraw.Draw(lay), h[0] + 95, h[1] - 70 + wob, h[1] + 70 + wob, SKY, a * q)
        main.alpha_composite(lay)
        label(main, 'DORSAL', h[0] + 95, h[1] - 98, a * q, SKY, 27, 'MontXB', 1)
        label(main, 'VOLAR', h[0] + 95, h[1] + 98, a * q, SKY, 27, 'MontXB', 1)
    qk = eo(prog(t, 38.6, 39.2))
    if qk > 0:                                                 # transverse K-wire proximal to the sigmoid notch
        k0, k1 = fa.P((190, 840)), fa.P((660, 840))
        seg(main, glow, k0, (k0[0] + (k1[0] - k0[0]) * qk, k1[1]), (225, 232, 240), a, 6)
        put(main, pill('K-WIRE', 'MontXB', 28, ICE, (14, 28, 48, 235), padx=16, h=46), k0[0] + 50, k0[1] + 40, a * qk)
    for i, (nm, l1, l2, col, t0) in enumerate([('STABLE', 'early motion', 'mobilised within  ·  2 weeks (Ring 2006)', GOOD, 36.8),
                                               ('UNSTABLE', 'K-wire radius to ulna', 'or TFCC repair  ·  or fix a large styloid', WARN, 38.2)]):
        q = eo(prog(t, t0, t0 + 0.5))
        if q <= 0: continue
        y = 700 + i * 420 + 20 * (1 - q); cx = 767
        put(main, card(370, 340, outline=col + (170,)), cx, y, a * q)
        label(main, nm, cx, y - 110, a * q, col, 46, 'MontBlack', 2)
        put(main, fit(l1, 'MontBlack', 34, WHITE, 340), cx, y - 30, a * q)
        lay = fit(l2, 'MontXB', 28, SUB, 370)
        words = l2.split('  ·  ')
        for j, w_ in enumerate(words):
            put(main, fit(w_, 'MontXB', 28, SUB, 340), cx, y + 40 + j * 44, a * q)
    q = eo(prog(t, 39.6, 40.0))
    put(main, fit('Rettig 2001: 10 wired, 3 TFCC repairs', 'MontXB', 28, ICE, 840), XC, 1610, a * q)
    put(main, fit('Ring 2006: large ulnar styloid fixed', 'MontXB', 28, ICE, 840), XC, 1655, a * q)

TIPS = [('Isolated radial shaft?', 'LOOK AT THE WRIST: DRUJ ON EVERY FILM', 'within 7.5 cm: 55% unstable  ·  Rettig 2001'),
        ('Red flags are not proof', 'TEST THE DRUJ AFTER EVERY PLATE', 'Tsismenakis 2016  ·  Korompilias 2011'),
        ('Fix it early', 'AFTER 10 DAYS: 6 OF 12 LOST MOTION', 'vs 3 of 24 within 10 days  ·  Moore 1985')]
def s7(t, main, glow, fx):
    a = win(t, 41.4, 48.2, 0.4, 0.4)
    if a <= 0: return
    label(main, 'TIPS  &  TRICKS', W / 2, 300, a * eo(prog(t, 41.5, 42.0)), SKY, 56, 'MontBlack', 6)
    for i, (h_, sub, ref) in enumerate(TIPS):
        t0 = 42.0 + 1.6 * i; q = eo(prog(t, t0, t0 + 0.5))
        if q <= 0: continue
        y = 580 + i * 340 + 30 * (1 - q)
        put(main, card(880, 290), XC, y, a * q)
        nm = tl(f'0{i + 1}', 'MontBlack', 64, SKY); put(main, nm, 905 - nm.width / 2 + 20, y - 76, a * q)
        lab = fit(h_, 'MontBlack', 42, WHITE, 690); put(main, lab, 125 + lab.width / 2, y - 56, a * q)
        lab = fit(sub, 'MontXB', 30, ICE, 770, track=1); put(main, lab, 125 + lab.width / 2, y + 20, a * q)
        lab = fit(ref, 'MontXB', 30, SKY, 770, track=1); put(main, lab, 125 + lab.width / 2, y + 82, a * q)

def s8(t, main, glow, fx):                                     # takeaway + references
    a = win(t, 48.0, 54.0, 0.4, 0.45)
    if a <= 0: return
    label(main, 'REMEMBER', XC, 300, a * eo(prog(t, 48.1, 48.6)), SKY, 48, 'MontBlack', 14)
    p = R.eback(prog(t, 48.3, 48.9))
    big = fit('CHECK THE DRUJ', 'MontBlack', 110, WHITE, 880)
    put(glow, big, XC, 420, a * 0.35 * clamp(p), clamp(p, 0, 1.2)); put(main, big, XC, 420, a * clamp(p), clamp(p, 0, 1.2))
    label(main, 'radial shaft fracture = look at the wrist', XC, 520, a * eo(prog(t, 48.7, 49.2)), GOOD, 38, 'MontBlack', 0)
    put(main, fit('within 7.5 cm of the joint: 55% unstable', 'MontXB', 32, ICE, 860), XC, 590, a * eo(prog(t, 49.0, 49.5)))
    q = eo(prog(t, 49.4, 50.0))
    refs = ['Rettig ME, Raskin KB. J Hand Surg Am 2001;26(2):228–35', 'Korompilias AV, et al. J Hand Surg Am 2011;36(5):847–52',
            'Tsismenakis T, Tornetta P. Injury 2016;47(7):1472–7', 'Ding BTK, et al. J Hand Surg Eur 2018;43(7):732–8',
            'Ring D, et al. J Hand Surg Am 2006;31(1):17–21', 'Moore TM, et al. JBJS Am 1985  ·  Garg R, et al. 2020']
    put(main, card(900, 450, fill=(24, 44, 70, 160), outline=SKY + (80,)), XC, 900, a * q)
    for i, r_ in enumerate(refs):
        put(main, fit(r_, 'MontXB', 29, ICE, 840), XC, 720 + i * 70, a * q)
    label(main, 'Save it  ·  Share it with a colleague', XC, 1230, a * eo(prog(t, 50.0, 50.6)), WHITE, 38, 'MontXB', 1)

SCENES = [s1, s2, s3, s4, s5, s6, s7, s8]
if __name__ == '__main__':
    main_cli(TL, SCENES, hook_end=2.8, resume=3.4)
