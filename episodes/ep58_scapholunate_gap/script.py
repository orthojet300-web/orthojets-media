"""Orthojets EP58 - DON'T MISS #15 - Wrist "sprain" with a 2.5 mm SL gap: scapholunate tear?
Sources (verified on PubMed abstracts / metadata, 2026-12-29; PubMed is the only verification source):
  Megerle K, Pohlmann S, Kloeters O, Germann G, Sauerbier M. The significance of conventional radiographic parameters in
    the diagnosis of scapholunate ligament lesions. Eur Radiol 2011;21(1):176-81. PMID 20683598, doi 10.1007/s00330-010-1910-8.
    849 patients who had wrist arthroscopy for wrist pain (retrospective). SL angle, RL angle and SL gap measured on the
    preoperative radiographs and correlated with the SL ligament at arthroscopy. Optimal cut-offs for SL ligament lesions:
    SL ANGLE 62.5 deg, RL (radiolunate) ANGLE 12.5 deg, SL GAP 2.5 mm. SL angle had the greatest specificity (0.93).
    Conclusion: plain radiographs reliable in the work-up; wrist ARTHROSCOPY remains the GOLD STANDARD.
  Dornberger JE, Rademacher G, Mutze S, Eisenschenk A, Stengel D. Accuracy of simple plain radiographic signs and measures
    to diagnose acute scapholunate ligament injuries of the wrist. Eur Radiol 2015;25(12):3488-98. PMID 25981221,
    doi 10.1007/s00330-015-3776-2. Prospective diagnostic accuracy study, reference standard wrist arthroscopy; BILATERAL
    digital radiographs, PA, lateral and Stecher's projection, two independent expert readers. Significant acute SL tears
    (Geissler grade III or more): 27/72 (38%, 95% CI 26-50%). SL distance on STECHER'S projection = the most accurate index
    to rule an SL rupture in and out. SL distance on PA, Stecher's projection and RL angle contributed independently and
    explained 97% of the diagnostic variance.
  Kitay A, Wolfe SW. Scapholunate instability: current concepts in diagnosis and management. J Hand Surg Am
    2012;37(10):2175-96. PMID 23021178, doi 10.1016/j.jhsa.2012.07.035. SL injuries are the MOST FREQUENT CAUSE OF CARPAL
    INSTABILITY. An isolated SLIL injury may be insufficient to cause abnormal carpal posture or collapse on STATIC
    radiographs yet be the harbinger of progression to abnormal mechanics, cartilage wear and degenerative change.
  Watson HK, Ballet FL. The SLAC wrist: scapholunate advanced collapse pattern of degenerative arthritis. J Hand Surg Am
    1984;9(3):358-65. PMID 6725894, doi 10.1016/s0363-5023(84)80223-3. 4000 wrist films reviewed, 210 cases of degenerative
    arthritis: commonest pattern (57%) between scaphoid, lunate and radius (SLAC); 27% scaphoid-trapezium-trapezoid; 15% both.
  Diagram: right wrist. PA (thumb side left) geometry from EP39/EP43; the scaphoid is translated radially to widen the SL
  interval (schematic, not to an exact mm scale). Lateral (volar left, dorsal right): radius, lunate, capitate column from
  EP43; scaphoid lies volar and flexed; SL angle = angle between the scaphoid axis and the lunate axis. DISI: lunate
  extends (tilts dorsal), scaphoid flexes, so the SL angle widens beyond the 62.5 deg cut-off. Schematic, labelled.
"""
import os, sys, math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageChops
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'kit'))
from ep_common import *

TL = Timeline(50.0, [(9.4, 1.4), (17.8, 1.4), (24.8, 1.4), (31.6, 1.6), (38.4, 1.0), (44.6, 1.0), (48.6, 0.8)])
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

def poly_mask(pts, w, h, smooth=True, SS=3):
    big = Image.new('L', (w * SS, h * SS)); d = ImageDraw.Draw(big)
    pp = catmull(pts, 8) if smooth else pts
    d.polygon([(x * SS, y * SS) for x, y in pp], fill=255)
    return big.resize((w, h), Image.LANCZOS)

def shadowed(im, pad=40):
    big = Image.new('RGBA', (im.width + 2 * pad, im.height + 2 * pad)); big.alpha_composite(im, (pad, pad))
    return drop_shadow(big, dx=10, dy=16, blur=14, opacity=0.55).crop((pad, pad, pad + im.width, pad + im.height))

def fade_ends(lay, top=130, bot=160):
    h, w = lay.height, lay.width
    yy = np.arange(h)[:, None] * np.ones((1, w))
    f = np.clip(yy / top, 0, 1) * np.clip((h - yy) / bot, 0, 1)
    lay.putalpha(Image.fromarray((np.asarray(lay.getchannel('A'), np.float32) * f).astype(np.uint8)))
    return lay

def shift(im, dx, dy):
    return im.transform(im.size, Image.AFFINE, (1, 0, -dx, 0, 1, -dy), resample=Image.BICUBIC)

def tube(c0, c1, w0, w1, wm, head=1.0):
    x0, y0 = c0; x1, y1 = c1; L = math.hypot(x1 - x0, y1 - y0); ux, uy = (x1 - x0) / L, (y1 - y0) / L; nx, ny = -uy, ux
    prof = [(0.0, w0), (0.12, w0 * 0.92), (0.35, wm), (0.7, wm * 1.02), (0.9, w1 * 0.95), (1.0, w1 * 0.7)]
    left = [(x0 + ux * L * s + nx * w / 2, y0 + uy * L * s + ny * w / 2) for s, w in prof]
    right = [(x0 + ux * L * s - nx * w / 2, y0 + uy * L * s - ny * w / 2) for s, w in prof]
    tip = (x1 + ux * w1 * 0.18 * head, y1 + uy * w1 * 0.18 * head)
    return left + [tip] + right[::-1]

# ================================================================== PA VIEW (geometry from EP39/EP43, canvas DW x DH)
DW, DH = 760, 1060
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
HAMATE = [(448 + (x - 448) * 0.84, y) for x, y in [(448, 425), (482, 415), (530, 440), (560, 490), (555, 558), (520, 584), (476, 588), (448, 560), (444, 490)]]
CAPITATE = [(385 + (x - 385) * 1.12, y) for x, y in CAPITATE]
MC = [tube((178, 418), (92, 222), 50, 44, 30), tube((76, 196), (50, 118), 40, 32, 26),
      tube((290, 420), (268, 60), 50, 44, 30), tube((386, 396), (392, 30), 54, 46, 32),
      tube((488, 414), (504, 70), 48, 42, 28), tube((560, 444), (618, 136), 46, 40, 27)]
SL_Y = 650                                    # level where the SL interval is measured
SL_LUN_X, SL_SCA_X = 367.0, 359.0             # lunate radial edge / scaphoid ulnar edge at that level
GAP_MAX = 20                                  # px the scaphoid moves radially in the "tear" state

def build_pa():
    parts = [RADIUS, ULNA, TRIQ, TRAPEZIUM, TRAPEZOID, CAPITATE, HAMATE]
    masks = [poly_mask(p, DW, DH) for p in parts]
    mcm = poly_mask(MC[0], DW, DH, False)
    for p in MC[1:]: mcm = ImageChops.lighter(mcm, poly_mask(p, DW, DH, False))
    masks.append(mcm)
    lu = poly_mask(LUNATE, DW, DH); sc = poly_mask(SCAPHOID, DW, DH)
    union = ImageChops.lighter(lu, sc)
    for m in masks: union = ImageChops.lighter(union, m)
    st = union.filter(ImageFilter.MaxFilter(41)).filter(ImageFilter.GaussianBlur(22))
    base = Image.new('RGBA', (DW, DH))
    base.alpha_composite(volume(st.point(lambda v: min(255, int(v * 1.6))), (64, 98, 140), alpha=0.45, r=18, relief=0.6))
    for i, m in enumerate(masks): base.alpha_composite(bone_xray(m, XRAY, alpha=0.9, seed=3 + i))
    pm = Image.new('L', (DW * 3, DH * 3)); ImageDraw.Draw(pm).ellipse((516 * 3, 586 * 3, 580 * 3, 646 * 3), fill=255); pm = pm.resize((DW, DH), Image.LANCZOS)
    base.alpha_composite(bone_xray(pm, XRAY, alpha=0.45, seed=40))
    lun = bone_xray(lu, XRAY, alpha=1.0, seed=77)
    sca = bone_xray(sc, XRAY, alpha=1.0, seed=21)
    def tint(m, col, k):
        g = Image.new('RGBA', (DW, DH), col + (0,)); g.putalpha(m.filter(ImageFilter.GaussianBlur(5)).point(lambda v: int(v * k))); return g
    return fade_ends(base), lun, sca, tint(lu, SKY, 0.55), tint(sc, SKY, 0.55)
PBASE, PLUN, PSCA, PLUNG, PSCAG = build_pa()

CROP = (110, 360, 670, 850)                   # carpus zoom window
_pc = {}
def pa_img(gap, hl, s):
    key = (round(gap, 1), round(hl, 2), round(s, 3))
    if key in _pc: return _pc[key]
    im = PBASE.copy()
    L = PLUN.copy(); S = PSCA.copy()
    if hl > 0:
        for lay, g in ((L, PLUNG), (S, PSCAG)):
            gg = g.copy(); gg.putalpha(gg.getchannel('A').point(lambda v: int(v * hl))); lay.alpha_composite(gg)
    im.alpha_composite(L)
    im.alpha_composite(shift(S, -GAP_MAX * gap, 3 * gap))
    im = im.crop(CROP)
    w, h = im.size
    m = Image.new('L', (w, h)); ImageDraw.Draw(m).ellipse((40, 40, w - 40, h - 40), fill=255)
    im.putalpha(ImageChops.multiply(im.getchannel('A'), m.filter(ImageFilter.GaussianBlur(48))))
    im = shadowed(im)
    if abs(s - 1) > 1e-3: im = im.resize((int(w * s), int(h * s)), Image.LANCZOS)
    if len(_pc) > 60: _pc.clear()
    _pc[key] = im
    return im

class PA:
    def __init__(self, cx, cy, s, gap):
        self.cx, self.cy, self.s, self.gap = cx, cy, s, gap
    def P(self, q):
        w, h = CROP[2] - CROP[0], CROP[3] - CROP[1]
        return self.cx - w * self.s / 2 + (q[0] - CROP[0]) * self.s, self.cy - h * self.s / 2 + (q[1] - CROP[1]) * self.s
    def S(self, q): return self.P((q[0] - GAP_MAX * self.gap, q[1] + 3 * self.gap))

def pa(main, cx, cy, s, a, gap=0.0, hl=0.0):
    if a > 0: put(main, pa_img(gap, hl, s), cx, cy, a)
    return PA(cx, cy, s, gap)

def caliper(main, glow, p, a, col, tick=26):
    """horizontal measure across the SL interval of PA view p"""
    if a <= 0: return
    x0 = p.S((SL_SCA_X, SL_Y))[0]; x1 = p.P((SL_LUN_X, SL_Y))[0]; y = p.P((0, SL_Y))[1]
    lay = aa_image(W, H); d = ImageDraw.Draw(lay)
    for x in (x0, x1): d.line([(x, y - tick), (x, y + tick)], fill=col + (int(250 * a),), width=4)
    d.line([(x0, y), (x1, y)], fill=col + (int(250 * a),), width=4)
    main.alpha_composite(lay)
    ImageDraw.Draw(glow).line([(x0, y), (x1, y)], fill=col + (int(120 * a),), width=14)

# ================================================================== LATERAL VIEW (from EP43, volar left, dorsal right)
LW, LH = 700, 1150
L_RADIUS = [(300, 1150), (297, 960), (288, 880), (270, 810), (256, 772), (272, 764), (305, 776), (350, 782), (398, 772),
            (440, 748), (456, 752), (452, 800), (436, 870), (422, 960), (420, 1150)]
L_LUNATE = [(270, 688), (258, 722), (272, 754), (308, 770), (350, 774), (394, 764), (428, 742), (440, 712), (430, 690),
            (408, 702), (380, 713), (350, 716), (320, 712), (292, 700)]
L_CAPIT = [(302, 652), (314, 690), (350, 708), (388, 690), (400, 652), (394, 604), (390, 560), (402, 500), (410, 446),
           (290, 446), (298, 500), (308, 560), (304, 604)]
L_MC3 = [(296, 438), (404, 438), (392, 400), (378, 330), (376, 150), (384, 60), (316, 60), (324, 150), (322, 330), (308, 400)]
LUN_C = (350, 738)                            # lunate centre (rotation pivot)
SCA_P0 = (332, 748)                           # scaphoid proximal pole centre (rotation pivot)
SCA_LEN, SCA_ANG0 = 250, 46.0                 # scaphoid length, axis angle from the lunate axis (normal schematic)
SL_EXT, SL_FLEX = 20.0, 10.0                  # DISI: lunate extends, scaphoid flexes (degrees)

def scaph_poly():
    a = math.radians(SCA_ANG0); ux, uy = -math.sin(a), -math.cos(a)
    nx, ny = -uy, ux
    prof = [(-0.1, 0.0), (-0.04, 64), (0.1, 90), (0.3, 82), (0.5, 66), (0.68, 72), (0.86, 84), (1.0, 66), (1.07, 0.0)]
    left, right = [], []
    for s, w in prof:
        cx, cy = SCA_P0[0] + ux * SCA_LEN * s, SCA_P0[1] + uy * SCA_LEN * s
        bow = 10 * math.sin(math.pi * max(0, min(1, s)))         # gentle volar concavity
        left.append((cx + nx * (w / 2 + bow), cy + ny * (w / 2 + bow)))
        right.append((cx - nx * (w / 2 - bow), cy - ny * (w / 2 - bow)))
    return left + right[::-1]

def build_lateral():
    rad = poly_mask(L_RADIUS, LW, LH); lun = poly_mask(L_LUNATE, LW, LH)
    cap = ImageChops.lighter(poly_mask(L_CAPIT, LW, LH), poly_mask(L_MC3, LW, LH))
    sca = poly_mask(scaph_poly(), LW, LH)
    union = ImageChops.lighter(ImageChops.lighter(rad, lun), ImageChops.lighter(cap, sca))
    st = union.filter(ImageFilter.MaxFilter(51)).filter(ImageFilter.GaussianBlur(26))
    soft = volume(st.point(lambda v: min(255, int(v * 1.6))), (64, 98, 140), alpha=0.45, r=18, relief=0.6)
    base = Image.new('RGBA', (LW, LH)); base.alpha_composite(fade_ends(soft))
    base.alpha_composite(fade_ends(bone_xray(rad, XRAY, alpha=0.95, seed=5), 10, 160))
    base.alpha_composite(fade_ends(bone_xray(cap, XRAY, alpha=0.92, seed=9), 120, 10))
    lunl = bone_xray(lun, XRAY, alpha=1.0, seed=7, cortex=7)
    scal = bone_xray(sca, XRAY, alpha=0.62, seed=13)
    return base, lunl, scal
LBASE, LLUN, LSCA = build_lateral()

_lc = {}
def lateral_img(disi, s):
    key = (round(disi, 3), round(s, 3))
    if key in _lc: return _lc[key]
    im = LBASE.copy()
    S = LSCA.rotate(SL_FLEX * disi, resample=Image.BICUBIC, center=SCA_P0) if disi > 0.001 else LSCA
    Lm = LLUN.rotate(-SL_EXT * disi, resample=Image.BICUBIC, center=LUN_C) if disi > 0.001 else LLUN
    im.alpha_composite(S); im.alpha_composite(Lm)
    im = shadowed(im)
    if abs(s - 1) > 1e-3: im = im.resize((int(LW * s), int(LH * s)), Image.LANCZOS)
    if len(_lc) > 60: _lc.clear()
    _lc[key] = im
    return im

class Lat:
    def __init__(self, cx, cy, s, disi):
        self.cx, self.cy, self.s, self.d = cx, cy, s, disi
    def P(self, q): return self.cx - LW * self.s / 2 + q[0] * self.s, self.cy - LH * self.s / 2 + q[1] * self.s
    def lun_dir(self):
        e = math.radians(SL_EXT * self.d); return math.sin(e), -math.cos(e)       # proximal -> distal
    def sca_dir(self):
        a = math.radians(SCA_ANG0 + SL_FLEX * self.d); return -math.sin(a), -math.cos(a)
    def angle(self): return SCA_ANG0 + (SL_EXT + SL_FLEX) * self.d

def lateral(main, cx, cy, s, a, disi=0.0):
    if a > 0: put(main, lateral_img(disi, s), cx, cy, a)
    return Lat(cx, cy, s, disi)

def sl_axes(main, glow, lt, a, col_l, col_s, grow=1.0, arc=0.0, arc_col=None):
    if a <= 0: return
    lux, luy = lt.lun_dir(); sux, suy = lt.sca_dir()
    c = lt.P(LUN_C); p0 = lt.P(SCA_P0); s = lt.s
    # intersection of lunate axis (c + t*lu) and scaphoid axis (p0 + u*su)
    det = lux * (-suy) - luy * (-sux)
    tt = ((p0[0] - c[0]) * (-suy) - (p0[1] - c[1]) * (-sux)) / det
    X = (c[0] + lux * tt, c[1] + luy * tt)
    L1 = 200 * s * grow; L2 = 400 * s * grow
    lay = aa_image(W, H); d = ImageDraw.Draw(lay); gd = ImageDraw.Draw(glow)
    a1 = (X[0] - lux * 60 * s, X[1] - luy * 60 * s); b1 = (X[0] + lux * L1, X[1] + luy * L1)
    a2 = (X[0] - sux * 60 * s, X[1] - suy * 60 * s); b2 = (X[0] + sux * L2, X[1] + suy * L2)
    d.line([a1, b1], fill=col_l + (int(245 * a),), width=6); gd.line([a1, b1], fill=col_l + (int(100 * a),), width=16)
    d.line([a2, b2], fill=col_s + (int(245 * a),), width=6); gd.line([a2, b2], fill=col_s + (int(100 * a),), width=16)
    if arc > 0:
        r = 120 * s
        ang_l = math.degrees(math.atan2(luy, lux)); ang_s = math.degrees(math.atan2(suy, sux))
        n = max(2, int(30 * arc)); pts = []
        for k in range(n + 1):
            th = math.radians(ang_l + (ang_s - ang_l) * arc * k / n)
            pts.append((X[0] + r * math.cos(th), X[1] + r * math.sin(th)))
        d.line(pts, fill=(arc_col or WHITE) + (int(250 * a),), width=6, joint='curve')
    main.alpha_composite(lay)
    return X

# ================================================================== helpers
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

# ================================================================== scenes
def s1(t, main, glow, fx):                                     # HOOK / cover
    a = win(t, 0, 3.4, 0.0, 0.4)
    if a <= 0: return
    put(main, pill("DON'T MISS  #15", 'MontXB', 34, NAVY, SKY + (255,), h=70), W / 2, 400, a * eo(prog(t, 0.0, 0.3)))
    q = eo(prog(t, 0.0, 0.25))
    put(main, fit('Wrist "sprain" after a fall, SL gap', 'MontXB', 44, ICE, 880), W / 2, 488, a * q)
    p = R.eback(prog(t, 0.05, 0.5))
    k1 = fit('2.5 mm:', 'MontBlack', 130, WHITE, 880)
    k2 = fit('JUST A SPRAIN?', 'MontBlack', 104, SKY, 880)
    for k, y in ((k1, 608), (k2, 736)):
        put(glow, k, W / 2, y, a * 0.3 * clamp(p), clamp(p, 0, 1.2)); put(main, k, W / 2, y, a * clamp(p), clamp(p, 0, 1.2))
    fx['flash'] += 0.2 * math.exp(-((t - 0.45) / 0.08) ** 2)
    q2 = eo(prog(t, 0.5, 1.0))
    put(main, pill('SCAPHOLUNATE TEAR?', 'MontBlack', 38, NAVY, WARN + (255,), h=76), W / 2, 862 + 20 * (1 - q2), a * q2)
    hq = eo(prog(t, 0.0, 0.3))
    g = eio(prog(t, 0.3, 1.2))
    p_ = pa(main, 600, 1290, 1.12, a * hq, gap=g, hl=0.6 * g)
    caliper(main, glow, p_, a * eo(prog(t, 0.9, 1.3)), WARN, 22)
    label(main, 'PA', 160, 1230, a * eo(prog(t, 0.6, 1.0)), SKY, 40, 'MontBlack', 3)
    label(main, 'VIEW', 160, 1282, a * eo(prog(t, 0.6, 1.0)), SKY, 40, 'MontBlack', 3)

def s2(t, main, glow, fx):                                     # PA: measure the SL gap
    a = win(t, 3.3, 11.6, 0.35, 0.4)
    if a <= 0: return
    pq = eo(prog(t, 3.4, 3.9))
    put(main, fit('MEASURE THE SL GAP', 'MontBlack', 70, WHITE, 900, track=2), W / 2, 250, a * pq, 1, 10 * (1 - pq))
    label(main, 'right wrist  ·  PA  ·  thumb side left', W / 2, 325, a * eo(prog(t, 3.6, 4.1)), SKY, 34, 'MontXB', 0)
    q = eo(prog(t, 3.6, 4.3))
    hl = eo(prog(t, 4.6, 5.2))
    g = eio(prog(t, 7.0, 8.2))
    p_ = pa(main, 510, 850 + 20 * (1 - q), 1.5, a * q, gap=g, hl=hl)
    pointer(main, a * eo(prog(t, 4.4, 4.9)), p_.S((262, 600)), 200, 470, 'SCAPHOID', SKY, 34)
    pointer(main, a * eo(prog(t, 4.8, 5.3)), p_.P((445, 688)), 850, 1180, 'LUNATE', SKY, 34)
    pointer(main, a * eo(prog(t, 5.2, 5.7)), p_.P((392, 470)), 820, 470, 'CAPITATE', ICE, 32)
    pointer(main, a * eo(prog(t, 5.5, 6.0)), p_.P((330, 800)), 180, 1220, 'RADIUS', ICE, 32)
    cq = eo(prog(t, 6.0, 6.4))
    caliper(main, glow, p_, a * cq, GOOD if g < 0.5 else WARN, 30)
    if cq > 0:
        y = p_.P((0, SL_Y))[1]
        txt, col = ('normal: narrow', GOOD) if g < 0.5 else ('WIDENED', WARN)
        xm = (p_.S((SL_SCA_X, SL_Y))[0] + p_.P((SL_LUN_X, SL_Y))[0]) / 2
        label(main, txt, xm, 1345, a * cq, col, 40, 'MontBlack', 1)
        lay = aa_image(W, H); d = ImageDraw.Draw(lay)
        d.line([(xm, y + 36), (xm, 1310)], fill=col + (int(200 * a * cq),), width=3)
        main.alpha_composite(lay)
    q = eo(prog(t, 8.4, 8.9))
    if q > 0:
        y = 1520 + 20 * (1 - q)
        put(main, card(880, 230, outline=WARN + (170,)), XC, y, a * q)
        put(main, fit('CUT-OFF: SL GAP 2.5 mm', 'MontBlack', 52, WHITE, 840), XC, y - 50, a * q)
        put(main, fit('849 patients, checked at arthroscopy', 'MontXB', 34, ICE, 840), XC, y + 16, a * q)
        label(main, 'Megerle et al. Eur Radiol 2011', XC, y + 70, a * q, SKY, 31, 'MontXB', 0)

def s3(t, main, glow, fx):                                     # lateral: SL angle and DISI
    a = win(t, 11.4, 20.0, 0.35, 0.4)
    if a <= 0: return
    T = 14.6
    pq = eo(prog(t, 11.5, 12.0))
    put(main, fit('THEN THE LATERAL: SL ANGLE', 'MontBlack', 62, WHITE, 900, track=2), W / 2, 250, a * pq, 1, 10 * (1 - pq))
    label(main, 'scaphoid axis vs lunate axis  ·  volar left', W / 2, 325, a * eo(prog(t, 11.7, 12.2)), SKY, 34, 'MontXB', 0)
    q = eo(prog(t, 11.7, 12.4))
    disi = eio(prog(t, T, T + 1.4))
    lt = lateral(main, 470, 860 + 20 * (1 - q), 0.86, a * q, disi=disi)
    pointer(main, a * eo(prog(t, 12.3, 12.8)), lt.P((236, 650)), 210, 520, 'SCAPHOID', ICE, 34)
    pointer(main, a * eo(prog(t, 12.6, 13.1)), lt.P((400, 742)), 850, 900, 'LUNATE', ICE, 34)
    pointer(main, a * eo(prog(t, 12.9, 13.4)), lt.P((392, 520)), 840, 560, 'CAPITATE', ICE, 32)
    pointer(main, a * eo(prog(t, 13.1, 13.6)), lt.P((360, 980)), 840, 1250, 'RADIUS', ICE, 32)
    gq = eio(prog(t, 13.4, 14.2))
    col = GOOD if disi < 0.5 else WARN
    sl_axes(main, glow, lt, a * eo(prog(t, 13.4, 13.6)), SKY, ICE, grow=max(0.05, gq), arc=eo(prog(t, 14.0, 14.4)), arc_col=col)
    if t < T + 0.7:
        label(main, 'NORMAL', 180, 1340, a * eo(prog(t, 14.1, 14.5)), GOOD, 42, 'MontBlack', 2)
    else:
        qq = eo(prog(t, T + 0.7, T + 1.1))
        label(main, 'DISI', 180, 1310, a * qq, WARN, 48, 'MontBlack', 2)
        label(main, 'lunate extends', 220, 1372, a * qq, SUB, 32, 'MontXB', 0)
        label(main, 'scaphoid flexes', 220, 1420, a * qq, SUB, 32, 'MontXB', 0)
    q = eo(prog(t, 16.6, 17.1))
    if q > 0:
        y = 1560 + 20 * (1 - q)
        put(main, card(880, 230, outline=WARN + (170,)), XC, y, a * q)
        put(main, fit('SL ANGLE OVER 62.5°', 'MontBlack', 54, WHITE, 840), XC, y - 50, a * q)
        put(main, fit('specificity 0.93  ·  RL angle cut-off 12.5°', 'MontXB', 34, ICE, 840), XC, y + 16, a * q)
        label(main, 'Megerle et al. 2011  ·  849 patients', XC, y + 70, a * q, SKY, 31, 'MontXB', 0)

def s4(t, main, glow, fx):                                     # Dornberger: 38% real tears, Stecher's view
    a = win(t, 19.8, 27.4, 0.35, 0.4)
    if a <= 0: return
    put(main, fit('72 ACUTE WRISTS, PROSPECTIVE', 'MontBlack', 50, WHITE, 880), W / 2, 255, a * eo(prog(t, 19.9, 20.4)))
    put(main, fit('all checked at arthroscopy  ·  Dornberger 2015', 'MontXB', 34, SKY, 880), W / 2, 325, a * eo(prog(t, 20.1, 20.6)))
    q = eo(prog(t, 20.4, 20.9))
    if q > 0:
        lay = aa_image(W, H); d = ImageDraw.Draw(lay)
        red = t > 21.8
        for i in range(72):
            r_, c_ = divmod(i, 9)
            x = 170 + c_ * 85; y = 450 + r_ * 72
            gi = eo(prog(t, 20.4 + 0.012 * i, 20.7 + 0.012 * i))
            col = WARN if (red and i < 27) else SKY
            d.ellipse((x - 27 * gi, y - 27 * gi, x + 27 * gi, y + 27 * gi), fill=col + (int(225 * a * q),))
        main.alpha_composite(lay)
    lq = eo(prog(t, 21.8, 22.2))
    if lq > 0:
        d = ImageDraw.Draw(main); d.ellipse((300, 1022 - 16, 332, 1022 + 16), fill=WARN + (int(240 * a * lq),))
        d.ellipse((560, 1022 - 16, 592, 1022 + 16), fill=SKY + (int(240 * a * lq),))
        label(main, 'tear', 380, 1022, a * lq, WARN, 32, 'MontBlack', 0); label(main, 'no tear', 670, 1022, a * lq, SKY, 32, 'MontBlack', 0)
    pk = R.eback(prog(t, 21.9, 22.4))
    if pk > 0:
        big = fit('38% SIGNIFICANT TEARS', 'MontBlack', 76, WARN, 880)
        put(glow, big, XC, 1100, a * 0.3 * clamp(pk), clamp(pk, 0, 1.2)); put(main, big, XC, 1100, a * clamp(pk), clamp(pk, 0, 1.2))
        label(main, '27 of 72 SL tears  ·  Geissler grade III or more', XC, 1172, a * eo(prog(t, 22.2, 22.6)), ICE, 34, 'MontXB', 0)
    q = eo(prog(t, 23.2, 23.7))
    if q > 0:
        y = 1400 + 20 * (1 - q)
        put(main, card(880, 300, outline=SKY + (150,)), XC, y, a * q)
        label(main, "BEST SIGN: SL DISTANCE", XC, y - 95, a * q, WHITE, 42, 'MontBlack', 0)
        label(main, "on Stecher's projection", XC, y - 40, a * q, SKY, 34, 'MontXB', 0)
        put(main, fit('rules an SL rupture in and out', 'MontXB', 34, ICE, 840), XC, y + 25, a * q)
        put(main, fit('+ PA SL distance + RL angle: 97% of variance', 'MontXB', 32, SUB, 840), XC, y + 85, a * q)

def s5(t, main, glow, fx):                                     # why it matters: SLAC
    a = win(t, 27.2, 34.4, 0.35, 0.4)
    if a <= 0: return
    pq = eo(prog(t, 27.3, 27.8))
    put(main, fit('MISS IT, AND THEN?', 'MontBlack', 74, WHITE, 900, track=2), W / 2, 250, a * pq, 1, 10 * (1 - pq))
    put(main, fit('commonest cause of carpal instability  ·  Kitay 2012', 'MontXB', 34, SKY, 880), W / 2, 325, a * eo(prog(t, 27.5, 28.0)))
    q = eo(prog(t, 27.6, 28.1))
    if q > 0:
        y = 520 + 20 * (1 - q)
        put(main, card(880, 230, outline=WARN + (150,)), XC, y, a * q)
        put(main, fit('STATIC X-RAY CAN LOOK NORMAL', 'MontBlack', 46, WHITE, 840), XC, y - 50, a * q)
        put(main, fit('no collapse yet, but it can progress', 'MontXB', 32, ICE, 840), XC, y + 10, a * q)
        put(main, fit('to cartilage wear and arthritis', 'MontXB', 32, ICE, 840), XC, y + 58, a * q)
    q = eo(prog(t, 27.8, 28.2))
    label(main, '210 DEGENERATIVE WRISTS', XC, 760, a * q, WHITE, 44, 'MontBlack', 1)
    put(main, fit('from 4,000 wrist films  ·  Watson & Ballet 1984', 'MontXB', 34, SKY, 880), XC, 822, a * eo(prog(t, 27.9, 28.3)))
    rows = [(28.1, 'SCAPHOID-LUNATE-RADIUS', 57, WARN, 'SLAC'), (28.4, 'SCAPHO-TRAPEZIO-TRAPEZOID', 27, SKY, 'STT'),
            (28.7, 'BOTH PATTERNS', 15, SUB, '')]
    for i, (t0, name, pc, col, tag) in enumerate(rows):
        qq = eo(prog(t, t0, t0 + 0.4))
        if qq <= 0: continue
        y = 950 + i * 190
        put(main, fit(name, 'MontBlack', 34, WHITE, 760), 110 + fit(name, 'MontBlack', 34, WHITE, 760).width / 2, y - 50, a * qq)
        gg = eio(prog(t, t0 + 0.1, t0 + 1.0))
        bar(main, glow, 110, y - 10, 110 + 10 * pc * gg, y + 60, col, a * qq)
        if gg > 0.6:
            im = tl(f'{pc}%', 'MontBlack', 44, WHITE); put(main, im, 110 + 10 * pc * gg + 30 + im.width / 2, y + 25, a * qq)
        if tag and gg > 0.8:
            put(main, pill(tag, 'MontBlack', 30, NAVY, col + (255,), padx=16, h=48), 860, y - 50, a * qq)
    label(main, 'SLAC = scapholunate advanced collapse', XC, 1580, a * eo(prog(t, 30.6, 31.0)), SUB, 33, 'MontXB', 0)

TIPS = [('Measure the SL gap on the PA', 'OVER 2.5 mm: SUSPECT AN SL TEAR', 'Megerle et al. Eur Radiol 2011'),
        ("X-ray both wrists + Stecher's view", "SL GAP ON STECHER'S: RULES IN AND OUT", 'Dornberger et al. Eur Radiol 2015'),
        ('Normal film, still painful?', 'NOT CLEARED: ARTHROSCOPY IS GOLD STANDARD', 'Kitay & Wolfe 2012  ·  Megerle 2011')]
def s6(t, main, glow, fx):
    a = win(t, 34.2, 41.2, 0.4, 0.4)
    if a <= 0: return
    label(main, 'TIPS  &  TRICKS', W / 2, 300, a * eo(prog(t, 34.3, 34.8)), SKY, 56, 'MontBlack', 6)
    for i, (h_, sub, ref) in enumerate(TIPS):
        t0 = 34.7 + 1.6 * i; q = eo(prog(t, t0, t0 + 0.5))
        if q <= 0: continue
        y = 580 + i * 340 + 30 * (1 - q)
        put(main, card(880, 290), XC, y, a * q)
        nm = tl(f'0{i + 1}', 'MontBlack', 64, SKY); put(main, nm, 905 - nm.width / 2 + 20, y - 76, a * q)
        lab = fit(h_, 'MontBlack', 42, WHITE, 680); put(main, lab, 125 + lab.width / 2, y - 56, a * q)
        lab = fit(sub, 'MontXB', 32, ICE, 760, track=0); put(main, lab, 125 + lab.width / 2, y + 20, a * q)
        lab = fit(ref, 'MontXB', 32, SKY, 760, track=0); put(main, lab, 125 + lab.width / 2, y + 82, a * q)

def s7(t, main, glow, fx):                                     # takeaway + references
    a = win(t, 41.0, 50.0, 0.4, 0.45)
    if a <= 0: return
    label(main, 'REMEMBER', XC, 300, a * eo(prog(t, 41.1, 41.6)), SKY, 48, 'MontBlack', 14)
    p = R.eback(prog(t, 41.3, 41.9))
    big = fit('2.5 mm', 'MontBlack', 160, WHITE, 880)
    put(glow, big, XC, 440, a * 0.35 * clamp(p), clamp(p, 0, 1.2)); put(main, big, XC, 440, a * clamp(p), clamp(p, 0, 1.2))
    label(main, 'SL gap on the PA: suspect a tear', XC, 560, a * eo(prog(t, 41.8, 42.3)), WARN, 40, 'MontBlack', 0)
    put(main, fit('SL angle over 62.5°: specificity 0.93', 'MontXB', 34, ICE, 860), XC, 630, a * eo(prog(t, 42.4, 42.9)))
    put(main, fit('a "sprain" may be the start of SLAC', 'MontXB', 32, SUB, 860), XC, 690, a * eo(prog(t, 43.0, 43.5)))
    q = eo(prog(t, 43.6, 44.2))
    refs = ['Megerle K, et al. Eur Radiol 2011;21(1):176–81', 'Dornberger JE, et al. Eur Radiol 2015;25(12):3488–98',
            'Kitay A, Wolfe SW. J Hand Surg Am 2012;37(10):2175–96', 'Watson HK, Ballet FL. J Hand Surg Am 1984;9(3):358–65']
    put(main, card(900, 340, fill=(24, 44, 70, 160), outline=SKY + (80,)), XC, 935, a * q)
    for i, r_ in enumerate(refs):
        put(main, fit(r_, 'MontXB', 32, ICE, 840), XC, 830 + i * 70, a * q)
    label(main, 'Save it  ·  Share it with a colleague', XC, 1210, a * eo(prog(t, 45.0, 45.6)), WHITE, 38, 'MontXB', 1)

SCENES = [s1, s2, s3, s4, s5, s6, s7]
if __name__ == '__main__':
    main_cli(TL, SCENES, hook_end=2.8, resume=3.4)
