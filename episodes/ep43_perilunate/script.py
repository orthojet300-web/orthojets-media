"""Orthojets EP43 - DON'T MISS #12 - Wrist X-ray looks almost normal: sprain or perilunate? Read the lateral.
Sources (verified on PubMed abstracts / metadata, 2026-12-13; PubMed is the only verification source):
  Herzberg G, Comtet JJ, Linscheid RL, Amadio PC, Cooney WP, Stalder J. Perilunate dislocations and fracture-dislocations:
    a multicenter study. J Hand Surg Am 1993;18(5):768-79. PMID 8228045, doi 10.1016/0363-5023(93)90041-Z.
    166 perilunate dislocations and fracture-dislocations, 7 centres, retrospective. Diagnosis MISSED INITIALLY in 41 (25%).
    Fracture-dislocations : dislocations = 2 : 1. Displacement DORSAL in 161 (97%), palmar in 5 (3%). Dorsal transscaphoid
    fracture-dislocations = 61% of the whole series. 115 followed at least 1 year (mean 6 y 3 mo): open injury and DELAY of
    treatment had an adverse effect on clinical results; treated early, post-traumatic arthritis was still 56%.
  Mayfield JK, Johnson RP, Kilcoyne RK. Carpal dislocations: pathomechanics and progressive perilunar instability.
    J Hand Surg Am 1980;5(3):226-41. PMID 7400560, doi 10.1016/s0363-5023(80)80007-4.
    32 cadaver wrists loaded to failure; mechanism extension + ulnar deviation + intercarpal supination; sequential
    ligament failure = progressive perilunar instability: stage I = scapholunate diastasis ... stage IV = lunate dislocation.
  Frane N et al. J Orthop Case Rep 2021;11(6):63-67. PMID 35437506, doi 10.13107/jocr.2021.v11.i06.2260.
    Progression: scapholunate -> capitolunate -> lunotriquetral -> radiolunate. When the radiolunate joint is disrupted the
    lunate often dislocates volar into the carpal tunnel (median nerve compression). Non-operative treatment not indicated;
    ORIF with ligament repair after emergent closed reduction and splinting for acute injuries.
  Ramponi DR, Good AE. Adv Emerg Nurs J 2023;45(2):119-122. PMID 37106495, doi 10.1097/TME.0000000000000453.
    Mechanism: wrist hyperextension (FOOSH, fall from height, motor vehicle crash). Perilunate dislocation disrupts the
    lunate-capitate relationship; lunate dislocation disrupts the lunate from both radius and capitate; primarily diagnosed
    on the LATERAL view. Need emergent reduction and stabilisation.
  Szabo RM. J Hand Surg Am 2008;33(9):1645-54. PMID 18984352, doi 10.1016/j.jhsa.2008.08.016.
    Dorsal perilunate dislocation: lateral radiograph shows the longitudinal axis of the capitate DORSAL to the axis of the
    radius. PA: carpus foreshortened, lunate TRIANGULAR instead of quadrangular.
  Gilula LA. Carpal injuries: analytic approach and case exercises. AJR Am J Roentgenol 1979;133(3):503-17. PMID 111512,
    doi 10.2214/ajr.133.3.503. PA view: three normal arcs, parallelism, overlapping articular surfaces.
  van der Oest MJW et al. Perilunate injury timing and treatment options: a systematic review. J Wrist Surg
    2022;11(2):164-176. PMID 35478950, doi 10.1055/s-0041-1735841. Treated within 7 days: good scores; 6 weeks or more after
    injury: worst outcomes; delayed treatment inferior to acute.
  Diagram: right wrist. Lateral view = schematic (volar left, dorsal right), radius - lunate - capitate - 3rd metacarpal
  column. PA view geometry from EP07/EP39. Gilula arcs: I = proximal scaphoid-lunate-triquetrum, II = their distal
  surfaces, III = proximal capitate-hamate. Schematic, labelled.
"""
import os, sys, math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageChops
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'kit'))
from ep_common import *

TL = Timeline(54.0, [(9.6, 1.2), (14.4, 1.0), (18.4, 0.8), (25.8, 1.0), (33.4, 1.0), (40.6, 1.0), (47.4, 1.0)])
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

# ================================================================== LATERAL VIEW (local canvas LW x LH, volar left)
LW, LH = 700, 1150
L_RADIUS = [(300, 1150), (297, 960), (288, 880), (270, 810), (256, 772), (272, 764), (305, 776), (350, 782), (398, 772),
            (440, 748), (456, 752), (452, 800), (436, 870), (422, 960), (420, 1150)]
L_LUNATE = [(270, 688), (258, 722), (272, 754), (308, 770), (350, 774), (394, 764), (428, 742), (440, 712), (430, 690),
            (408, 702), (380, 713), (350, 716), (320, 712), (292, 700)]
L_CAPIT = [(302, 652), (314, 690), (350, 708), (388, 690), (400, 652), (394, 604), (390, 560), (402, 500), (410, 446),
           (290, 446), (298, 500), (308, 560), (304, 604)]
L_MC3 = [(296, 438), (404, 438), (392, 400), (378, 330), (376, 150), (384, 60), (316, 60), (324, 150), (322, 330), (308, 400)]
L_SCAPH = [(228, 760), (214, 712), (222, 650), (246, 600), (272, 586), (286, 612), (280, 670), (268, 726), (250, 768)]
LUN_PIVOT = (272, 760)                        # volar-proximal corner of the lunate (it tips volar around here)
CAP_C = (350, 600)                            # a point on the capitate axis

def build_lateral():
    rad = poly_mask(L_RADIUS, LW, LH); lun = poly_mask(L_LUNATE, LW, LH)
    cap = ImageChops.lighter(poly_mask(L_CAPIT, LW, LH), poly_mask(L_MC3, LW, LH))
    sca = poly_mask(L_SCAPH, LW, LH)
    union = ImageChops.lighter(ImageChops.lighter(rad, lun), ImageChops.lighter(cap, sca))
    st = union.filter(ImageFilter.MaxFilter(51)).filter(ImageFilter.GaussianBlur(26))
    soft = volume(st.point(lambda v: min(255, int(v * 1.6))), (64, 98, 140), alpha=0.45, r=18, relief=0.6)
    base = Image.new('RGBA', (LW, LH)); base.alpha_composite(fade_ends(soft))
    base.alpha_composite(fade_ends(bone_xray(rad, XRAY, alpha=0.95, seed=5), 10, 160))
    base.alpha_composite(bone_xray(sca, XRAY, alpha=0.35, seed=8))         # scaphoid overlaps volarly on the lateral
    capl = fade_ends(bone_xray(cap, XRAY, alpha=0.95, seed=9), 120, 10)
    lunl = bone_xray(lun, XRAY, alpha=1.0, seed=7)
    g = Image.new('RGBA', (LW, LH), SKY + (0,)); g.putalpha(lun.filter(ImageFilter.GaussianBlur(5)).point(lambda v: int(v * 0.6)))
    cg = Image.new('RGBA', (LW, LH), WARN + (0,)); cg.putalpha(cap.filter(ImageFilter.GaussianBlur(5)).point(lambda v: int(v * 0.55)))
    return base, lunl, capl, g, cg
LBASE, LLUN, LCAP, LGLOW, CGLOW = build_lateral()

def lat_state(peri, lun):
    """peri 0..1: capitate column moves dorsal (perilunate). lun 0..1: lunate tips volar, capitate re-seats on radius."""
    cdx = 118 * peri * (1 - lun) + 6 * lun
    cdy = 46 * peri * (1 - lun) + 62 * lun
    ang = 78 * lun                                     # degrees, counter-clockwise on screen = tipping volar
    ldx, ldy = -84 * lun, 70 * lun
    return cdx, cdy, ang, ldx, ldy

def rot_about(p, c, ang):
    a = math.radians(-ang)            # PIL rotate(+ang) turns counter-clockwise on screen
    x, y = p[0] - c[0], p[1] - c[1]
    return c[0] + x * math.cos(a) - y * math.sin(a), c[1] + x * math.sin(a) + y * math.cos(a)

_lc = {}
def lateral_img(peri, lun, hl_l, hl_c, s):
    key = (round(peri, 3), round(lun, 3), round(hl_l, 2), round(hl_c, 2), round(s, 3))
    if key in _lc: return _lc[key]
    cdx, cdy, ang, ldx, ldy = lat_state(peri, lun)
    im = LBASE.copy()
    L = LLUN.copy()
    if hl_l > 0:
        g = LGLOW.copy(); g.putalpha(g.getchannel('A').point(lambda v: int(v * hl_l))); L.alpha_composite(g)
    if ang > 0.01:
        L = L.rotate(ang, resample=Image.BICUBIC, center=LUN_PIVOT)
    im.alpha_composite(L.transform(L.size, Image.AFFINE, (1, 0, -ldx, 0, 1, -ldy), resample=Image.BICUBIC))
    C = LCAP.copy()
    if hl_c > 0:
        g = CGLOW.copy(); g.putalpha(g.getchannel('A').point(lambda v: int(v * hl_c))); C.alpha_composite(g)
    im.alpha_composite(C.transform(C.size, Image.AFFINE, (1, 0, -cdx, 0, 1, -cdy), resample=Image.BICUBIC))
    im = shadowed(im)
    if abs(s - 1) > 1e-3: im = im.resize((int(LW * s), int(LH * s)), Image.LANCZOS)
    if len(_lc) > 60: _lc.clear()
    _lc[key] = im
    return im

class Lat:
    def __init__(self, cx, cy, s, peri=0.0, lun=0.0):
        self.cx, self.cy, self.s = cx, cy, s
        self.cdx, self.cdy, self.ang, self.ldx, self.ldy = lat_state(peri, lun)
    def P(self, q):                                      # static (radius) point
        return self.cx - LW * self.s / 2 + q[0] * self.s, self.cy - LH * self.s / 2 + q[1] * self.s
    def C(self, q):                                      # capitate / metacarpal point
        return self.P((q[0] + self.cdx, q[1] + self.cdy))
    def L(self, q):                                      # lunate point
        r = rot_about(q, LUN_PIVOT, self.ang) if self.ang > 0.01 else q
        return self.P((r[0] + self.ldx, r[1] + self.ldy))

def lateral(main, cx, cy, s, a, peri=0.0, lun=0.0, hl_l=0.0, hl_c=0.0):
    if a <= 0: return Lat(cx, cy, s, peri, lun)
    put(main, lateral_img(peri, lun, hl_l, hl_c, s), cx, cy, a)
    return Lat(cx, cy, s, peri, lun)

def dashed(main, glow, p0, p1, col, a, w=5, dash=22, gap=14, grow=1.0):
    if a <= 0: return
    L = math.hypot(p1[0] - p0[0], p1[1] - p0[1]) * grow
    ux, uy = (p1[0] - p0[0]) / max(1e-6, L / grow), (p1[1] - p0[1]) / max(1e-6, L / grow)
    lay = aa_image(W, H); d = ImageDraw.Draw(lay); gd = ImageDraw.Draw(glow)
    s_ = 0.0
    while s_ < L:
        e = min(L, s_ + dash)
        q0 = (p0[0] + ux * s_, p0[1] + uy * s_); q1 = (p0[0] + ux * e, p0[1] + uy * e)
        d.line([q0, q1], fill=col + (int(240 * a),), width=w); gd.line([q0, q1], fill=col + (int(90 * a),), width=w * 3)
        s_ += dash + gap
    main.alpha_composite(lay)

# ================================================================== PA VIEW (from EP39, local canvas DW x DH)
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
# Gilula arcs (PA): I proximal row proximal surfaces, II proximal row distal surfaces, III proximal capitate + hamate
ARC1 = [(232, 650), (290, 690), (350, 694), (410, 711), (455, 703), (490, 676), (540, 671), (566, 652)]
ARC2 = [(282, 562), (318, 606), (350, 626), (400, 598), (440, 594), (470, 612), (515, 590), (560, 592)]
ARC3 = [(338, 548), (350, 578), (380, 596), (410, 588), (440, 568), (478, 590), (520, 586), (552, 562)]
# Mayfield joints (stage I-IV)
JOINTS = [((368, 628), (366, 690), 'I', 'SCAPHOLUNATE'), ((382, 598), (440, 598), 'II', 'CAPITOLUNATE'),
          ((476, 616), (474, 664), 'III', 'LUNOTRIQUETRAL'), ((382, 708), (452, 712), 'IV', 'RADIOLUNATE')]

def build_wrist():
    parts = [RADIUS, ULNA, SCAPHOID, TRIQ, TRAPEZIUM, TRAPEZOID, CAPITATE, HAMATE]
    masks = [poly_mask(p, DW, DH) for p in parts]
    mcm = poly_mask(MC[0], DW, DH, False)
    for p in MC[1:]: mcm = ImageChops.lighter(mcm, poly_mask(p, DW, DH, False))
    masks.append(mcm)
    lu = poly_mask(LUNATE, DW, DH)
    union = lu
    for m in masks: union = ImageChops.lighter(union, m)
    st = union.filter(ImageFilter.MaxFilter(41)).filter(ImageFilter.GaussianBlur(22))
    lay = Image.new('RGBA', (DW, DH))
    lay.alpha_composite(volume(st.point(lambda v: min(255, int(v * 1.6))), (64, 98, 140), alpha=0.45, r=18, relief=0.6))
    for i, m in enumerate(masks): lay.alpha_composite(bone_xray(m, XRAY, alpha=0.9, seed=3 + i))
    pm = Image.new('L', (DW, DH)); ImageDraw.Draw(pm).ellipse((516, 586, 580, 646), fill=255)
    lay.alpha_composite(bone_xray(pm, XRAY, alpha=0.45, seed=40))
    lay.alpha_composite(bone_xray(lu, XRAY, alpha=1.0, seed=77))
    lay = fade_ends(lay)
    glow = Image.new('RGBA', (DW, DH), SKY + (0,)); glow.putalpha(lu.filter(ImageFilter.GaussianBlur(5)).point(lambda v: int(v * 0.6)))
    return shadowed(lay), glow
WRIST, LUGLOW = build_wrist()

_dc = {}
def wrist_img(s, hl):
    key = (round(s, 3), round(hl, 2))
    if key not in _dc:
        im = WRIST.copy()
        if hl > 0:
            g = LUGLOW.copy(); g.putalpha(g.getchannel('A').point(lambda v: int(v * hl))); im.alpha_composite(g)
        _dc[key] = im.resize((int(DW * s), int(DH * s)), Image.LANCZOS) if abs(s - 1) > 1e-3 else im
        if len(_dc) > 50: _dc.clear()
    return _dc[key]

def wp(q, cx, cy, s): return cx - DW * s / 2 + q[0] * s, cy - DH * s / 2 + q[1] * s

def curve(main, glow, pts, col, a, w=6, grow=1.0):
    if a <= 0: return
    pp = catmull(pts, 10, closed=False)
    n = max(2, int(len(pp) * grow))
    lay = aa_image(W, H); ImageDraw.Draw(lay).line(pp[:n], fill=col + (int(245 * a),), width=w, joint='curve')
    ImageDraw.Draw(glow).line(pp[:n], fill=col + (int(100 * a),), width=w * 3)
    main.alpha_composite(lay)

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

def axes(main, glow, lt, a, col_r=GOOD, col_c=GOOD, grow=1.0):
    """radius axis (static) and capitate axis (moves with the capitate)"""
    seg(main, glow, lt.P((359, 1080)), lt.P((359, 700)), col_r, a, 5, grow)
    dashed(main, glow, lt.C((350, 700)), lt.C((350, 300)), col_c, a, 5, grow=grow)

# ================================================================== scenes
def s1(t, main, glow, fx):                                     # HOOK / cover
    a = win(t, 0, 3.4, 0.0, 0.4)
    if a <= 0: return
    put(main, pill("DON'T MISS  #12", 'MontXB', 34, NAVY, SKY + (255,), h=70), W / 2, 400, a * eo(prog(t, 0.0, 0.3)))
    q = eo(prog(t, 0.0, 0.25))
    put(main, fit('Wrist X-ray looks almost normal:', 'MontXB', 46, ICE, 880), W / 2, 488, a * q)
    p = R.eback(prog(t, 0.05, 0.5))
    k1 = fit('SPRAIN OR', 'MontBlack', 112, WHITE, 880)
    k2 = fit('PERILUNATE?', 'MontBlack', 112, SKY, 880)
    for k, y in ((k1, 600), (k2, 718)):
        put(glow, k, W / 2, y, a * 0.3 * clamp(p), clamp(p, 0, 1.2)); put(main, k, W / 2, y, a * clamp(p), clamp(p, 0, 1.2))
    fx['flash'] += 0.2 * math.exp(-((t - 0.45) / 0.08) ** 2)
    q2 = eo(prog(t, 0.5, 1.0))
    put(main, pill('1 IN 4 MISSED AT FIRST', 'MontBlack', 38, NAVY, WARN + (255,), h=76), W / 2, 845 + 20 * (1 - q2), a * q2)
    hq = eo(prog(t, 0.0, 0.3))
    pe = eio(prog(t, 0.4, 1.3))
    lt = lateral(main, 570, 1140, 0.46, a * hq, peri=pe, hl_c=pe)
    axes(main, glow, lt, a * eo(prog(t, 1.0, 1.4)), GOOD, WARN)
    label(main, 'LATERAL', 290, 1110, a * eo(prog(t, 0.6, 1.0)), SKY, 36, 'MontBlack', 3)
    label(main, 'VIEW', 290, 1160, a * eo(prog(t, 0.6, 1.0)), SKY, 36, 'MontBlack', 3)

def s2(t, main, glow, fx):                                     # normal lateral: one column
    a = win(t, 3.3, 11.2, 0.35, 0.4)
    if a <= 0: return
    p = eo(prog(t, 3.4, 3.9))
    put(main, fit('READ THE LATERAL', 'MontBlack', 70, WHITE, 900, track=3), W / 2, 250, a * p, 1, 10 * (1 - p))
    label(main, 'right wrist  ·  lateral  ·  volar left, dorsal right', W / 2, 325, a * eo(prog(t, 3.6, 4.1)), SKY, 30, 'MontXB', 0)
    hl = eo(prog(t, 5.0, 5.6))
    lt = lateral(main, 500, 900 + 20 * (1 - eo(prog(t, 3.6, 4.3))), 0.80, a * eo(prog(t, 3.6, 4.3)), hl_l=hl)
    pointer(main, a * eo(prog(t, 4.4, 4.9)), lt.P((360, 1000)), 800, 1330, 'RADIUS', ICE, 30)
    pointer(main, a * eo(prog(t, 4.8, 5.3)), lt.L((400, 740)), 820, 960, 'LUNATE', SKY, 32)
    pointer(main, a * eo(prog(t, 5.3, 5.8)), lt.C((352, 560)), 820, 760, 'CAPITATE', ICE, 30)
    pointer(main, a * eo(prog(t, 5.6, 6.1)), lt.C((350, 250)), 790, 520, '3RD METACARPAL', ICE, 28)
    pointer(main, a * eo(prog(t, 5.9, 6.4)), lt.P((240, 700)), 170, 600, 'SCAPHOID', ICE, 28)
    g = eio(prog(t, 6.5, 7.4))
    axes(main, glow, lt, a * eo(prog(t, 6.5, 6.8)), GOOD, GOOD, grow=g)
    q = eo(prog(t, 7.4, 7.9))
    if q > 0:
        y = 1520 + 20 * (1 - q)
        put(main, card(880, 210, outline=GOOD + (160,)), XC, y, a * q)
        label(main, 'NORMAL: ONE STRAIGHT COLUMN', XC, y - 45, a * q, WHITE, 40, 'MontBlack', 0)
        put(main, fit('capitate in the lunate cup  ·  lunate on the radius', 'MontXB', 30, SUB, 840), XC, y + 30, a * q)

STATES = [(1.0, 0.0), (1.0, 1.0)]
def s3(t, main, glow, fx):                                     # perilunate vs lunate dislocation
    a = win(t, 11.0, 19.8, 0.35, 0.4)
    if a <= 0: return
    T1 = 11.6; T2 = 15.4
    lun = eio(prog(t, T2, T2 + 1.0))
    peri = eio(prog(t, T1, T1 + 1.0))
    title = 'PERILUNATE DISLOCATION' if t < T2 + 0.4 else 'LUNATE DISLOCATION'
    p = eo(prog(t, 11.1, 11.6)) if t < T2 + 0.4 else eo(prog(t, T2 + 0.4, T2 + 0.8))
    put(main, fit(title, 'MontBlack', 64, WHITE, 900, track=2), W / 2, 250, a * p, 1, 10 * (1 - p))
    sub = 'capitate dorsal to the radius axis' if t < T2 + 0.4 else 'lunate tipped volar, out of the radius'
    label(main, sub, W / 2, 322, a * p, SKY, 32, 'MontXB', 0)
    lt = lateral(main, 500, 880, 0.78, a, peri=peri, lun=lun, hl_l=lun, hl_c=peri * (1 - lun))
    cc = WARN if t < T2 else GOOD
    axes(main, glow, lt, a * eo(prog(t, 11.3, 11.7)), GOOD, cc if lun < 0.5 else GOOD)
    if t < T2:
        pointer(main, a * eo(prog(t, 12.6, 13.0)), lt.C((352, 560)), 840, 640, 'CAPITATE', WARN, 32)
        label(main, 'stays on the radius', 220, 842, a * eo(prog(t, 12.9, 13.3)), SUB, 28, 'MontXB', 0)
        pointer(main, a * eo(prog(t, 12.9, 13.3)), lt.L((350, 745)), 200, 892, 'LUNATE', SKY, 30)
    else:
        pointer(main, a * eo(prog(t, T2 + 1.0, T2 + 1.4)), lt.L((350, 745)), 170, 1060, 'LUNATE', WARN, 32)
        pointer(main, a * eo(prog(t, T2 + 1.2, T2 + 1.6)), lt.C((352, 560)), 840, 640, 'CAPITATE', ICE, 30)
    q = eo(prog(t, 13.4, 13.9))
    if q > 0:
        y = 1500 + 20 * (1 - q)
        k = 1 if t >= T2 + 0.4 else 0
        put(main, card(880, 230, outline=(WARN if k == 0 else SKY) + (160,)), XC, y, a * q)
        if k == 0:
            label(main, 'DORSAL IN 97%', XC, y - 52, a * q, WHITE, 44, 'MontBlack', 1)
            put(main, fit('161 of 166  ·  lunate-capitate joint lost', 'MontXB', 30, SUB, 840), XC, y + 10, a * q)
            label(main, 'Herzberg et al. 1993  ·  Szabo 2008', XC, y + 62, a * q, SKY, 28, 'MontXB', 0)
        else:
            label(main, 'LUNATE INTO THE CARPAL TUNNEL', XC, y - 52, a * q, WHITE, 40, 'MontBlack', 0)
            put(main, fit('volar lunate: median nerve compression', 'MontXB', 30, SUB, 840), XC, y + 10, a * q)
            label(main, 'Frane et al. 2021  ·  Ramponi 2023', XC, y + 62, a * q, SKY, 28, 'MontXB', 0)

def s4(t, main, glow, fx):                                     # PA clues: Gilula arcs + lunate shape
    a = win(t, 19.6, 27.2, 0.35, 0.4)
    if a <= 0: return
    p = eo(prog(t, 19.7, 20.2))
    put(main, fit('THEN THE PA: 3 ARCS', 'MontBlack', 66, WHITE, 900, track=2), W / 2, 250, a * p, 1, 10 * (1 - p))
    label(main, 'normal PA  ·  thumb side left  ·  Gilula 1979', W / 2, 322, a * eo(prog(t, 19.9, 20.4)), SKY, 30, 'MontXB', 0)
    cx, cy, s = 440, 830, 0.86
    put(main, wrist_img(s, eo(prog(t, 23.4, 23.9))), cx, cy + 20 * (1 - eo(prog(t, 19.8, 20.5))), a * eo(prog(t, 19.8, 20.5)))
    P = lambda q: wp(q, cx, cy, s)
    for i, (arc, col, nm, t0) in enumerate([(ARC1, GOOD, 'I', 20.8), (ARC2, GOOD, 'II', 21.6), (ARC3, GOOD, 'III', 22.4)]):
        g = eio(prog(t, t0, t0 + 0.7))
        curve(main, glow, [P(q) for q in arc], col, a * eo(prog(t, t0, t0 + 0.2)), 6, g)
        if g > 0.9:
            ex = P(arc[-1]); py = (955, 885, 815)[i]
            seg(main, glow, (ex[0] + 6, ex[1]), (712, py), GOOD, a, 3)
            put(main, fixed_pill(nm, 30, NAVY, GOOD, 84, 48), 756, py, a)
    label(main, 'smooth arcs = normal', 300, 1310, a * eo(prog(t, 23.0, 23.4)), GOOD, 32, 'MontBlack', 0)
    pointer(main, a * eo(prog(t, 23.4, 23.8)), P((420, 660)), 150, 1030, 'LUNATE', SKY, 30)
    # lunate shape cards
    q = eo(prog(t, 24.0, 24.5))
    if q > 0:
        y = 1500 + 20 * (1 - q)
        for j, (nm, sub_, col, shape) in enumerate([('QUADRANGULAR', 'normal', GOOD, 'q'), ('TRIANGULAR', 'perilunate', WARN, 't')]):
            x = 285 + j * 450
            put(main, card(420, 230, outline=col + (170,)), x, y, a * q)
            lay = aa_image(W, H); d = ImageDraw.Draw(lay)
            if shape == 'q':
                pts = [(x - 150, y - 70), (x - 92, y - 78), (x - 82, y - 10), (x - 100, y + 50), (x - 160, y + 44), (x - 168, y - 12)]
            else:
                pts = [(x - 128, y - 86), (x - 80, y + 44), (x - 176, y + 44)]
            d.polygon(pts, fill=col + (int(220 * a * q),))
            main.alpha_composite(lay)
            put(main, fit(nm, 'MontBlack', 30, WHITE, 250), x + 66, y - 30, a * q)
            label(main, sub_, x + 66, y + 22, a * q, col, 30, 'MontXB', 0)
        put(main, fit('perilunate PA: carpus foreshortened  ·  Szabo 2008', 'MontXB', 30, SUB, 860), XC, 1660, a * q)

_mc = {}
def mayfield_crop(lay, s):
    if 'im' not in _mc:
        im = lay.crop((int(160 * s), int(420 * s), int(630 * s), int(840 * s)))
        w, h = im.size
        m = Image.new('L', (w, h)); ImageDraw.Draw(m).ellipse((60, 110, w - 60, h - 110), fill=255)
        m = m.filter(ImageFilter.GaussianBlur(55))
        im.putalpha(ImageChops.multiply(im.getchannel('A'), m)); _mc['im'] = im
    return _mc['im']

def s5(t, main, glow, fx):                                     # Mayfield stages I-IV
    a = win(t, 27.0, 34.8, 0.35, 0.4)
    if a <= 0: return
    p = eo(prog(t, 27.1, 27.6))
    put(main, fit('MAYFIELD STAGES I–IV', 'MontBlack', 66, WHITE, 900, track=2), W / 2, 250, a * p, 1, 10 * (1 - p))
    label(main, 'extension + ulnar deviation + intercarpal supination', W / 2, 322, a * eo(prog(t, 27.3, 27.8)), SKY, 29, 'MontXB', 0)
    cx, cy, s = 330, 700, 1.15
    lay = wrist_img(s, 0.0)
    # crop the carpus region so it fits on the left half
    put(main, mayfield_crop(lay, s), 330, 760, a * eo(prog(t, 27.2, 27.8)))
    def P(q): return 330 - (470 * s) / 2 + (q[0] - 160) * s, 760 - (420 * s) / 2 + (q[1] - 420) * s
    for i, (j0, j1, num, nm) in enumerate(JOINTS):
        t0 = 28.0 + 1.1 * i
        g = eio(prog(t, t0, t0 + 0.5))
        if g <= 0: continue
        seg(main, glow, P(j0), P(j1), WARN, a * (0.85 + 0.15 * math.sin(t * 6)), 9, g)
        y = 1080 + i * 120
        put(main, card(880, 104, outline=WARN + (int(150 * g),)), XC, y, a * g)
        put(main, fixed_pill(num, 34, NAVY, WARN, 110, 60), 150, y, a * g)
        lab = fit(nm, 'MontBlack', 38, WHITE, 560); put(main, lab, 220 + lab.width / 2, y, a * g)
        mid = P(((j0[0] + j1[0]) / 2, (j0[1] + j1[1]) / 2))
        lx = {0: mid[0] - 60, 1: mid[0], 2: mid[0] + 60, 3: mid[0]}[i]
        ly = {0: mid[1], 1: mid[1] - 52, 2: mid[1], 3: mid[1] + 54}[i]
        put(main, pill(num, 'MontBlack', 28, NAVY, WARN + (255,), padx=12, h=44), lx, ly, a * g)
    q = eo(prog(t, 28.0, 28.4))
    label(main, 'progressive', 800, 560, a * q, SUB, 30, 'MontXB', 0)
    label(main, 'perilunar', 800, 604, a * q, SUB, 30, 'MontXB', 0)
    label(main, 'instability', 800, 648, a * q, SUB, 30, 'MontXB', 0)
    q = eo(prog(t, 31.6, 32.0))
    label(main, 'IV =', 800, 740, a * q, WARN, 30, 'MontBlack', 0)
    label(main, 'lunate dislocation', 800, 784, a * q, WARN, 30, 'MontBlack', 0)
    label(main, 'Mayfield et al. 1980  ·  32 cadaver wrists', XC, 1600, a * eo(prog(t, 28.2, 28.6)), SKY, 28, 'MontXB', 0)

def s6(t, main, glow, fx):                                     # Herzberg: missed in 25%, delay hurts
    a = win(t, 34.6, 41.8, 0.35, 0.4)
    if a <= 0: return
    label(main, '166 PERILUNATE INJURIES', W / 2, 255, a * eo(prog(t, 34.7, 35.2)), WHITE, 56, 'MontBlack', 1)
    label(main, '7 centres  ·  Herzberg et al. J Hand Surg Am 1993', W / 2, 330, a * eo(prog(t, 34.9, 35.4)), SKY, 30, 'MontXB', 0)
    # 1-in-4 icon grid: 20 wrists, 5 coral
    q = eo(prog(t, 35.3, 35.8))
    if q > 0:
        lay = aa_image(W, H); d = ImageDraw.Draw(lay)
        for i in range(20):
            r_, c_ = divmod(i, 5)
            x = 250 + c_ * 145; y = 470 + r_ * 120
            gi = eo(prog(t, 35.3 + 0.04 * i, 35.6 + 0.04 * i))
            col = WARN if (i % 4 == 3 and t > 36.6) else SKY
            d.ellipse((x - 42 * gi, y - 42 * gi, x + 42 * gi, y + 42 * gi), fill=col + (int(225 * a * q),))
            if col == WARN and gi > 0.5: cross(d, x, y, 40, NAVY, a * q, 8)
            elif gi > 0.5: check(d, x, y, 40, NAVY, a * q, 8)
        main.alpha_composite(lay)
    pk = R.eback(prog(t, 36.8, 37.3))
    if pk > 0:
        big = fit('25% MISSED AT FIRST', 'MontBlack', 76, WARN, 900)
        put(glow, big, XC, 1000, a * 0.3 * clamp(pk), clamp(pk, 0, 1.2)); put(main, big, XC, 1000, a * clamp(pk), clamp(pk, 0, 1.2))
        label(main, '41 of 166 not diagnosed initially', XC, 1075, a * eo(prog(t, 37.1, 37.5)), ICE, 32, 'MontXB', 0)
    q = eo(prog(t, 38.0, 38.5))
    if q > 0:
        y = 1300 + 20 * (1 - q)
        put(main, card(880, 300, outline=SKY + (150,)), XC, y, a * q)
        label(main, 'DELAY AND OPEN INJURY', XC, y - 95, a * q, WHITE, 42, 'MontBlack', 0)
        label(main, 'worsened clinical results', XC, y - 40, a * q, SUB, 30, 'MontXB', 0)
        label(main, 'even treated early:', XC, y + 30, a * q, ICE, 30, 'MontXB', 0)
        label(main, '56% post-traumatic arthritis', XC, y + 88, a * q, WARN, 40, 'MontBlack', 0)
    label(main, 'transscaphoid fracture-dislocations: 61% of the series', XC, 1560, a * eo(prog(t, 38.6, 39.0)), SUB, 28, 'MontXB', 0)

TIPS = [('Read the lateral first', 'CAPITATE IN LUNATE, LUNATE ON RADIUS', 'Ramponi 2023  ·  Szabo 2008'),
        ('Then trace the 3 arcs on the PA', 'TRIANGULAR LUNATE ON THE PA: LOOK AGAIN', 'Gilula 1979  ·  Szabo 2008'),
        ('Reduce today, fix early', 'EMERGENT CLOSED REDUCTION, THEN ORIF', '6+ weeks: worst outcomes  ·  van der Oest 2022')]
def s7(t, main, glow, fx):
    a = win(t, 41.6, 48.2, 0.4, 0.4)
    if a <= 0: return
    label(main, 'TIPS  &  TRICKS', W / 2, 300, a * eo(prog(t, 41.7, 42.2)), SKY, 56, 'MontBlack', 6)
    for i, (h_, sub, ref) in enumerate(TIPS):
        t0 = 42.2 + 1.6 * i; q = eo(prog(t, t0, t0 + 0.5))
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
    big = fit('READ THE LATERAL', 'MontBlack', 104, WHITE, 880)
    put(glow, big, XC, 420, a * 0.35 * clamp(p), clamp(p, 0, 1.2)); put(main, big, XC, 420, a * clamp(p), clamp(p, 0, 1.2))
    label(main, 'capitate, lunate, radius: one column', XC, 520, a * eo(prog(t, 48.7, 49.2)), GOOD, 40, 'MontBlack', 0)
    put(main, fit('1 in 4 perilunate injuries is missed at first', 'MontXB', 32, ICE, 860), XC, 590, a * eo(prog(t, 49.0, 49.5)))
    q = eo(prog(t, 49.4, 50.0))
    refs = ['Herzberg G, et al. J Hand Surg Am 1993;18(5):768–79', 'Mayfield JK, et al. J Hand Surg Am 1980;5(3):226–41',
            'Szabo RM. J Hand Surg Am 2008;33(9):1645–54', 'Gilula LA. AJR Am J Roentgenol 1979;133(3):503–17',
            'van der Oest MJW, et al. J Wrist Surg 2022;11(2):164–76', 'Frane N, et al. 2021  ·  Ramponi DR, et al. 2023']
    put(main, card(900, 450, fill=(24, 44, 70, 160), outline=SKY + (80,)), XC, 900, a * q)
    for i, r_ in enumerate(refs):
        put(main, fit(r_, 'MontXB', 29, ICE, 840), XC, 720 + i * 70, a * q)
    label(main, 'Save it  ·  Share it with a colleague', XC, 1230, a * eo(prog(t, 50.0, 50.6)), WHITE, 38, 'MontXB', 1)

SCENES = [s1, s2, s3, s4, s5, s6, s7, s8]
if __name__ == '__main__':
    main_cli(TL, SCENES, hook_end=2.8, resume=3.4)
