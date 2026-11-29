"""Orthojets EP25 - DON'T MISS #9 - Newborn hip exam normal: DDH ruled out? Ortolani, Barlow and the Graf alpha angle.
Sources (verified on PubMed abstracts / metadata, 2026-11-28; PubMed is the only verification source):
  Singh A, Wade RG, Metcalfe D, Perry DC. Does This Infant Have a Dislocated Hip? The Rational Clinical Examination
    Systematic Review. JAMA 2024;331(18):1576-85. PMID 38619828, doi 10.1001/jama.2024.2404.
    9 studies, infants aged 3 months or younger, reference = diagnostic hip ultrasound (Graf method).
    Prevalence of a dislocated hip (5 studies, 37,859 hips) 0.94%.
    Barlow + Ortolani (8 studies, 44,827 hips): sensitivity 46% (26-67), specificity 99.1% (97.9-99.6),
    positive LR 52 (21-127), negative LR 0.55 (0.37-0.82).
    Limited hip abduction (3 studies, 22,472 hips): sensitivity 13%, specificity 97%, LR+ 3.6 (0.72-18), LR- 0.91.
    Clicking sound (1 study, 13,096 hips): sensitivity 13%, specificity 92%, LR+ 1.6 (0.91-2.8), LR- 0.95.
    Conclusion: a positive Barlow/Ortolani is the finding most associated with a dislocated hip; limited abduction
    or a click had no clear diagnostic utility.
  Aydin S et al. Diagnostics (Basel) 2024;14(20):2317. PMID 39451640, doi 10.3390/diagnostics14202317.
    Graf: type 1 hips = alpha angle exceeding 60 degrees; type 2 = 50 to 59 degrees (type 1 = mature).
  Chen YP et al. Biomed J 2024;47(2):100614. PMID 37308078, doi 10.1016/j.bj.2023.100614.
    Graf method: alpha angle under 60 degrees = abnormal hip; under 50 degrees = dysplastic hip.
  Novais EN et al. Higher Pavlik harness treatment failure is seen in Graf type IV Ortolani-positive hips in males.
    Clin Orthop Relat Res 2016;474(8):1847-54. PMID 26975383, doi 10.1007/s11999-016-4776-5.
    Graf type IV = dislocated hip with alpha angle less than 43 degrees and labrum displaced downward.
    215 hips: Pavlik failed in 27% (21/78) Ortolani-positive, 8% (6/77) dysplastic, 5% (3/60) Barlow-positive.
    Independent predictors of failure in Ortolani-positive hips: male sex (OR 6.9), Graf type IV (OR 4.4).
    Ultrasound should be part of the initial assessment of Ortolani-positive hips.
  Tan SHS et al. Orthop Traumatol Surg Res 2024;110(4):103796. PMID 38081355, doi 10.1016/j.otsr.2023.103796.
    164 at-risk infants with a NORMAL Ortolani/Barlow: 32 (19.5%) abnormal on ultrasound. Breech position was the only
    significant risk factor for a false-negative exam; ultrasound recommended for all breech infants even with a normal exam.
  Jari S, Paton RW, Srinivasan MS. J Bone Joint Surg Br 2002;84(1):104-7. PMID 11837813, doi 10.1302/0301-620x.84b1.11418.
    Unilateral limitation of hip abduction: specific (90%) and reasonably sensitive (70%); present in 7 of 8 'late'
    dislocated hips seen after 6 months; in an infant over 3 to 4 months it makes further investigation essential.
  Diagrams (labelled schematics):
    A) infant pelvis + both hips, AP (front) view; patient's right hip on the viewer's left. Femoral heads cartilaginous.
       Barlow = adduct + push posteriorly -> the head dislocates (shown superolateral, as on an AP view).
       Ortolani = abduct + lift the greater trochanter -> the head reduces back into the acetabulum ('clunk').
       Exam is done with the hip flexed 90 degrees (stated on screen; the AP drawing is a schematic).
       Ultrasound intro: probe on the lateral side of the right hip (Graf coronal plane).
    B) Graf coronal ultrasound plane, right hip, cranial up, lateral on the viewer's left: straight lateral ilium =
       baseline; bony roof line from the lower limb of the ilium to the bony rim; alpha = angle between baseline and
       bony roof line. Femoral head = hypoechoic cartilage; cartilaginous roof + labrum lateral over the head.
"""
import os, sys, math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageChops
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'kit'))
from ep_common import *

TL = Timeline(49.5, [(8.4, 1.4), (12.6, 1.2), (18.6, 1.6), (21.2, 1.0), (29.4, 1.8), (36.2, 1.4), (42.6, 1.6),
                     (48.2, 0.8)])

SS = 2
XC = 515
XRAY = (170, 210, 242)
CART = (128, 160, 196)          # hyaline cartilage tint
def lerp(a, b, r): return a + (b - a) * r

def fit(txt, font, size, col, maxw, track=0):
    im = tl(txt, font, size, col, track=track)
    while im.width > maxw and size > 28:
        size -= 2; im = tl(txt, font, size, col, track=track)
    return im

def catmull(pts, n=10):
    P = pts + pts[:3]; out = []
    for i in range(len(pts)):
        p0, p1, p2, p3 = pts[i - 1], P[i], P[i + 1], P[i + 2]
        for k in range(n):
            t = k / n; t2, t3 = t * t, t ** 3
            out.append(tuple(0.5 * (2 * p1[j] + (-p0[j] + p2[j]) * t + (2 * p0[j] - 5 * p1[j] + 4 * p2[j] - p3[j]) * t2 +
                                    (-p0[j] + 3 * p1[j] - 3 * p2[j] + p3[j]) * t3) for j in range(2)))
    return out

def mask_of(w, h, fn):
    big = Image.new('L', (w * SS, h * SS)); fn(ImageDraw.Draw(big), SS)
    return big.resize((w, h), Image.LANCZOS)

def pointer(main, a, tip, lx, ly, txt, col=ICE, size=30):
    if a <= 0: return
    lay = aa_image(W, H); d = ImageDraw.Draw(lay)
    lab = tl(txt, 'MontXB', size, col, track=2)
    ex = lx - lab.width / 2 + 14 if lx > tip[0] else lx + lab.width / 2 - 14
    d.line([tip, (ex, ly)], fill=ICE + (int(210 * a),), width=3)
    d.ellipse((tip[0] - 6, tip[1] - 6, tip[0] + 6, tip[1] + 6), fill=ICE + (int(255 * a),))
    main.alpha_composite(lay); put(main, lab, lx, ly, a)

def curved_arrow(d, pts, col, a, w=8):
    d.line(pts, fill=col + (int(255 * a),), width=w, joint='curve')
    (x0, y0), (x1, y1) = pts[-2], pts[-1]
    ang = math.atan2(y1 - y0, x1 - x0); L = 30
    d.polygon([(x1 + math.cos(ang) * 8, y1 + math.sin(ang) * 8),
               (x1 - math.cos(ang - 0.5) * L, y1 - math.sin(ang - 0.5) * L),
               (x1 - math.cos(ang + 0.5) * L, y1 - math.sin(ang + 0.5) * L)], fill=col + (int(255 * a),))

# ================================================================== A) baby pelvis + both hips, AP (front) view
# Patient's RIGHT hip is on the viewer's LEFT (radiographic convention). Infant femoral heads are cartilage (drawn soft).
PW, PH = 900, 980
SOCK = (235, 480)               # right acetabulum centre (viewer's left)
HRA = 50                        # femoral head radius
_HEMI = [(398, 175), (330, 110), (240, 70), (140, 75), (75, 120), (60, 190), (90, 265), (150, 330), (180, 382),
         (158, 432), (160, 535), (190, 605), (222, 662), (270, 697), (330, 697), (385, 668), (430, 640), (440, 585),
         (415, 555), (365, 505), (335, 430), (345, 340), (375, 262), (396, 210)]
_SAC = [(398, 168), (450, 148), (502, 168), (514, 260), (496, 360), (470, 432), (450, 462), (430, 432), (404, 360), (386, 260)]
def _mir(pts): return [(PW - x, y) for x, y in pts]

_pel = None
def pelvis_layer():
    global _pel
    if _pel is not None: return _pel
    def hemis(d, s):
        for pts in (_HEMI, _mir(_HEMI)):
            d.polygon([(x * s, y * s) for x, y in catmull(pts, 10)], fill=255)
        for cx in (SOCK[0], PW - SOCK[0]):                                   # acetabular sockets
            r = HRA + 9; d.ellipse(((cx - r) * s, (SOCK[1] - r) * s, (cx + r) * s, (SOCK[1] + r) * s), fill=0)
        for cx in (305, PW - 305):                                           # obturator foramina
            d.ellipse(((cx - 48) * s, (598 - 38) * s, (cx + 48) * s, (598 + 38) * s), fill=0)
    def sac(d, s):
        d.polygon([(x * s, y * s) for x, y in catmull(_SAC, 10)], fill=255)
        for y in (215, 268, 320, 368):                                       # sacral foramina
            for x in (427, 473):
                d.ellipse(((x - 9) * s, (y - 8) * s, (x + 9) * s, (y + 8) * s), fill=0)
    hm = mask_of(PW, PH, hemis); sm = mask_of(PW, PH, sac)
    lay = Image.new('RGBA', (PW, PH))
    lay.alpha_composite(bone_xray(sm, XRAY, alpha=0.85, seed=41))
    lay.alpha_composite(bone_xray(hm, XRAY, alpha=0.96, seed=42))
    # cartilage lining of each socket (dark ring = joint)
    def lin(d, s):
        for cx in (SOCK[0], PW - SOCK[0]):
            r1, r0 = HRA + 9, HRA + 3
            d.ellipse(((cx - r1) * s, (SOCK[1] - r1) * s, (cx + r1) * s, (SOCK[1] + r1) * s), fill=255)
            d.ellipse(((cx - r0) * s, (SOCK[1] - r0) * s, (cx + r0) * s, (SOCK[1] + r0) * s), fill=0)
    lay.alpha_composite(volume(mask_of(PW, PH, lin), CART, alpha=0.9, r=3))
    _pel = lay
    return lay

def _femur_mask(hx, hy):
    """right femur (viewer's left) with the head centre at (hx, hy), neutral position"""
    nd = (-0.75, 0.66)                         # neck: inferolateral
    gx, gy = hx + nd[0] * 105, hy + nd[1] * 105
    def fem(d, s):
        w = 30; px, py = -nd[1] * w, nd[0] * w
        d.polygon([((hx + px) * s, (hy + py) * s), ((gx + px * 1.3) * s, (gy + py * 1.3) * s),
                   ((gx - px * 1.3) * s, (gy - py * 1.3) * s), ((hx - px) * s, (hy - py) * s)], fill=255)
        d.ellipse(((gx - 44) * s, (gy - 46) * s, (gx + 40) * s, (gy + 40) * s), fill=255)      # greater trochanter
        sx0, sx1 = gx + 8, gx + 52
        d.polygon([((sx0 - 32) * s, gy * s), ((sx0 + 34) * s, gy * s), ((sx1 + 32) * s, (PH + 60) * s),
                   ((sx1 - 32) * s, (PH + 60) * s)], fill=255)                                  # shaft, slightly medial below
        d.ellipse(((gx + 34) * s, (gy + 60) * s, (gx + 70) * s, (gy + 96) * s), fill=255)      # lesser trochanter
    return mask_of(PW, PH, fem)

_fc = {}
def femur_layer(du, ang, side=0):
    """du: 0 in socket .. 1 dislocated (superolateral); ang: + adduct, - abduct (degrees)"""
    k = (round(du * 10), round(ang), side)
    if k in _fc: return _fc[k]
    r = k[0] / 10; ang = k[1]
    hx, hy = SOCK[0] - 92 * r, SOCK[1] - 78 * r
    fm = _femur_mask(hx, hy).rotate(ang, resample=Image.BICUBIC, center=(hx, hy))
    yy = np.arange(PH, dtype=np.float32)[:, None]
    fm = Image.fromarray((np.asarray(fm, np.float32) * np.clip((PH - 6 - yy) / 140.0, 0, 1)).astype(np.uint8))
    hm = mask_of(PW, PH, lambda d, s: d.ellipse(((hx - HRA) * s, (hy - HRA) * s, (hx + HRA) * s, (hy + HRA) * s), fill=255))
    fm = ImageChops.subtract(fm, hm.filter(ImageFilter.MaxFilter(5)))
    edge = ImageChops.subtract(ImageChops.lighter(fm, hm).filter(ImageFilter.MaxFilter(7)), ImageChops.lighter(fm, hm)).filter(ImageFilter.GaussianBlur(1.5))
    lay = Image.new('RGBA', (PW, PH))
    lay.alpha_composite(volume(edge, (10, 22, 40), alpha=0.75, r=2, relief=0.1))
    lay.alpha_composite(bone_xray(fm, (196, 226, 250), alpha=0.97, seed=43))
    hs = hm.filter(ImageFilter.GaussianBlur(3))
    lay.alpha_composite(volume(hs, (186, 214, 240), alpha=0.9, r=24, relief=0.45))          # cartilaginous head (soft)
    if side: lay = lay.transpose(Image.FLIP_LEFT_RIGHT)
    _fc[k] = (lay, (hx, hy))
    return _fc[k]

_pc = {}
def pelvis_full(du, ang):
    k = (round(du * 10), round(ang))
    if k in _pc: return _pc[k]
    lay = Image.new('RGBA', (PW, PH))
    fl, hc = femur_layer(du, ang)
    lay.alpha_composite(pelvis_layer())
    lay.alpha_composite(femur_layer(0, 0, side=1)[0])
    lay.alpha_composite(fl)
    pad = 40
    big = Image.new('RGBA', (PW + 2 * pad, PH + 2 * pad)); big.alpha_composite(lay, (pad, pad))
    big = drop_shadow(big, dx=10, dy=16, blur=14, opacity=0.55)
    _pc[k] = (big, hc)
    return _pc[k]

_ps = {}
def pelvis_draw(main, cx, cy, sc, a, du=0.0, ang=0.0):
    """draw the pelvis centred at (cx, cy) with scale sc; returns P(x, y) mapping layer -> screen and the head centre"""
    big, hc = pelvis_full(du, ang)
    k = (round(du * 10), round(ang), round(sc, 3))
    if k not in _ps:
        _ps[k] = big.resize((int(big.width * sc), int(big.height * sc)), Image.LANCZOS) if abs(sc - 1) > 1e-3 else big
    put(main, _ps[k], cx, cy, a)
    P = lambda x, y: (cx + (x - PW / 2) * sc, cy + (y - PH / 2) * sc)
    return P, P(*hc)

# ================================================================== B) Graf ultrasound, coronal
UW, UH = 820, 760
BX, RY = 470, 300               # baseline x (lateral ilium), bony rim y  (layer coords)
_us_bg = None
def us_fan():
    global _us_bg
    if _us_bg is not None: return _us_bg
    rng = np.random.default_rng(5)
    sp = rng.random((UH // 3, UW // 3)).astype(np.float32)
    sp = np.asarray(Image.fromarray((sp * 255).astype(np.uint8)).resize((UW, UH), Image.BICUBIC), np.float32) / 255
    fan = mask_of(UW, UH, lambda d, s: d.pieslice(((UW / 2 - 900) * s, (-560) * s, (UW / 2 + 900) * s, (1240) * s),
                                                   65, 115, fill=255))
    fan = mask_of(UW, UH, lambda d, s: d.rounded_rectangle((10 * s, 10 * s, (UW - 10) * s, (UH - 10) * s), 40 * s, fill=255))
    f = np.asarray(fan, np.float32) / 255
    g = 20 + 26 * sp
    rgb = np.stack([g * 0.55 + 6, g * 0.75 + 14, g * 1.0 + 28], -1)
    _us_bg = Image.fromarray(np.dstack([rgb, f * 235]).clip(0, 255).astype(np.uint8), 'RGBA')
    return _us_bg

_usc = {}
def us_image(alpha_deg, disloc=0.0):
    """Graf plane schematic for a given alpha; disloc 0..1 moves the head lateral/up and the labrum down (type IV)"""
    k = (round(alpha_deg), round(disloc * 4) / 4)
    if k in _usc: return _usc[k]
    al = math.radians(k[0]); dz = k[1]
    ux, uy = math.sin(al), math.cos(al)                  # roof direction from the rim, medial-down
    L = 215
    lx, ly = BX + ux * L, RY + uy * L                    # lower limb of the ilium (end of the bony roof)
    hr = 145
    nx_, ny_ = -math.cos(al), math.sin(al)               # normal pointing away from the bone (toward the head)
    want = 40 - (66 - k[0]) * 3.0                        # head centre medial to the baseline (coverage falls with alpha)
    sd = (want + math.cos(al) * (hr + 8)) / ux
    hcx0, hcy0 = BX + ux * sd + nx_ * (hr + 8), RY + uy * sd + ny_ * (hr + 8)
    hcx = lerp(hcx0, BX - 150, dz); hcy = lerp(hcy0, RY + 30, dz)
    TH = 26
    def ilium(d, s):                                     # bright bone echo: lateral ilium + bony roof (thick strip)
        d.polygon([((BX - 4) * s, 0), ((BX + TH) * s, 0), ((BX + TH) * s, (RY - 10) * s),
                   ((lx + TH * 0.9) * s, (ly - TH) * s), ((lx + 8) * s, (ly + 6) * s), ((BX - 4) * s, (RY + 8) * s)], fill=255)
    def shadow(d, s):                                    # acoustic shadow medial to the bone
        d.polygon([((BX + TH) * s, 0), (UW * s, 0), (UW * s, UH * s), ((lx + 30) * s, UH * s),
                   ((lx + TH) * s, (ly - TH) * s), ((BX + TH) * s, (RY - 10) * s)], fill=255)
    im_ = mask_of(UW, UH, ilium)
    yy = np.arange(UH, dtype=np.float32)[:, None]
    im_ = Image.fromarray((np.asarray(im_, np.float32) * np.clip((yy - 12) / 90.0, 0, 1)).astype(np.uint8))
    shm = mask_of(UW, UH, shadow).filter(ImageFilter.GaussianBlur(10))
    shm = ImageChops.multiply(shm, us_fan().getchannel('A').point(lambda v: 255 if v > 0 else 0))
    hm = mask_of(UW, UH, lambda d, s: d.ellipse(((hcx - hr) * s, (hcy - hr) * s, (hcx + hr) * s, (hcy + hr) * s), fill=255))
    # cartilaginous roof + labrum: hugs the head from the bony rim laterally; type IV: pushed down medial to the head
    if dz < 0.5:
        a0 = math.atan2(RY - hcy, BX - hcx); a1 = math.radians(196)
        if a0 < 0: a0 += 2 * math.pi
        arc_in = [(hcx + (hr + 2) * math.cos(lerp(a0, a1, i / 10)), hcy + (hr + 2) * math.sin(lerp(a0, a1, i / 10))) for i in range(11)]
        arc_out = [(hcx + (hr + 30 - 22 * i / 10) * math.cos(lerp(a0, a1, i / 10)), hcy + (hr + 30 - 22 * i / 10) * math.sin(lerp(a0, a1, i / 10))) for i in range(11)]
        poly = [(BX + 6, RY - 4)] + arc_out + arc_in[::-1]
        tip_x, tip_y = arc_out[-1]
    else:
        tip_x, tip_y = BX + 10, RY + 165
        poly = [(BX + 6, RY - 6), (BX - 30, RY - 30), (BX - 6, RY + 80), (tip_x, tip_y), (BX + 30, RY + 60)]
    rm = mask_of(UW, UH, lambda d, s: d.polygon([(x * s, y * s) for x, y in poly], fill=255))
    rm = ImageChops.subtract(rm, hm)
    lay = Image.new('RGBA', (UW, UH))
    lay.alpha_composite(us_fan())
    lay.alpha_composite(volume(shm, (6, 12, 22), alpha=0.75, r=4, relief=0.1))
    lay.alpha_composite(volume(hm, (40, 62, 92), alpha=0.95, r=30, relief=0.5))                # hypoechoic cartilage head
    # ossific speckle inside the head (subtle)
    lay.alpha_composite(volume(rm, (165, 192, 222), alpha=0.95, r=8, relief=0.6))
    lay.alpha_composite(bone_xray(im_, (232, 240, 250), alpha=0.95, seed=31))                  # bright bone echo
    _usc[k] = (lay, (lx, ly), (hcx, hcy, hr), (tip_x, tip_y))
    return _usc[k]

def us_draw(main, glow, ox, oy, a, alpha_deg, disloc=0.0, lines=1.0, col=None, show_angle=1.0):
    lay, (lx, ly), (hcx, hcy, hr), tip = us_image(alpha_deg, disloc)
    pad = 40
    big = Image.new('RGBA', (UW + 2 * pad, UH + 2 * pad)); big.alpha_composite(lay, (pad, pad))
    big = drop_shadow(big, dx=10, dy=16, blur=14, opacity=0.5)
    put(main, big, ox + UW / 2, oy + UH / 2, a)
    if lines <= 0: return (lx, ly), tip
    col = col or SKY
    ov = aa_image(W, H); d = ImageDraw.Draw(ov); A = int(255 * a * lines)
    P = lambda x, y: (ox + x, oy + y)
    d.line([P(BX, 20), P(BX, UH - 30)], fill=WHITE + (A,), width=5)                            # baseline
    ex = BX + (lx - BX) * 1.35; ey = RY + (ly - RY) * 1.35
    bx0 = BX - (lx - BX) * 0.55; by0 = RY - (ly - RY) * 0.55
    d.line([P(bx0, by0), P(ex, ey)], fill=col + (A,), width=6)                                # bony roof line
    if show_angle > 0:
        r = 120; A2 = int(255 * a * lines * show_angle)
        box = [P(BX - r, RY - r), P(BX + r, RY + r)]
        a_end = 90 - math.degrees(math.radians(alpha_deg)) if False else 90 - alpha_deg
        d.arc([box[0], box[1]], start=a_end, end=90, fill=col + (A2,), width=7)
        mx = BX + math.sin(math.radians(alpha_deg / 2)) * (r + 46)
        my = RY + math.cos(math.radians(alpha_deg / 2)) * (r + 46)
    main.alpha_composite(ov)
    if show_angle > 0:
        put(main, rich([('α', 'DejaVuB', col)], 54), ox + mx, oy + my, a * lines * show_angle)
    return (lx, ly), tip

# ================================================================== scenes
def s1(t, main, glow, fx):                                     # HOOK / cover
    a = win(t, 0, 3.4, 0.0, 0.4)
    if a <= 0: return
    put(main, pill("DON'T MISS  #9", 'MontXB', 34, NAVY, SKY + (255,), h=70), W / 2, 420, a * eo(prog(t, 0.0, 0.3)))
    q = eo(prog(t, 0.0, 0.25))
    put(main, fit('Newborn hip exam normal: DDH ruled out?', 'MontXB', 44, ICE, 900), W / 2, 520, a * q)
    p = R.eback(prog(t, 0.05, 0.5))
    k1 = fit('46%', 'MontBlack', 200, WHITE, 880)
    put(glow, k1, W / 2, 685, a * 0.3 * clamp(p), clamp(p, 0, 1.2)); put(main, k1, W / 2, 685, a * clamp(p), clamp(p, 0, 1.2))
    fx['flash'] += 0.2 * math.exp(-((t - 0.45) / 0.08) ** 2)
    p2 = R.eback(prog(t, 0.2, 0.65))
    put(main, fit('ORTOLANI + BARLOW SENSITIVITY', 'MontBlack', 50, SKY, 880, track=1), W / 2, 850, a * clamp(p2), clamp(p2, 0, 1.2))
    q = eo(prog(t, 0.6, 1.1))
    put(main, fit('the exam misses over half of dislocated hips', 'MontXB', 40, WHITE, 880), W / 2, 935 + 20 * (1 - q), a * q)
    hq = eo(prog(t, 0.0, 0.35))
    u = eio(prog(t, 0.3, 1.4))
    P, hc = pelvis_draw(main, W / 2, 1345 + 20 * (1 - hq), 0.56, a * hq, u, 8 * u)
    ra = a * eo(prog(t, 1.2, 1.6))
    if ra > 0:
        d = ImageDraw.Draw(main); r = 46
        d.ellipse((hc[0] - r, hc[1] - r, hc[0] + r, hc[1] + r), outline=WARN + (int(255 * ra),), width=5)
        pointer(main, ra, (hc[0] - r * 0.7, hc[1] - r * 0.7), 182, hc[1] - 110, 'RIGHT HIP', WARN, 30)
        label(main, 'DISLOCATED', 182, hc[1] - 68, ra, WARN, 30, 'MontBlack', 2)

def s2(t, main, glow, fx):                                     # centrepiece A: baby pelvis, Barlow then Ortolani
    a = win(t, 3.3, 12.9, 0.35, 0.45)
    if a <= 0: return
    p = eo(prog(t, 3.4, 3.9))
    put(main, tl('BARLOW & ORTOLANI', 'MontBlack', 62, WHITE, track=2), XC, 262, a * p, 1, 10 * (1 - p))
    label(main, "baby's pelvis and hips  ·  front view", XC, 335, a * eo(prog(t, 3.6, 4.1)), SKY, 34, 'MontXB', 0)
    # Barlow: adduct + push -> out (5.6-7.2) ; Ortolani: abduct + lift -> back in (9.6-10.6)
    out_ = eio(prog(t, 5.6, 7.2)); back = eio(prog(t, 9.6, 10.6))
    du = out_ * (1 - back)
    ang = 10 * eio(prog(t, 5.2, 6.0)) * (1 - eio(prog(t, 8.8, 9.6))) - 14 * eio(prog(t, 9.0, 9.8)) * (1 - eio(prog(t, 11.6, 12.3)))
    bp = eo(prog(t, 3.5, 4.3))
    cx, cy, sc = XC, 900 + 20 * (1 - bp), 0.86
    P, hc = pelvis_draw(main, cx, cy, sc, a * bp, du, ang)
    la = a * eo(prog(t, 4.0, 4.4)) * (1 - eo(prog(t, 5.0, 5.4)))
    pointer(main, la, P(710, 170), 810, 470, 'PELVIS', ICE, 32)
    pointer(main, la, P(450, 300), 530, 470, 'SACRUM', ICE, 28)
    pointer(main, la, P(170, 760), 140, 1300, 'FEMUR', ICE, 32)
    ha = a * eo(prog(t, 4.3, 4.7)) * (1 - eo(prog(t, 11.9, 12.3)))
    if ha > 0:
        d = ImageDraw.Draw(main); r = 70 * sc + 18
        d.ellipse((P(*SOCK)[0] - r, P(*SOCK)[1] - r, P(*SOCK)[0] + r, P(*SOCK)[1] + r), outline=SKY + (int(230 * ha),), width=5)
        pointer(main, ha * (1 - eo(prog(t, 5.0, 5.4))), P(SOCK[0] - 40, SOCK[1] - 60), 240, 470, 'RIGHT HIP JOINT', SKY, 30)
        pointer(main, ha * (1 - eo(prog(t, 5.0, 5.4))), hc, 540, 1170, 'FEMORAL HEAD', ICE, 30)
    ra = a * eo(prog(t, 4.0, 4.4))
    label(main, 'R', 95, 520, ra, SUB, 40, 'MontBlack', 0)
    label(main, 'L', 935, 520, ra, SUB, 40, 'MontBlack', 0)
    ea = a * eo(prog(t, 6.8, 7.2)) * (1 - eo(prog(t, 9.6, 10.0)))
    pointer(main, ea, P(*SOCK), 540, 1170, 'EMPTY SOCKET', WARN, 30)
    d = ImageDraw.Draw(main)
    ba = a * eo(prog(t, 5.2, 5.6)) * (1 - eo(prog(t, 8.6, 9.0)))
    if ba > 0:                                                   # Barlow: adduct (knee toward midline) + push back
        x0, y0 = P(215, 900)
        curved_arrow(d, [(x0 - 10, y0 - 40), (x0 + 40, y0 - 10), (x0 + 90, y0 - 10)], WARN, ba)
        label(main, 'ADDUCT', x0 + 40, y0 + 45, ba, WARN, 30, 'MontBlack', 2)
    oa = a * eo(prog(t, 9.0, 9.4)) * (1 - eo(prog(t, 11.6, 12.0)))
    if oa > 0:                                                   # Ortolani: abduct (knee outward) + lift
        x0, y0 = P(260, 900)
        curved_arrow(d, [(x0, y0 - 10), (x0 - 60, y0 - 10), (x0 - 120, y0 - 40)], GOOD, oa)
        label(main, 'ABDUCT', x0 - 60, y0 + 45, oa, GOOD, 30, 'MontBlack', 2)
        k = eo(prog(t, 10.5, 10.8)) * (1 - eo(prog(t, 11.4, 11.8)))
        if k > 0:
            sx, sy = P(*SOCK)
            ImageDraw.Draw(glow).ellipse((sx - 80, sy - 80, sx + 80, sy + 80), fill=GOOD + (int(80 * k * a),))
            put(main, tl('CLUNK', 'MontBlack', 56, GOOD, track=4), XC, 1230, a * k)
    steps = [(5.2, 'BARLOW', 'adduct + push back: the head slips out', WARN),
             (9.0, 'ORTOLANI', 'abduct + lift: the head slides back in', GOOD)]
    cur = None
    for st in steps:
        if t >= st[0]: cur = st
    if cur:
        q = eo(prog(t, cur[0], cur[0] + 0.35))
        y = 1555
        put(main, card(880, 190, outline=cur[3] + (170,)), XC, y, a * q)
        label(main, cur[1], XC, y - 40, a * q, cur[3], 50, 'MontBlack', 4)
        put(main, fit(cur[2], 'MontXB', 34, WHITE, 840), XC, y + 40, a * q)
        label(main, 'schematic  ·  exam is done with the hip flexed 90°', XC, 1680, a * q, SUB, 28, 'MontXB', 0)

def s3(t, main, glow, fx):                                     # the evidence: JAMA 2024
    a = win(t, 12.8, 21.8, 0.4, 0.45)
    if a <= 0: return
    label(main, 'HOW GOOD IS THE EXAM?', XC, 262, a * eo(prog(t, 12.9, 13.4)), WHITE, 58, 'MontBlack', 2)
    label(main, '8 studies  ·  44,827 hips  ·  vs ultrasound', XC, 335, a * eo(prog(t, 13.1, 13.6)), SKY, 34, 'MontXB', 0)
    rows = [(13.6, 46, 'Sensitivity', WARN, 'misses over half of dislocated hips'),
            (15.0, 99.1, 'Specificity', GOOD, 'rarely positive in a normal hip')]
    for i, (t0, v, name, col, sub) in enumerate(rows):
        q = eo(prog(t, t0, t0 + 0.45))
        if q <= 0: continue
        y = 530 + i * 250
        put(main, card(880, 210, outline=col + (140,)), XC, y, a * q)
        label(main, name, 125 + tl(name, 'MontBlack', 42, WHITE).width / 2, y - 58, a * q, WHITE, 42, 'MontBlack', 0)
        g = eio(prog(t, t0 + 0.15, t0 + 1.0))
        d = ImageDraw.Draw(main); x0, x1 = 125, 720
        d.rounded_rectangle((x0, y - 6, x1, y + 24), 14, fill=(60, 86, 120, int(200 * a * q)))
        xv = x0 + (x1 - x0) * v / 100 * g
        if xv > x0 + 28: d.rounded_rectangle((x0, y - 6, xv, y + 24), 14, fill=col + (int(240 * a * q),))
        txt = f'{v * g:.1f}%' if v != 46 else f'{round(v * g)}%'
        put(main, tl(txt, 'MontBlack', 58, col), 835, y + 6, a * q)
        im = fit(sub, 'MontXB', 30, SUB, 800); put(main, im, 125 + im.width / 2, y + 68, a * q)
    lr = [(16.6, 'POSITIVE LR', '52', WARN, 'positive test = refer'), (17.4, 'NEGATIVE LR', '0.55', SKY, 'negative test ≠ rule-out')]
    for i, (t0, h_, v, col, sub) in enumerate(lr):
        q = eo(prog(t, t0, t0 + 0.45))
        if q <= 0: continue
        x = 300 + i * 430; y = 1130 + 20 * (1 - q)
        put(main, card(410, 300, outline=col + (170,)), x, y, a * q)
        label(main, h_, x, y - 95, a * q, SUB, 30, 'MontXB', 3)
        put(main, tl(v, 'MontBlack', 96, col), x, y, a * q)
        label(main, sub.replace('negative test ≠ rule-out', 'not a rule-out'), x, y + 98, a * q, WHITE, 30, 'MontXB', 0)
    q = eo(prog(t, 18.2, 18.7))
    label(main, 'Dislocated hips: 0.94% of screened hips', XC, 1380, a * q, ICE, 34, 'MontXB', 0)
    label(main, 'Singh et al.  ·  JAMA 2024', XC, 1460, a * eo(prog(t, 18.3, 18.8)), SKY, 36, 'MontXB', 0)
    label(main, 'infants 3 months or younger', XC, 1515, a * eo(prog(t, 18.3, 18.8)), SUB, 28, 'MontXB', 0)

GRAF = [(24.4, 66, 0.0, 'ALPHA OVER 60°', 'Graf type I  ·  mature hip', GOOD),
        (26.2, 54, 0.0, 'ALPHA UNDER 60°', 'abnormal  ·  under 50° = dysplastic', SKY),
        (27.6, 38, 1.0, 'UNDER 43° + LABRUM DOWN', 'Graf type IV  ·  dislocated', WARN)]
def s4(t, main, glow, fx):                                     # centrepiece B: Graf ultrasound alpha angle
    a = win(t, 21.6, 32.2, 0.4, 0.45)
    if a <= 0: return
    put(main, fit('THE ULTRASOUND ANSWER', 'MontBlack', 58, WHITE, 860, track=2), XC, 262, a * eo(prog(t, 21.7, 22.2)))
    label(main, 'hip ultrasound  ·  Graf alpha angle', XC, 335, a * eo(prog(t, 21.9, 22.4)), SKY, 34, 'MontXB', 0)
    # 1) where the probe goes: on the side of the right hip
    pa = a * eo(prog(t, 21.7, 22.2)) * (1 - eo(prog(t, 23.2, 23.7)))
    if pa > 0:
        P, hc = pelvis_draw(main, XC, 940, 0.8, pa)
        d = ImageDraw.Draw(main)
        px_, py_ = P(70, 480)
        pq = eo(prog(t, 22.1, 22.6))
        fan = [(px_ + 30, py_ - 40), (px_ + 30, py_ + 40), P(330, 600), P(330, 360)]
        d.polygon(fan, fill=SKY + (int(70 * pa * pq),))
        sh = 40 * (1 - pq)
        d.line([(px_ - 70 - sh, py_ + 10), (px_ - 110 - sh, py_ + 120), (px_ - 100 - sh, py_ + 260)], fill=(200, 214, 232, int(230 * pa)), width=8, joint='curve')
        d.rounded_rectangle((px_ - 95 - sh, py_ - 30, px_ - 40 - sh, py_ + 30), 14, fill=(150, 170, 196, int(250 * pa)))
        d.rounded_rectangle((px_ - 50 - sh, py_ - 58, px_ + 30 - sh, py_ + 58), 18,
                            fill=(225, 235, 248, int(250 * pa)), outline=SKY + (int(255 * pa),), width=4)
        pointer(main, pa * pq, (px_ - 10 - sh, py_ - 58), 140, py_ - 150, 'PROBE', SKY, 32)
        label(main, 'R', 95, 560, pa, SUB, 40, 'MontBlack', 0)
        label(main, 'L', 935, 560, pa, SUB, 40, 'MontBlack', 0)
        label(main, 'PROBE ON THE SIDE OF THE HIP', XC, 470, pa * pq, WHITE, 36, 'MontBlack', 1)
        label(main, 'image plane: coronal  ·  right hip', XC, 1430, pa * pq, SUB, 30, 'MontXB', 0)
    # alpha animation
    cur = 0
    for i, g in enumerate(GRAF):
        if t >= g[0]: cur = i
    if t < GRAF[0][0]: al, dz = 66, 0.0
    else:
        g0 = GRAF[cur]; al, dz = g0[1], g0[2]
        if cur > 0:
            pg = GRAF[cur - 1]; r = eio(prog(t, g0[0], g0[0] + 1.0))
            al = lerp(pg[1], g0[1], r); dz = lerp(pg[2], g0[2], r)
    ox, oy = XC - UW / 2 + 10, 400
    bp = eo(prog(t, 23.3, 24.0))
    lines = eo(prog(t, 23.8, 24.4))
    col = GRAF[cur][5] if t >= GRAF[0][0] else SKY
    if cur and t < GRAF[cur][0] + 0.9: col = GRAF[cur - 1][5]
    (lx, ly), tip = us_draw(main, glow, ox, oy + 20 * (1 - bp), a * bp, al, dz, lines, col, show_angle=1.0)
    la = a * eo(prog(t, 24.0, 24.4)) * (1 - eo(prog(t, 25.8, 26.2)))
    pointer(main, la, (ox + BX, oy + 90), 230, 470, 'BASELINE: ILIUM', ICE, 28)
    pointer(main, la, (ox + (BX + lx) / 2 + 6, oy + (RY + ly) / 2 - 8), 800, 470, 'BONY ROOF', ICE, 28)
    us, hc = us_image(al, dz)[0], us_image(al, dz)[2]
    ca = a * eo(prog(t, 24.4, 24.8)) * (1 - eo(prog(t, 25.8, 26.2)))
    pointer(main, ca, (ox + tip[0] + 30, oy + tip[1] - 40), 240, 900, 'CARTILAGE ROOF', ICE, 28)
    pointer(main, la, (ox + hc[0], oy + hc[1] + 40), 260, 1200, 'FEMORAL HEAD', ICE, 28)
    ta = a * eo(prog(t, 28.6, 29.0))
    if ta > 0:
        pointer(main, ta, (ox + tip[0], oy + tip[1]), 290, 1165, 'LABRUM PUSHED DOWN', WARN, 28)
    if t >= GRAF[0][0]:
        g = GRAF[cur]; dl = 1.0 if cur else 0.0; q = eo(prog(t, g[0] + dl, g[0] + dl + 0.35))
        if cur and q < 1:
            pg = GRAF[cur - 1]; qo = 1 - eo(prog(t, g[0] + 0.7, g[0] + 1.0))
            put(main, card(880, 210, outline=pg[5] + (170,)), XC, 1340, a * qo)
            put(main, fit(pg[3], 'MontBlack', 50, pg[5], 840, track=1), XC, 1298, a * qo)
            put(main, fit(pg[4], 'MontXB', 34, WHITE, 840), XC, 1382, a * qo)
        y = 1340
        put(main, card(880, 210, outline=g[5] + (170,)), XC, y, a * q)
        put(main, fit(g[3], 'MontBlack', 50, g[5], 840, track=1), XC, y - 42, a * q)
        put(main, fit(g[4], 'MontXB', 34, WHITE, 840), XC, y + 42, a * q)
        val = tl(f'{round(al)}°', 'MontBlack', 54, col)
        put(main, val, ox + UW - 120, oy + UH - 80, a * lines)
    label(main, 'Aydin 2024  ·  Chen 2024  ·  Novais 2016', XC, 1500, a * eo(prog(t, 24.4, 24.9)), SKY, 30, 'MontXB', 0)
    label(main, 'what the probe sees  ·  schematic', XC, 1550, a * eo(prog(t, 24.4, 24.9)), SUB, 28, 'MontXB', 1)

PAV = [(32.8, 'Ortolani-positive', 27, WARN), (33.5, 'Dysplastic, stable', 8, SKY), (34.2, 'Barlow-positive', 5, (150, 172, 198))]
def s5(t, main, glow, fx):                                     # why it matters: Pavlik failure
    a = win(t, 32.0, 37.6, 0.4, 0.45)
    if a <= 0: return
    label(main, 'PAVLIK HARNESS FAILURE', XC, 262, a * eo(prog(t, 32.1, 32.6)), WHITE, 56, 'MontBlack', 2)
    label(main, '215 hips  ·  by the first exam', XC, 335, a * eo(prog(t, 32.3, 32.8)), SKY, 34, 'MontXB', 0)
    for i, (t0, name, v, col) in enumerate(PAV):
        q = eo(prog(t, t0, t0 + 0.45))
        if q <= 0: continue
        y = 520 + i * 200
        put(main, card(880, 170, outline=col + (130,)), XC, y, a * q)
        label(main, name, 125 + tl(name, 'MontBlack', 40, WHITE).width / 2, y - 36, a * q, WHITE, 40, 'MontBlack', 0)
        g = eio(prog(t, t0 + 0.15, t0 + 0.9))
        d = ImageDraw.Draw(main); x0, x1 = 125, 740
        d.rounded_rectangle((x0, y + 16, x1, y + 44), 14, fill=(60, 86, 120, int(200 * a * q)))
        xv = x0 + (x1 - x0) * v / 100 * g
        if xv > x0 + 28: d.rounded_rectangle((x0, y + 16, xv, y + 44), 14, fill=col + (int(240 * a * q),))
        put(main, tl(f'{round(v * g)}%', 'MontBlack', 58, col), 835, y + 4, a * q)
    q = eo(prog(t, 34.9, 35.4))
    put(main, card(880, 250, outline=WARN + (160,)), XC, 1210, a * q)
    label(main, 'FAILURE PREDICTORS', XC, 1130, a * q, WARN, 36, 'MontBlack', 3)
    label(main, 'male sex  ·  OR 6.9', XC, 1205, a * q, WHITE, 40, 'MontBlack', 0)
    label(main, 'Graf type IV  ·  OR 4.4', XC, 1270, a * q, WHITE, 40, 'MontBlack', 0)
    label(main, 'Ortolani-positive: ultrasound at first assessment', XC, 1420, a * eo(prog(t, 35.3, 35.8)), ICE, 34, 'MontXB', 0)
    label(main, 'Novais et al.  ·  CORR 2016', XC, 1500, a * eo(prog(t, 35.4, 35.9)), SKY, 34, 'MontXB', 0)

TIPS = [('Breech? Ultrasound anyway', 'ONLY SIGNIFICANT FALSE-NEGATIVE RISK', 'Tan et al. OTSR 2024'),
        ('After 3–4 months: abduction', 'ONE-SIDED LIMIT: SPEC 90%, SENS 70%', 'Jari et al. JBJS Br 2002'),
        ('A click is not a sign', 'CLICK: LR+ 1.6, NO CLEAR VALUE', 'Singh et al. JAMA 2024')]
def s6(t, main, glow, fx):
    a = win(t, 37.4, 43.2, 0.4, 0.4)
    if a <= 0: return
    label(main, 'TIPS & TRICKS', XC, 262, a * eo(prog(t, 37.5, 38.0)), SKY, 56, 'MontBlack', 6)
    for i, (h_, sub, ref) in enumerate(TIPS):
        t0 = 37.9 + 1.4 * i; q = eo(prog(t, t0, t0 + 0.5))
        if q <= 0: continue
        y = 640 + i * 350 + 30 * (1 - q)
        put(main, card(880, 280), XC, y, a * q)
        nm = tl(f'0{i + 1}', 'MontBlack', 64, SKY); put(main, nm, 905 - nm.width / 2 + 20, y - 70, a * q)
        lab = fit(h_, 'MontBlack', 40, WHITE, 690); put(main, lab, 125 + lab.width / 2, y - 52, a * q)
        lab = fit(sub, 'MontXB', 30, ICE, 790, track=1); put(main, lab, 125 + lab.width / 2, y + 22, a * q)
        lab = fit(ref, 'MontXB', 32, SKY, 790, track=1); put(main, lab, 125 + lab.width / 2, y + 82, a * q)

def s7(t, main, glow, fx):                                     # takeaway + references
    a = win(t, 43.0, 49.5, 0.4, 0.45)
    if a <= 0: return
    label(main, 'REMEMBER', XC, 340, a * eo(prog(t, 43.1, 43.6)), SKY, 48, 'MontBlack', 14)
    p = R.eback(prog(t, 43.3, 43.9))
    big = fit('NORMAL EXAM IS NOT', 'MontBlack', 84, WHITE, 880)
    put(glow, big, XC, 460, a * 0.35 * clamp(p), clamp(p, 0, 1.2)); put(main, big, XC, 460, a * clamp(p), clamp(p, 0, 1.2))
    big2 = fit('A NORMAL HIP', 'MontBlack', 84, WHITE, 880)
    put(main, big2, XC, 560, a * clamp(p), clamp(p, 0, 1.2))
    label(main, 'Ortolani/Barlow sensitivity 46%  ·  LR+ 52', XC, 670, a * eo(prog(t, 43.7, 44.2)), WARN, 38, 'MontBlack', 0)
    label(main, 'doubt or risk: ultrasound', XC, 733, a * eo(prog(t, 44.0, 44.5)), GOOD, 34, 'MontXB', 0)
    label(main, 'mature = Graf I, alpha over 60°', XC, 780, a * eo(prog(t, 44.0, 44.5)), GOOD, 34, 'MontXB', 0)
    q = eo(prog(t, 44.4, 45.0))
    refs = ['Singh A, Wade RG, Metcalfe D, Perry DC.', 'JAMA 2024;331(18):1576–85',
            'Novais EN et al. CORR 2016;474(8):1847–54', 'Aydin 2024  ·  Chen 2024  ·  Tan 2024  ·  Jari 2002']
    put(main, card(880, 330, fill=(24, 44, 70, 160), outline=SKY + (80,)), XC, 1040, a * q)
    for i, r_ in enumerate(refs):
        put(main, fit(r_, 'MontXB', 32, ICE if i % 2 == 0 else SUB, 820), XC, 930 + i * 72, a * q)
    label(main, 'Save it  ·  Share it with a colleague', XC, 1340, a * eo(prog(t, 45.0, 45.6)), WHITE, 38, 'MontXB', 1)

SCENES = [s1, s2, s3, s4, s5, s6, s7]
if __name__ == '__main__':
    main_cli(TL, SCENES, hook_end=2.8, resume=3.4)
