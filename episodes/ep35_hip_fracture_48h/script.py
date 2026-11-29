"""Orthojets EP35 - ORTHO NUMBERS #8 - Hip fracture surgery within 48 hours: the mortality number.
Sources (verified on PubMed abstracts / metadata, 2026-11-29; PubMed is the only verification source):
  Klestil T, Roder C, Stotter C, et al. Impact of timing of surgery in elderly hip fracture patients: a systematic
    review and meta-analysis. Sci Rep 2018;8(1):13933. PMID 30224765, PMC6141544, doi 10.1038/s41598-018-32098-7.
    RCTs or prospective cohorts, patients 60 years or older with acute hip fracture: 28 prospective observational
    studies, 31,242 patients. Operated within 48 hours: 20% lower risk of dying within 12 months (RR 0.80, 95% CI
    0.66-0.97). Within vs after 24 hours: no statistically significant difference (RR 0.82, 0.67-1.01). Early surgery
    within 48 h ASSOCIATED with lower mortality (observational studies only; association, not proof).
    NOT USED on screen: the abstract's "8% vs 17%" complications figure comes from one study with a 72 h cut-off
    (independent fact check, PMC full text), not from a 48 h comparison.
  Pincus D, Ravi B, Wasserstein D, et al. Association Between Wait Time and 30-Day Mortality in Adults Undergoing Hip
    Fracture Surgery. JAMA 2017;318(20):1994-2003. PMID 29183076, PMC5820694, doi 10.1001/jama.2017.17606.
    Population-based cohort, 72 hospitals in Ontario, 2009-2014, 42,230 patients (mean age 80.1, 70.5% women); wait =
    hospital arrival to surgery. Risk of complications increased when wait times were greater than 24 hours,
    irrespective of the complication. Propensity-matched 13,731 vs 13,731: surgery after 24 h, 30-day mortality 6.5%
    (898) vs 5.8% (790), absolute RD 0.79%; composite (mortality, MI, DVT, PE, pneumonia) 12.2% vs 10.1%, RD 2.16%.
    "A wait time of 24 hours may represent a threshold defining higher risk."
  HIP ATTACK Investigators. Accelerated surgery versus standard care in hip fracture (HIP ATTACK): an international,
    randomised, controlled trial. Lancet 2020;395(10225):698-708. PMID 32050090, doi 10.1016/S0140-6736(20)30058-1.
    69 hospitals, 17 countries, age 45 or older; 2,970 randomised: accelerated surgery (goal within 6 h of diagnosis)
    vs standard care. Median time to surgery 6 h (IQR 4-9) vs 24 h (10-42). 90-day mortality 140 (9%) vs 154 (10%),
    HR 0.91 (0.72-1.14), p = 0.40. Major complications 22% vs 22%, HR 0.97 (0.83-1.13), p = 0.71. Accelerated surgery
    did not significantly lower mortality or major complications compared with standard care.
  Diagram: AP of the LEFT hip (medial on the viewer's left), proximal femur from kit/femur.py with a schematic
  acetabular roof / ilium. Intertrochanteric fracture line from the lateral cortex just below the greater trochanter
  to the medial cortex at the lesser trochanter (an extracapsular hip fracture, typical of the elderly). Time axis
  from hospital arrival (0 h) with markers at 6 h, 24 h and 48 h. Bars are drawn to scale of the quoted figures.
"""
import os, sys, math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageChops
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'kit'))
from ep_common import *
import femur as FEM

TL = Timeline(50.0, [(10.6, 1.4), (16.2, 1.0), (20.4, 1.4), (25.4, 0.8), (28.6, 1.4), (35.6, 1.6), (42.6, 1.6),
                     (49.0, 0.8)])

XRAY = (168, 208, 242)
SS = 2
OX, OY = 40, 110                         # bone space -> canvas offset (room for the pelvis on the left & top)
CWD, CHT = 540, 860
XC = 515

def B(p): return (p[0] + OX, p[1] + OY)

def mask_poly(pts, smooth=True, width=None):
    big = Image.new('L', (CWD * SS, CHT * SS)); d = ImageDraw.Draw(big)
    pp = FEM.catmull(pts, 8) if smooth else pts
    pp = [(B(p)[0] * SS, B(p)[1] * SS) for p in pp]
    if width: d.line(pp, fill=255, width=int(width * SS), joint='curve')
    else: d.polygon(pp, fill=255)
    return big.resize((CWD, CHT), Image.LANCZOS)

def arr(m): return np.asarray(m, np.float32) / 255
def img(a): return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))

FEMUR_M = arr(mask_poly(FEM.outline()))
HC = FEM.HEAD_C
def cmask(poly):
    big = Image.new('L', (CWD * SS, CHT * SS)); ImageDraw.Draw(big).polygon([(x * SS, y * SS) for x, y in poly], fill=255)
    return np.asarray(big.resize((CWD, CHT), Image.LANCZOS), np.float32) / 255

def pelvis_mask():
    """schematic left hemipelvis on an AP film (canvas coords): acetabular roof + ilium above the head, superior pubic
    ramus running medially, ischium below with the obturator foramen (same geometry as ep17_garden)"""
    cx, cy = B(HC); hr = FEM.HEAD_R
    arc = lambda r, a0, a1, n=24: [(cx + r * math.cos(math.radians(a0 + (a1 - a0) * i / n)),
                                    cy + r * math.sin(math.radians(a0 + (a1 - a0) * i / n))) for i in range(n + 1)]
    sm = lambda pts: FEM.catmull(pts, n=10)
    roof = arc(hr + 8, 200, 330)
    ilium = roof + sm([(cx + 95, cy - 80), (cx + 112, cy - 170), (cx + 100, -80), (cx - 190, -80), (cx - 160, cy - 110),
                       (cx - 105, cy - 45)])[:-10]
    pubis = sm([(cx - 60, cy + 10), (cx - 150, cy + 30), (cx - 330, cy + 40), (cx - 330, cy + 95), (cx - 150, cy + 90),
                (cx - 55, cy + 72)])
    isch = sm([(cx - 40, cy + 62), (cx + 22, cy + 72), (cx + 32, cy + 150), (cx + 12, cy + 230), (cx - 40, cy + 262),
               (cx - 150, cy + 250), (cx - 330, cy + 232), (cx - 330, cy + 190), (cx - 150, cy + 200), (cx - 72, cy + 160)])
    m = np.maximum.reduce([cmask(ilium), cmask(pubis), cmask(isch)])
    hole = Image.new('L', (CWD, CHT)); ImageDraw.Draw(hole).ellipse((cx - 235, cy + 96, cx - 60, cy + 200), fill=255)
    m = np.clip(m - np.asarray(hole.filter(ImageFilter.GaussianBlur(4)), np.float32) / 255, 0, 1)
    yy, xx = np.mgrid[0:CHT, 0:CWD].astype(np.float32)
    return m * np.clip((yy - 4) / 130, 0, 1) * np.clip((xx - 4) / 110, 0, 1)
PELV_M = pelvis_mask()
# intertrochanteric fracture: lateral cortex below the greater trochanter -> medial cortex at the lesser trochanter
FRACT = [(396, 182), (352, 214), (310, 248), (272, 274), (232, 292)]
GAP_M = arr(mask_poly(FRACT, smooth=True, width=6))
FRACT_VIS = [(386, 189), (352, 214), (310, 248), (272, 274), (242, 288)]
_yy, _xx = np.mgrid[0:CHT, 0:CWD].astype(np.float32)

def build(broken):
    bm = FEMUR_M * (1 - GAP_M) if broken else FEMUR_M
    lay = Image.new('RGBA', (CWD, CHT))
    lay.alpha_composite(bone_xray(img(PELV_M), XRAY, alpha=0.42, seed=21, cortex=7))
    lay.alpha_composite(bone_xray(img(bm), XRAY, alpha=0.97, seed=11, cortex=9))
    fa = np.asarray(lay).copy()
    fa[..., 3] = (fa[..., 3] * np.clip((CHT - 30 - _yy) / 200, 0, 1)).astype(np.uint8)    # fade the shaft out
    return drop_shadow(Image.fromarray(fa), dx=8, dy=14, blur=12, opacity=0.5)

_base = {}
def base(broken):
    if broken not in _base: _base[broken] = build(broken)
    return _base[broken]

_sc = {}
def hip(broken, s, crop_y=CHT):
    k = (broken, round(s, 3), crop_y)
    if k not in _sc:
        im = base(broken).crop((0, 0, CWD, crop_y))
        if crop_y < CHT:
            fa = np.asarray(im).copy(); fy = np.arange(crop_y)[:, None]
            fa[..., 3] = (fa[..., 3] * np.clip((crop_y - 10 - fy) / 110, 0, 1)).astype(np.uint8); im = Image.fromarray(fa)
        _sc[k] = im.resize((int(CWD * s), int(crop_y * s)), Image.LANCZOS)
        if len(_sc) > 60: _sc.clear()
    return _sc[k]

def bp(cx, cy, s, q, crop_y=CHT):
    c = B(q); return cx - CWD * s / 2 + c[0] * s, cy - crop_y * s / 2 + c[1] * s

def fit(txt, font, size, col, maxw, track=0):
    im = tl(txt, font, size, col, track=track)
    while im.width > maxw and size > 30:
        size -= 2; im = tl(txt, font, size, col, track=track)
    return im

def pointer(main, a, tip, lx, ly, txt, col=ICE, size=30):
    if a <= 0: return
    lay = aa_image(W, H); d = ImageDraw.Draw(lay)
    lab = tl(txt, 'MontXB', size, col, track=2)
    ex = lx - lab.width / 2 + 14 if lx > tip[0] else lx + lab.width / 2 - 14
    d.line([tip, (ex, ly)], fill=ICE + (int(200 * a),), width=3)
    d.ellipse((tip[0] - 6, tip[1] - 6, tip[0] + 6, tip[1] + 6), fill=ICE + (int(255 * a),))
    main.alpha_composite(lay)
    put(main, lab, lx, ly, a)

def fracture_line(main, glow, cx, cy, s, a, t, crop_y=CHT, col=WARN):
    if a <= 0: return
    pts = [bp(cx, cy, s, p, crop_y) for p in FEM.catmull(FRACT_VIS, 8, False)]
    n = max(2, int(len(pts) * clamp(a * 1.4)))
    lay = aa_image(W, H); d = ImageDraw.Draw(lay); g = ImageDraw.Draw(glow)
    pul = 0.75 + 0.25 * math.sin(t * 6)
    d.line(pts[:n], fill=col + (int(255 * a * pul),), width=6, joint='curve')
    g.line(pts[:n], fill=col + (int(150 * a),), width=16, joint='curve')
    main.alpha_composite(lay)

def bar(main, glow, x0, y0, x1, y1, col, a, r=16):
    """shaded bar: soft shadow, fill, top highlight"""
    if a <= 0 or x1 - x0 < 4 or y1 - y0 < 4: return
    lay = aa_image(W, H); d = ImageDraw.Draw(lay)
    rr = min(r, (x1 - x0) / 2, (y1 - y0) / 2)
    d.rounded_rectangle((x0 + 6, y0 + 8, x1 + 6, y1 + 8), rr, fill=(8, 18, 32, int(150 * a)))
    d.rounded_rectangle((x0, y0, x1, y1), rr, fill=col + (int(235 * a),))
    if x1 - x0 > 24 and y1 - y0 > 24:
        d.rounded_rectangle((x0 + 6, y0 + 6, x1 - 6, y0 + 6 + min(12, (y1 - y0) / 4)), 5, fill=(255, 255, 255, int(70 * a)))
    main.alpha_composite(lay)
    ImageDraw.Draw(glow).rounded_rectangle((x0, y0, x1, y1), rr, fill=col + (int(60 * a),))

# time axis (hours from hospital arrival)
AX0, AX1, HMAX = 120, 900, 72
def hx(h): return AX0 + (AX1 - AX0) * h / HMAX
def time_axis(main, glow, y, a, t, t0, marks=(24, 48), split=48, fill_to=None):
    if a <= 0: return
    q = eio(prog(t, t0, t0 + 0.8))
    xe = lerp(AX0, AX1, q)
    sx = hx(split)
    bar(main, glow, AX0, y - 18, min(xe, sx), y + 18, GOOD, a, 18)
    if xe > sx: bar(main, glow, sx, y - 18, xe, y + 18, WARN, a, 18)
    for h in (0,) + tuple(marks) + (72,):
        if hx(h) > xe + 1: continue
        d = ImageDraw.Draw(main)
        d.line([(hx(h), y - 36), (hx(h), y + 36)], fill=WHITE + (int(220 * a),), width=4)
        label(main, f'{h} h', hx(h), y + 72, a, WHITE if h in marks else ICE, 34 if h in marks else 30, 'MontBlack', 0)

def lerp(a_, b_, r): return a_ + (b_ - a_) * r

# ------------------------------------------------------------------ scenes
def s1(t, main, glow, fx):                                     # HOOK / cover
    a = win(t, 0, 3.4, 0.0, 0.4)
    if a <= 0: return
    put(main, pill('ORTHO NUMBERS  #8', 'MontXB', 34, NAVY, SKY + (255,), h=70), W / 2, 410, a * eo(prog(t, 0.0, 0.3)))
    q = eo(prog(t, 0.0, 0.25))
    put(main, fit('Hip fracture, age 60+:', 'MontXB', 46, ICE, 900), W / 2, 500, a * q)
    put(main, fit('operate today or wait?', 'MontXB', 46, ICE, 900), W / 2, 560, a * q)
    p = R.eback(prog(t, 0.05, 0.5))
    k1 = fit('48 H', 'MontBlack', 210, WHITE, 840)
    put(glow, k1, W / 2, 705, a * 0.3 * clamp(p), clamp(p, 0, 1.2)); put(main, k1, W / 2, 705, a * clamp(p), clamp(p, 0, 1.2))
    fx['flash'] += 0.2 * math.exp(-((t - 0.45) / 0.08) ** 2)
    p2 = R.eback(prog(t, 0.2, 0.65))
    put(main, fit('THE MORTALITY NUMBER', 'MontBlack', 56, SKY, 860, track=2), W / 2, 850, a * clamp(p2), clamp(p2, 0, 1.2))
    q = eo(prog(t, 0.6, 1.1))
    put(main, pill('20% LOWER 1-YEAR MORTALITY', 'MontBlack', 34, NAVY, GOOD + (255,), h=72), W / 2, 950 + 20 * (1 - q), a * q)
    hq = eo(prog(t, 0.0, 0.3)); s = 0.86; cr = 640; cx, cy = 540, 1360
    put(main, hip(True, s, cr), cx, cy, a * hq)
    fracture_line(main, glow, cx, cy, s, a * eo(prog(t, 0.3, 1.0)), t, cr)

def s2(t, main, glow, fx):                                     # centrepiece: the hip fracture + the clock starts
    a = win(t, 3.3, 11.2, 0.35, 0.4)
    if a <= 0: return
    p = eo(prog(t, 3.4, 3.9))
    put(main, fit('THE PATIENT', 'MontBlack', 66, WHITE, 900, track=3), W / 2, 250, a * p, 1, 10 * (1 - p))
    label(main, 'age 60+  ·  acute hip fracture  ·  left hip AP', W / 2, 325, a * eo(prog(t, 3.6, 4.1)), SKY, 34, 'MontXB', 0)
    cx, cy, s, cr = 560, 850, 1.0, 760
    q = eo(prog(t, 3.6, 4.3))
    broken = t >= 6.0
    put(main, hip(broken, s, cr), cx, cy + 20 * (1 - q), a * q)
    pointer(main, a * eo(prog(t, 4.2, 4.7)), bp(cx, cy, s, (150, 128), cr), 190, 560, 'FEMORAL HEAD', ICE, 30)
    pointer(main, a * eo(prog(t, 4.5, 5.0)), bp(cx, cy, s, (222, 196), cr), 150, 900, 'NECK', ICE, 30)
    pointer(main, a * eo(prog(t, 4.8, 5.3)), bp(cx, cy, s, (352, 140), cr), 790, 540, 'GREATER TROCH.', ICE, 30)
    pointer(main, a * eo(prog(t, 5.1, 5.6)), bp(cx, cy, s, (240, 330), cr), 210, 1060, 'LESSER TROCH.', ICE, 30)
    fa = a * eo(prog(t, 6.0, 6.8))
    fracture_line(main, glow, cx, cy, s, fa, t, cr)
    pointer(main, a * eo(prog(t, 6.6, 7.0)), bp(cx, cy, s, (330, 232), cr), 830, 1150, 'INTERTROCH.', WARN, 30)
    label(main, 'FRACTURE', 830, 1190, a * eo(prog(t, 6.6, 7.0)), WARN, 30, 'MontXB', 2)
    q = eo(prog(t, 7.6, 8.1))
    if q > 0:
        y = 1440 + 20 * (1 - q)
        put(main, card(880, 300, outline=SKY + (150,)), XC, y, a * q)
        label(main, 'THE CLOCK STARTS AT ARRIVAL', XC, y - 90, a * q, WHITE, 40, 'MontBlack', 1)
        time_axis(main, glow, y + 10, a * q, t, 8.0)
        label(main, 'hours from hospital arrival to surgery', XC, 1660, a * q, SUB, 28, 'MontXB', 0)

def s3(t, main, glow, fx):                                     # the 48 h number (Klestil 2018)
    a = win(t, 11.0, 21.0, 0.35, 0.4)
    if a <= 0: return
    p = R.eback(prog(t, 11.1, 11.6))
    put(main, tl('THE 48-HOUR LINE', 'MontBlack', 74, WHITE, track=2), W / 2, 255, a * clamp(p), clamp(p, 0, 1.2))
    label(main, '28 prospective studies  ·  31,242 patients 60+', W / 2, 335, a * eo(prog(t, 11.3, 11.8)), SKY, 34, 'MontXB', 0)
    y = 500
    time_axis(main, glow, y, a * eo(prog(t, 11.4, 11.8)), t, 11.5)
    q = eo(prog(t, 12.4, 12.8))
    label(main, 'WITHIN 48 H', hx(24), y - 80, a * q, GOOD, 36, 'MontBlack', 1)
    label(main, 'LATER', hx(60), y - 80, a * q, WARN, 36, 'MontBlack', 1)
    q = eo(prog(t, 13.0, 13.5))
    if q > 0:
        yc = 900 + 20 * (1 - q)
        put(main, card(880, 400, outline=GOOD + (160,)), XC, yc, a * q)
        label(main, 'DEATH WITHIN 12 MONTHS', XC, yc - 150, a * q, WHITE, 40, 'MontBlack', 1)
        for i, (nm, v, col) in enumerate([('AFTER 48 H', 1.0, WARN), ('WITHIN 48 H', 0.80, GOOD)]):
            g = eio(prog(t, 13.4 + 0.5 * i, 14.2 + 0.5 * i)); yy = yc - 50 + i * 120
            label(main, nm, 205, yy, a * q, ICE, 30, 'MontBlack', 0)
            bar(main, glow, 320, yy - 26, 320 + 420 * v * g, yy + 26, col, a * q)
            if g > 0.05: label(main, f'{v * g:.2f}', 840, yy, a * q, col, 48, 'MontBlack', 0)
        label(main, 'relative risk  ·  later surgery = 1.00', XC, yc + 160, a * q, SUB, 28, 'MontXB', 0)
    pk = R.eback(prog(t, 14.8, 15.3))
    if pk > 0:
        big = tl('RR 0.80', 'MontBlack', 120, GOOD)
        put(glow, big, XC, 1235, a * 0.3 * clamp(pk), clamp(pk, 0, 1.2)); put(main, big, XC, 1235, a * clamp(pk), clamp(pk, 0, 1.2))
        label(main, '20% lower risk of dying at 1 year  ·  95% CI 0.66–0.97', XC, 1335, a * eo(prog(t, 15.1, 15.6)), WHITE, 31, 'MontXB', 0)
    q = eo(prog(t, 16.4, 16.9))
    if q > 0:
        y2 = 1480 + 20 * (1 - q)
        put(main, card(880, 170, outline=SKY + (140,)), XC, y2, a * q)
        label(main, 'OBSERVATIONAL DATA', XC, y2 - 30, a * q, WHITE, 40, 'MontBlack', 2)
        label(main, 'an association, not proof of cause', XC, y2 + 34, a * q, SUB, 32, 'MontXB', 0)
    label(main, 'Klestil et al.  ·  Sci Rep 2018', XC, 1650, a * eo(prog(t, 13.2, 13.6)), SUB, 28, 'MontXB', 0)

def s4(t, main, glow, fx):                                     # is 24 h the real line? (Pincus 2017)
    a = win(t, 20.8, 29.4, 0.35, 0.4)
    if a <= 0: return
    label(main, 'IS 24 H THE REAL LINE?', W / 2, 255, a * eo(prog(t, 20.9, 21.4)), WHITE, 58, 'MontBlack', 2)
    label(main, '42,230 patients  ·  72 hospitals  ·  Ontario', W / 2, 335, a * eo(prog(t, 21.1, 21.6)), SKY, 34, 'MontXB', 0)
    y = 560
    time_axis(main, glow, y, a * eo(prog(t, 21.2, 21.6)), t, 21.3, marks=(24, 48), split=24)
    q = eo(prog(t, 22.2, 22.7))
    if q > 0:
        d = ImageDraw.Draw(main); x = hx(24)
        d.line([(x, y - 60), (x, y - 96)], fill=WARN + (int(255 * a * q),), width=6)
        d.polygon([(x - 18, y - 60), (x + 18, y - 60), (x, y - 38)], fill=WARN + (int(255 * a * q),))
        label(main, 'complications start rising after 24 h', XC, y - 125, a * q, WARN, 32, 'MontBlack', 0)
    rows = [(23.0, '30-DAY MORTALITY', 5.8, 6.5, 7.0), (24.2, 'DEATH OR COMPLICATION', 10.1, 12.2, 13.0)]
    for i, (t0, head, v1, v2, vmax) in enumerate(rows):
        q = eo(prog(t, t0, t0 + 0.45))
        if q <= 0: continue
        yc = 870 + i * 360 + 20 * (1 - q)
        put(main, card(880, 330, outline=SKY + (140,)), XC, yc, a * q)
        label(main, head, XC, yc - 115, a * q, WHITE, 38, 'MontBlack', 1)
        for j, (nm, v, col) in enumerate([('24 H OR LESS', v1, GOOD), ('AFTER 24 H', v2, WARN)]):
            g = eio(prog(t, t0 + 0.2 + 0.4 * j, t0 + 0.9 + 0.4 * j)); yy = yc - 20 + j * 100
            label(main, nm, 215, yy, a * q, ICE, 28, 'MontBlack', 0)
            bar(main, glow, 340, yy - 24, 340 + 400 * v / vmax * g, yy + 24, col, a * q)
            if g > 0.05: label(main, f'{v * g:.1f}%', 845, yy, a * q, col, 44, 'MontBlack', 0)
    q = eo(prog(t, 25.6, 26.1))
    label(main, 'matched cohorts, 13,731 each', XC, 1450, a * q, SUB, 30, 'MontXB', 0)
    pk = R.eback(prog(t, 26.0, 26.5))
    put(main, pill('AIM FOR 24 H', 'MontBlack', 46, NAVY, SKY + (255,), h=86), XC, 1550, a * clamp(pk), clamp(pk, 0, 1.2))
    label(main, 'Pincus et al.  ·  JAMA 2017', XC, 1665, a * eo(prog(t, 23.2, 23.6)), SUB, 28, 'MontXB', 0)

def s5(t, main, glow, fx):                                     # faster still? HIP ATTACK
    a = win(t, 29.2, 36.6, 0.35, 0.4)
    if a <= 0: return
    label(main, 'FASTER STILL? 6 H', W / 2, 255, a * eo(prog(t, 29.3, 29.8)), WHITE, 72, 'MontBlack', 2)
    label(main, 'HIP ATTACK RCT  ·  2,970 patients aged 45+', W / 2, 335, a * eo(prog(t, 29.5, 30.0)), SKY, 32, 'MontXB', 0)
    q = eo(prog(t, 29.8, 30.3))
    if q > 0:
        yc = 520 + 20 * (1 - q)
        put(main, card(880, 200, outline=SKY + (140,)), XC, yc, a * q)
        label(main, 'MEDIAN TIME, DIAGNOSIS TO SURGERY', XC, yc - 55, a * q, SUB, 30, 'MontBlack', 1)
        for x, num, lab_, col in [(300, '6 h', 'accelerated', SKY), (730, '24 h', 'standard care', ICE)]:
            put(main, tl(num, 'MontBlack', 66, col), x, yc + 15, a * q)
            label(main, lab_, x, yc + 70, a * q, ICE, 28, 'MontXB', 0)
    rows = [(30.8, 'DEATH AT 90 DAYS', 9, 10, 'HR 0.91  ·  p = 0.40'), (32.2, 'MAJOR COMPLICATIONS', 22, 22, 'HR 0.97  ·  p = 0.71')]
    for i, (t0, head, v1, v2, stat) in enumerate(rows):
        q = eo(prog(t, t0, t0 + 0.45))
        if q <= 0: continue
        yc = 860 + i * 330 + 20 * (1 - q)
        put(main, card(880, 300, outline=SKY + (140,)), XC, yc, a * q)
        label(main, head, XC, yc - 105, a * q, WHITE, 38, 'MontBlack', 1)
        for j, (nm, v, col) in enumerate([('6 H GOAL', v1, SKY), ('STANDARD', v2, ICE)]):
            g = eio(prog(t, t0 + 0.2 + 0.3 * j, t0 + 0.9 + 0.3 * j)); yy = yc - 25 + j * 80
            label(main, nm, 205, yy, a * q, ICE, 28, 'MontBlack', 0)
            bar(main, glow, 320, yy - 22, 320 + 420 * v / 24 * g, yy + 22, col, a * q)
            if g > 0.05: label(main, f'{round(v * g)}%', 845, yy, a * q, col, 44, 'MontBlack', 0)
        label(main, stat, XC, yc + 115, a * q * eo(prog(t, t0 + 1.0, t0 + 1.3)), SUB, 28, 'MontXB', 0)
    pk = R.eback(prog(t, 33.8, 34.3))
    put(main, pill('NO SIGNIFICANT DIFFERENCE', 'MontBlack', 42, NAVY, SKY + (255,), h=82), XC, 1440, a * clamp(pk), clamp(pk, 0, 1.2))
    label(main, 'HIP ATTACK Investigators  ·  Lancet 2020', XC, 1560, a * eo(prog(t, 30.9, 31.3)), SUB, 28, 'MontXB', 0)

TIPS = [('Aim for theatre within 24 h', 'COMPLICATIONS RISE AFTER A 24 H WAIT', 'Pincus et al. JAMA 2017  ·  42,230 patients'),
        ('48 h is the ceiling, not the target', 'LINKED TO LOWER 1-YEAR MORTALITY', 'Klestil et al. Sci Rep 2018  ·  RR 0.80'),
        ('A 6 h goal: no significant drop in deaths', '90-DAY DEATHS 9% VS 10%, P = 0.40', 'HIP ATTACK  ·  Lancet 2020')]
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
    big = fit('UNDER 48 H', 'MontBlack', 120, WHITE, 880)
    put(glow, big, XC, 470, a * 0.35 * clamp(p), clamp(p, 0, 1.2)); put(main, big, XC, 470, a * clamp(p), clamp(p, 0, 1.2))
    label(main, 'linked to 20% lower 1-year mortality', XC, 590, a * eo(prog(t, 43.9, 44.4)), GOOD, 40, 'MontBlack', 0)
    label(main, 'aim for 24 h  ·  6 h goal: no significant gain', XC, 660, a * eo(prog(t, 44.2, 44.7)), ICE, 34, 'MontXB', 0)
    q = eo(prog(t, 44.6, 45.2))
    refs = ['Klestil T, et al. Sci Rep 2018;8(1):13933', 'Pincus D, et al. JAMA 2017;318(20):1994–2003',
            'HIP ATTACK Investigators.', 'Lancet 2020;395(10225):698–708']
    put(main, card(880, 330, fill=(24, 44, 70, 160), outline=SKY + (80,)), XC, 926, a * q)
    for i, r_ in enumerate(refs):
        put(main, fit(r_, 'MontXB', 30, ICE, 820), XC, (830, 900, 970, 1022)[i], a * q)
    label(main, 'Save it  ·  Share it with a colleague', XC, 1260, a * eo(prog(t, 45.2, 45.8)), WHITE, 38, 'MontXB', 1)

SCENES = [s1, s2, s3, s4, s5, s6, s7]
if __name__ == '__main__':
    main_cli(TL, SCENES, hook_end=2.8, resume=3.4)
