"""Orthojets EP49 - CLINICAL RULES #10 - Nottingham Hip Fracture Score (NHFS): who is high risk before theatre?
Sources (verified on PubMed abstracts / PMC full text, 2026-12-14; PubMed is the only verification source):
  Maxwell MJ, Moran CG, Moppett IK. Development and validation of a preoperative scoring system to predict 30 day
    mortality in patients undergoing hip fracture surgery. Br J Anaesth 2008;101(4):511-7. PMID 18723517,
    doi 10.1093/bja/aen236. Cohort, Queen's Medical Centre Nottingham, 7 yr, 4,967 patients. Independent predictors of
    30-day mortality: age (66-85, 86 or older), male sex, 2 or more co-morbidities, mini-mental test score 6/10 or less,
    admission Hb 10 g/dL or less, living in an institution, malignant disease. Score to be used on admission.
    AUC 0.719 (SE 0.018); observed vs predicted deaths chi2 P = 0.79.
  Points (PMC full text): age 65 or less 0, 66-85 = 3, 86 or older = 4; male 1; admission Hb 10 g/dL (100 g/L) or less
    1; AMTS 6/10 or less 1; living in an institution 1; 2 or more comorbidities 1; malignancy in the last 20 years 1;
    total 0-10. Sun L et al. Orthop Surg 2023;15(4):1096-1103 (PMID 36794402, PMC10102292, doi 10.1111/os.13624: age
    0/3/4, male 1, Hb 1, malignancy within 20 y 1, comorbidities 2 or more 1); NHFS in distal femoral fractures, Cureus 2021, PMID
    34873498, PMC8635683, doi 10.7759/cureus.19139 (Table 1: all 7 items incl. AMTS 6 or less = 1, institution = 1,
    maximum score 10; Table 2 predicted 30-day mortality by score 0-10: 0.7, 1.1, 1.7, 2.7, 4.4, 6.9, 11, 16, 24, 34,
    45 %); van Rijckevorsel VAJIM et al. Clin Interv Aging 2021 PMID 34456563, PMC8387735, doi 10.2147/CIA.S321287 (cut-offs
    incl. AMTS 6 or less of 10 and 2 or more comorbidities; "scores range between 0 and 10 ... predicted mortality for
    patients scoring 0 is 0.7% and increases to 45% in patients scoring 10"; modified 2012 equation
    100/(1+exp(5.012 - 0.481 x NHFS)): score 5 = 6.9 %, score 6 = 10.7 %).
  Moppett IK et al. Nottingham Hip Fracture Score: longitudinal and multi-assessment. Br J Anaesth 2012;109(4):546-50.
    PMID 22728204, doi 10.1093/bja/aes187. 3 UK units (4,804 + 585 + 1,901 patients). Original equation overestimates
    mortality in the higher-risk groups; modified (recalibrated) equation shows good calibration in all three centres.
  Wiles MD et al. NHFS as a predictor of one year mortality. Br J Anaesth 2011;106(4):501-4. PMID 21278153,
    doi 10.1093/bja/aeq405. 6,202 patients, 1999-2009. Overall mortality 8.3% at 30 days, 29.3% at 1 yr. NHFS 4 or
    less = low risk, 5 or more = high risk. Survival low vs high risk: 30 days 96.5% vs 86.3%; 1 yr 84.1% vs 54.5%
    (P under 0.001). Setting not stated in the abstract (authors at University of Nottingham).
  Olsen F et al. Validation of the NHFS ... in a Swedish cohort. Acta Anaesthesiol Scand 2021;65(10):1413-20.
    PMID 34363201, doi 10.1111/aas.13966. 1,864 patients over 60, 213 deaths within 30 days. C-statistic 0.64 for NHFS
    (0.62 ASA). Observed/expected vs the 2012 formula 1.37: NHFS underestimated mortality; recalibration improved it.
  Diagram: AP of the LEFT hip (same verified geometry as ep35_hip_fracture_48h, kit/femur.py): intertrochanteric
  fracture from the lateral cortex below the greater trochanter to the medial cortex at the lesser trochanter. The
  scoreboard shows the 7 items with their points; the example patient (82-year-old man, Hb 9.4 g/dL) scores
  3 + 1 + 1 = 5. Bar chart drawn to scale of the predicted 30-day mortality table.
"""
import os, sys, math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageChops
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'kit'))
from ep_common import *
import femur as FEM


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


TL = Timeline(50.0, [(8.8, 1.2), (16.0, 1.0), (21.6, 1.6), (29.4, 1.6), (35.6, 1.6), (42.6, 1.6), (49.0, 0.8)])

def chip(main, glow, txt, x, y, col, a, w=150, h=70, size=38):
    if a <= 0: return
    bar(main, glow, x - w / 2, y - h / 2, x + w / 2, y + h / 2, col, a, 22)
    put(main, tl(txt, 'MontBlack', size, NAVY), x, y, a)

# ------------------------------------------------------------------ scenes
def s1(t, main, glow, fx):                                     # HOOK / cover
    a = win(t, 0, 3.4, 0.0, 0.4)
    if a <= 0: return
    put(main, pill('CLINICAL RULES  #10', 'MontXB', 34, NAVY, SKY + (255,), h=70), W / 2, 410, a * eo(prog(t, 0.0, 0.3)))
    q = eo(prog(t, 0.0, 0.25))
    put(main, fit('Hip fracture, age 82:', 'MontXB', 46, ICE, 900), W / 2, 500, a * q)
    put(main, fit('high risk before theatre?', 'MontXB', 46, ICE, 900), W / 2, 560, a * q)
    p = R.eback(prog(t, 0.05, 0.5))
    k1 = fit('NHFS 5+', 'MontBlack', 190, WHITE, 860)
    put(glow, k1, W / 2, 705, a * 0.3 * clamp(p), clamp(p, 0, 1.2)); put(main, k1, W / 2, 705, a * clamp(p), clamp(p, 0, 1.2))
    fx['flash'] += 0.2 * math.exp(-((t - 0.45) / 0.08) ** 2)
    p2 = R.eback(prog(t, 0.2, 0.65))
    put(main, fit('NOTTINGHAM HIP FRACTURE SCORE', 'MontBlack', 50, SKY, 880, track=1), W / 2, 850, a * clamp(p2), clamp(p2, 0, 1.2))
    q = eo(prog(t, 0.6, 1.1))
    put(main, pill('30-DAY SURVIVAL 86.3% VS 96.5%', 'MontBlack', 32, NAVY, WARN + (255,), h=72), W / 2, 950 + 20 * (1 - q), a * q)
    hq = eo(prog(t, 0.0, 0.3)); s = 0.86; cr = 640; cx, cy = 540, 1360
    put(main, hip(True, s, cr), cx, cy, a * hq)
    fracture_line(main, glow, cx, cy, s, a * eo(prog(t, 0.3, 1.0)), t, cr)

def s2(t, main, glow, fx):                                     # centrepiece: the hip fracture, scored on admission
    a = win(t, 3.3, 10.6, 0.35, 0.4)
    if a <= 0: return
    p = eo(prog(t, 3.4, 3.9))
    put(main, fit('THE PATIENT', 'MontBlack', 66, WHITE, 900, track=3), W / 2, 250, a * p, 1, 10 * (1 - p))
    label(main, 'man, 82  ·  hip fracture  ·  left hip AP', W / 2, 325, a * eo(prog(t, 3.6, 4.1)), SKY, 34, 'MontXB', 0)
    cx, cy, s, cr = 560, 820, 0.95, 760
    q = eo(prog(t, 3.6, 4.3))
    broken = t >= 5.6
    put(main, hip(broken, s, cr), cx, cy + 20 * (1 - q), a * q)
    pointer(main, a * eo(prog(t, 4.2, 4.7)), bp(cx, cy, s, (150, 128), cr), 215, 545, 'FEMORAL HEAD', ICE, 30)
    pointer(main, a * eo(prog(t, 4.5, 5.0)), bp(cx, cy, s, (352, 140), cr), 790, 525, 'GREATER TROCH.', ICE, 30)
    pointer(main, a * eo(prog(t, 4.8, 5.3)), bp(cx, cy, s, (240, 330), cr), 210, 1020, 'LESSER TROCH.', ICE, 30)
    fa = a * eo(prog(t, 5.6, 6.4))
    fracture_line(main, glow, cx, cy, s, fa, t, cr)
    pointer(main, a * eo(prog(t, 6.2, 6.6)), bp(cx, cy, s, (330, 232), cr), 830, 1110, 'INTERTROCH.', WARN, 30)
    label(main, 'FRACTURE', 830, 1150, a * eo(prog(t, 6.2, 6.6)), WARN, 30, 'MontXB', 2)
    q = eo(prog(t, 7.0, 7.5))
    if q > 0:
        y = 1440 + 20 * (1 - q)
        put(main, card(880, 300, outline=SKY + (150,)), XC, y, a * q)
        label(main, 'SCORE IT ON ADMISSION', XC, y - 90, a * q, WHITE, 44, 'MontBlack', 1)
        label(main, 'predicts death within 30 days of surgery', XC, y - 20, a * q, ICE, 31, 'MontXB', 0)
        label(main, '4,967 patients  ·  7 years  ·  AUC 0.719', XC, y + 40, a * q * eo(prog(t, 7.4, 7.8)), SKY, 31, 'MontXB', 0)
        label(main, 'Maxwell et al.  ·  Br J Anaesth 2008', XC, y + 100, a * q * eo(prog(t, 7.6, 8.0)), SUB, 28, 'MontXB', 0)

ITEMS = [('AGE 66–85  ·  86 OR OLDER', '3 / 4', True), ('MALE SEX', '+1', True),
         ('ADMISSION Hb 10 g/dL OR LESS', '+1', True), ('AMTS 6/10 OR LESS', '+1', False),
         ('LIVES IN AN INSTITUTION', '+1', False), ('2 OR MORE COMORBIDITIES', '+1', False),
         ('MALIGNANCY IN LAST 20 YEARS', '+1', False)]
def s3(t, main, glow, fx):                                     # the 7 items + the example patient
    a = win(t, 10.4, 22.6, 0.35, 0.4)
    if a <= 0: return
    p = R.eback(prog(t, 10.5, 11.0))
    put(main, tl('THE 7 ITEMS', 'MontBlack', 74, WHITE, track=2), W / 2, 255, a * clamp(p), clamp(p, 0, 1.2))
    label(main, 'one point each, age up to 4  ·  total 0–10', W / 2, 335, a * eo(prog(t, 10.7, 11.2)), SKY, 32, 'MontXB', 0)
    ex = prog(t, 16.4, 16.9)
    for i, (txt, pts, hit) in enumerate(ITEMS):
        q = eo(prog(t, 11.2 + 0.55 * i, 11.6 + 0.55 * i))
        if q <= 0: continue
        y = 445 + i * 108
        on = hit and t >= 16.4 + 0.5 * [0, 1, 2][min(i, 2)]
        put(main, card(880, 92, fill=(30, 54, 84, 190), outline=(WARN if on else SKY) + (200 if on else 90,), r=26),
            XC + 30 * (1 - q), y, a * q)
        lab = fit(txt, 'MontBlack', 34, WHITE if (on or ex <= 0) else ICE, 640, track=0)
        put(main, lab, 115 + lab.width / 2 + 30 * (1 - q), y, a * q)
        chip(main, glow, pts, 860, y, WARN if on else SKY, a * q, w=150, h=62, size=34)
    q = eo(prog(t, 16.0, 16.4))
    if q > 0:
        y = 1330 + 20 * (1 - q)
        put(main, card(880, 230, outline=WARN + (170,)), XC, y, a * q)
        label(main, 'MAN, 82  ·  Hb 9.4 g/dL', XC, y - 62, a * q, WHITE, 40, 'MontBlack', 1)
        sums = ['3', '3 + 1', '3 + 1 + 1', '3 + 1 + 1 = 5']
        k = 0 if t < 16.9 else 1 if t < 17.4 else 2 if t < 17.9 else 3
        put(main, tl(sums[k], 'MontBlack', 76, WARN if k == 3 else ICE), XC, y + 30, a * q)
    pk = R.eback(prog(t, 18.2, 18.7))
    put(main, pill('NHFS 5  =  HIGH RISK', 'MontBlack', 46, NAVY, WARN + (255,), h=86), XC, 1530, a * clamp(pk), clamp(pk, 0, 1.2))
    label(main, 'Maxwell BJA 2008  ·  Cureus 2021  ·  Orthop Surg 2023', XC, 1650, a * eo(prog(t, 11.4, 11.9)), SUB, 30, 'MontXB', 0)

MORT = [0.7, 1.1, 1.7, 2.7, 4.4, 6.9, 11, 16, 24, 34, 45]
def s4(t, main, glow, fx):                                     # predicted 30-day mortality by score (2012 equation)
    a = win(t, 22.4, 30.4, 0.35, 0.4)
    if a <= 0: return
    label(main, 'PREDICTED 30-DAY MORTALITY', W / 2, 255, a * eo(prog(t, 22.5, 23.0)), WHITE, 44, 'MontBlack', 1)
    label(main, 'by NHFS  ·  recalibrated 2012 equation', W / 2, 335, a * eo(prog(t, 22.7, 23.2)), SKY, 32, 'MontXB', 0)
    base_y, sc = 1290, 16.0
    d = ImageDraw.Draw(main)
    q = eo(prog(t, 22.8, 23.2))
    d.line([(100, base_y), (940, base_y)], fill=ICE + (int(200 * a * q),), width=3)
    for i, v in enumerate(MORT):
        x = 140 + i * 76
        g = eio(prog(t, 23.2 + 0.18 * i, 23.9 + 0.18 * i))
        col = GOOD if i <= 4 else WARN
        if g > 0.02: bar(main, glow, x - 27, base_y - v * sc * g, x + 27, base_y, col, a, 12)
        label(main, str(i), x, base_y + 40, a * q, WHITE if i == 5 else ICE, 32, 'MontBlack', 0)
        if g > 0.6:
            vs = f'{v:g}'
            label(main, vs, x, base_y - v * sc - 30, a * eo(prog(t, 23.6 + 0.18 * i, 24.0 + 0.18 * i)), col, 28, 'MontBlack', 0)
    label(main, 'NHFS', XC, base_y + 92, a * q, SUB, 28, 'MontXB', 2)
    q = eo(prog(t, 25.6, 26.1))
    if q > 0:
        xl = 140 + 4.5 * 76
        for yy in range(620, base_y, 34):
            d.line([(xl, yy), (xl, yy + 18)], fill=WHITE + (int(200 * a * q),), width=4)
        label(main, 'LOW RISK', 290, 900, a * q, GOOD, 36, 'MontBlack', 1)
        label(main, 'HIGH RISK', 610, 660, a * q, WARN, 36, 'MontBlack', 1)
        label(main, '5 or more', 610, 708, a * q, WARN, 30, 'MontXB', 0)
    q = eo(prog(t, 26.6, 27.1))
    if q > 0:
        y = 1510 + 20 * (1 - q)
        put(main, card(880, 150, outline=SKY + (140,)), XC, y, a * q)
        label(main, 'score 5 = 6.9%  ·  score 10 = 45%', XC, y, a * q, WHITE, 40, 'MontBlack', 0)
    label(main, 'Moppett et al.  ·  Br J Anaesth 2012', XC, 1650, a * eo(prog(t, 23.0, 23.4)), SUB, 28, 'MontXB', 0)

def s5(t, main, glow, fx):                                     # the cut-off: 4 or less vs 5 or more (Wiles 2011)
    a = win(t, 30.2, 36.6, 0.35, 0.4)
    if a <= 0: return
    p = R.eback(prog(t, 30.3, 30.8))
    put(main, tl('THE CUT-OFF: 5', 'MontBlack', 76, WHITE, track=2), W / 2, 255, a * clamp(p), clamp(p, 0, 1.2))
    label(main, '6,202 hip fracture patients  ·  1999–2009', W / 2, 335, a * eo(prog(t, 30.5, 31.0)), SKY, 32, 'MontXB', 0)
    rows = [(30.8, '30-DAY SURVIVAL', 96.5, 86.3), (32.0, '1-YEAR SURVIVAL', 84.1, 54.5)]
    for i, (t0, head, v1, v2) in enumerate(rows):
        q = eo(prog(t, t0, t0 + 0.45))
        if q <= 0: continue
        yc = 600 + i * 380 + 20 * (1 - q)
        put(main, card(880, 340, outline=SKY + (140,)), XC, yc, a * q)
        label(main, head, XC, yc - 120, a * q, WHITE, 42, 'MontBlack', 1)
        for j, (nm, v, col) in enumerate([('NHFS 0–4', v1, GOOD), ('NHFS 5+', v2, WARN)]):
            g = eio(prog(t, t0 + 0.2 + 0.4 * j, t0 + 0.9 + 0.4 * j)); yy = yc - 25 + j * 105
            label(main, nm, 195, yy, a * q, ICE, 32, 'MontBlack', 0)
            bar(main, glow, 300, yy - 28, 300 + 420 * v / 100 * g, yy + 28, col, a * q)
            if g > 0.05: label(main, f'{v * g:.1f}%', 845, yy, a * q, col, 44, 'MontBlack', 0)
    pk = R.eback(prog(t, 33.4, 33.9))
    put(main, pill('FLAG 5+ BEFORE THEATRE', 'MontBlack', 46, NAVY, SKY + (255,), h=86), XC, 1320, a * clamp(pk), clamp(pk, 0, 1.2))
    label(main, 'overall: 8.3% dead at 30 days, 29.3% at 1 year', XC, 1430, a * eo(prog(t, 33.8, 34.3)), ICE, 31, 'MontXB', 0)
    label(main, 'Wiles et al.  ·  Br J Anaesth 2011', XC, 1650, a * eo(prog(t, 31.0, 31.4)), SUB, 28, 'MontXB', 0)

TIPS = [('Score it on admission', '7 items, all known on admission', 'Maxwell et al. BJA 2008  ·  4,967 patients'),
        ('5 or more = high risk', '1-YEAR SURVIVAL 54.5% VS 84.1%', 'Wiles et al. BJA 2011  ·  6,202 patients'),
        ('Check it in your own unit', 'SWEDEN: C-STATISTIC ONLY 0.64', 'Olsen et al. 2021  ·  1,864 patients')]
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
    big = fit('NHFS 5+', 'MontBlack', 140, WHITE, 880)
    put(glow, big, XC, 470, a * 0.35 * clamp(p), clamp(p, 0, 1.2)); put(main, big, XC, 470, a * clamp(p), clamp(p, 0, 1.2))
    label(main, 'high risk before theatre', XC, 590, a * eo(prog(t, 43.9, 44.4)), WARN, 42, 'MontBlack', 0)
    label(main, '30-day survival 86.3% vs 96.5%', XC, 660, a * eo(prog(t, 44.2, 44.7)), ICE, 34, 'MontXB', 0)
    q = eo(prog(t, 44.6, 45.2))
    refs = ['Maxwell MJ, et al. Br J Anaesth 2008;101(4):511–7', 'Wiles MD, et al. Br J Anaesth 2011;106(4):501–4',
            'Moppett IK, et al. Br J Anaesth 2012;109(4):546–50', 'Olsen F, et al. Acta Anaesth Scand 2021;65:1413–20']
    put(main, card(880, 340, fill=(24, 44, 70, 160), outline=SKY + (80,)), XC, 926, a * q)
    for i, r_ in enumerate(refs):
        put(main, fit(r_, 'MontXB', 30, ICE, 820), XC, 820 + i * 72, a * q)
    label(main, 'Save it  ·  Share it with a colleague', XC, 1260, a * eo(prog(t, 45.2, 45.8)), WHITE, 38, 'MontXB', 1)

SCENES = [s1, s2, s3, s4, s5, s6, s7]
if __name__ == '__main__':
    main_cli(TL, SCENES, hook_end=2.8, resume=3.4)
