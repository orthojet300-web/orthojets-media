"""Orthojets EP37 - DON'T MISS #10 - X-ray normal, cannot weight-bear: occult hip fracture and the MRI.
Sources (verified on PubMed abstracts / metadata, 2026-12-01; PubMed is the only verification source):
  Haubro M, Stougaard C, Torfing T, Overgaard S. Sensitivity and specificity of CT- and MRI-scanning in evaluation of
    occult fracture of the proximal femur. Injury 2015;46(8):1557-61. PMID 26015154, doi 10.1016/j.injury.2015.05.006.
    67 patients (27 men, 40 women, mean age 80.5) seen in the emergency room with hip pain after a fall, inability to
    stand and a primary X-ray WITHOUT fracture; all had both CT and MRI. MRI used as the gold standard.
    15 fractures of the proximal femur found (15/67 = 22%): 7 intertrochanteric, 3 femoral neck, 5 greater trochanter.
    Two fractures were not identified by CT and four changed fracture location; among those, three patients underwent
    surgery. CT sensitivity 0.87 (95% CI 0.60-0.98). Conclusion: MRI had higher diagnostic accuracy than CT for occult
    hip fractures.
  Kirby MW, Spritzer C. Radiographic detection of hip and pelvic fractures in the emergency department.
    AJR Am J Roentgenol 2010;194(4):1054-60. PMID 20308510, doi 10.2214/AJR.09.3295.
    All MRIs of the pelvis / lower extremity ordered by the ED after radiography, July 2005 - June 2008: 92 patients,
    97 examinations (77 women, 15 men, mean age 70.8). 13 patients (14%) with NORMAL radiographs had 23 fractures on MRI
    (6 hip and 17 pelvic). In 43 of the 59 patients (73%) without a fracture on MRI, MRI suggested another pain generator
    (muscle oedema and tears, trochanteric bursitis, hamstring tendinopathy). ROC area under the curve for detection of
    hip fractures with radiography 0.74. Conclusion: poor sensitivity of radiography for hip and pelvic pain in the ED.
  Diagram: AP of the LEFT hip (medial on the viewer's left), proximal femur from kit/femur.py with the schematic
  hemipelvis of ep17 / ep35. X-ray: intact cortices, no visible line. MRI (schematic coronal T1): fatty marrow bright,
  cortex dark, a non-displaced intertrochanteric fracture shown as a dark low-signal line from the lateral cortex below
  the greater trochanter to the medial cortex at the lesser trochanter, with surrounding low-signal marrow oedema
  (intertrochanteric = the commonest occult fracture in Haubro: 7 of 15). Bars are drawn to scale of the quoted counts.
"""
import os, sys, math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'kit'))
from ep_common import *
import femur as FEM

TL = Timeline(50.0, [(9.8, 1.4), (17.6, 1.4), (23.4, 1.2), (27.6, 1.0), (33.0, 1.2), (36.0, 0.8), (42.6, 1.6),
                     (49.0, 1.4)])

XRAY = (168, 208, 242)
SS = 2
OX, OY = 40, 110
CWD, CHT = 540, 860
MH = 740                                 # MRI panel height (full rounded frame)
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

def pelvis_mask(fade_edges=True):
    """schematic left hemipelvis on an AP film (same geometry as ep17_garden / ep35)"""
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
    if not fade_edges: return m
    yy, xx = np.mgrid[0:CHT, 0:CWD].astype(np.float32)
    return m * np.clip((yy - 4) / 130, 0, 1) * np.clip((xx - 4) / 110, 0, 1)
PELV_M = pelvis_mask()
PELV_RAW = pelvis_mask(False)
# occult intertrochanteric fracture: lateral cortex below the greater trochanter -> medial cortex at the lesser trochanter
FRACT = [(396, 182), (352, 214), (310, 248), (272, 274), (232, 292)]
_yy, _xx = np.mgrid[0:CHT, 0:CWD].astype(np.float32)

def build_xray():
    lay = Image.new('RGBA', (CWD, CHT))
    lay.alpha_composite(bone_xray(img(PELV_M), XRAY, alpha=0.42, seed=21, cortex=7))
    lay.alpha_composite(bone_xray(img(FEMUR_M), XRAY, alpha=0.97, seed=11, cortex=9))
    fa = np.asarray(lay).copy()
    fa[..., 3] = (fa[..., 3] * np.clip((CHT - 30 - _yy) / 200, 0, 1)).astype(np.uint8)
    return drop_shadow(Image.fromarray(fa), dx=8, dy=14, blur=12, opacity=0.5)

def build_mri(fracture):
    """schematic coronal T1: fat/marrow bright, cortex and muscle dark; fracture + oedema = low signal in the marrow"""
    rng = np.random.default_rng(7)
    noise = np.asarray(Image.fromarray((rng.random((CHT // 3, CWD // 3)) * 255).astype(np.uint8))
                       .resize((CWD, CHT), Image.BICUBIC).filter(ImageFilter.GaussianBlur(2)), np.float32) / 255
    fine = rng.random((CHT, CWD)).astype(np.float32)
    cx0, cy0 = B(HC)
    fem_d = np.asarray(img(FEMUR_M).filter(ImageFilter.MaxFilter(11)).filter(ImageFilter.GaussianBlur(1)), np.float32) / 255
    pel = PELV_RAW * np.clip((cy0 + 20 - _yy) / 12, 0, 1)          # acetabular roof + ilium only (coronal slice)
    pel = np.clip(pel - fem_d, 0, 1)                                          # dark joint space all round the head
    bones = np.maximum(FEMUR_M, pel)
    # soft tissue: muscle (intermediate-dark) with bright fat planes; subcutaneous fat laterally
    tissue = 0.30 + 0.06 * noise
    tissue = tissue + np.clip((_xx - 470) / 60, 0, 1) * 0.25                  # subcutaneous fat, lateral edge                  # subcutaneous fat, lateral edge
    inner = np.maximum(*(np.asarray(img(b_).filter(ImageFilter.MinFilter(13)).filter(ImageFilter.GaussianBlur(1.5)), np.float32) / 255 for b_ in (FEMUR_M, pel)))
    cortex = np.clip(bones - inner, 0, 1)
    marrow = inner * (0.80 + 0.12 * noise + 0.05 * fine)
    sig = tissue * (1 - bones) + marrow * inner + 0.08 * cortex
    # acetabular cartilage / joint line: thin intermediate rim around the head
    cx, cy = B(HC); rr = np.hypot(_xx - cx, _yy - cy)
    if fracture:
        line = arr(mask_poly(FRACT, smooth=True, width=7)).copy()
        line = np.asarray(img(line).filter(ImageFilter.GaussianBlur(1.6)), np.float32) / 255
        oed = np.asarray(img(arr(mask_poly(FRACT, smooth=True, width=46))).filter(ImageFilter.GaussianBlur(14)),
                         np.float32) / 255
        sig = sig - inner * (0.40 * oed * (0.8 + 0.4 * noise)) - inner * 0.62 * line
    sig = np.clip(sig, 0, 1)
    sig = sig[:MH]; g = (sig * 235 + 8)
    rgb = np.stack([g * 0.97, g * 0.99, g * 1.03], -1)
    a = np.ones((MH, CWD), np.float32) * 255
    panel = Image.new('L', (CWD * 2, MH * 2)); ImageDraw.Draw(panel).rounded_rectangle((0, 0, CWD * 2 - 1, MH * 2 - 1), 60, fill=255)
    a = a * np.asarray(panel.resize((CWD, MH), Image.LANCZOS), np.float32) / 255
    im = Image.fromarray(np.dstack([np.clip(rgb, 0, 255), a]).astype(np.uint8), 'RGBA')
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((1, 1, CWD - 2, MH - 2), 30, outline=SKY + (200,), width=4)
    pad = 40
    big = Image.new('RGBA', (CWD + 2 * pad, MH + 2 * pad)); big.alpha_composite(im, (pad, pad))
    big = drop_shadow(big, dx=10, dy=16, blur=14, opacity=0.55)
    return big.crop((pad, pad, pad + CWD, pad + MH))

_base = {}
def base(kind):
    if kind not in _base:
        _base[kind] = build_xray() if kind == 'x' else build_mri(kind == 'mf')
    return _base[kind]

_sc = {}
def view(kind, s, crop_y=CHT):
    k = (kind, round(s, 3), crop_y)
    if k not in _sc:
        im = base(kind).crop((0, 0, CWD, crop_y))
        if crop_y < CHT and kind == 'x':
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

def ring(main, glow, c, r, col, a, t):
    if a <= 0: return
    lay = aa_image(W, H); d = ImageDraw.Draw(lay)
    pul = 0.8 + 0.2 * math.sin(t * 5)
    d.ellipse((c[0] - r, c[1] - r, c[0] + r, c[1] + r), outline=col + (int(240 * a * pul),), width=5)
    ImageDraw.Draw(glow).ellipse((c[0] - r, c[1] - r, c[0] + r, c[1] + r), outline=col + (int(90 * a),), width=14)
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

def people(main, x0, y0, n_tot, n_hit, a, t, t0, cols=12, step=62):
    """icon grid: n_tot patients, the first n_hit turn coral one by one"""
    if a <= 0: return
    lay = aa_image(W, H); d = ImageDraw.Draw(lay)
    for i in range(n_tot):
        r_, c_ = divmod(i, cols); x = x0 + c_ * step; y = y0 + r_ * step
        hit = i < n_hit and t >= t0 + 0.06 * i
        col = WARN if hit else (120, 150, 185)
        al = int(255 * a * (1 if hit else 0.75))
        d.ellipse((x - 9, y - 22, x + 9, y - 4), fill=col + (al,))
        d.rounded_rectangle((x - 15, y, x + 15, y + 24), 10, fill=col + (al,))
    main.alpha_composite(lay)

# ------------------------------------------------------------------ scenes
def s1(t, main, glow, fx):                                     # HOOK / cover
    a = win(t, 0, 3.4, 0.0, 0.4)
    if a <= 0: return
    put(main, pill("DON'T MISS  #10", 'MontXB', 34, NAVY, SKY + (255,), h=70), W / 2, 410, a * eo(prog(t, 0.0, 0.3)))
    q = eo(prog(t, 0.0, 0.25))
    put(main, fit('Fall, hip pain, X-ray normal,', 'MontXB', 46, ICE, 900), W / 2, 500, a * q)
    put(main, fit("but she can't weight-bear:", 'MontXB', 46, ICE, 900), W / 2, 560, a * q)
    p = R.eback(prog(t, 0.05, 0.5))
    k1 = fit('SEND HOME?', 'MontBlack', 150, WHITE, 880)
    put(glow, k1, W / 2, 700, a * 0.3 * clamp(p), clamp(p, 0, 1.2)); put(main, k1, W / 2, 700, a * clamp(p), clamp(p, 0, 1.2))
    fx['flash'] += 0.2 * math.exp(-((t - 0.45) / 0.08) ** 2)
    q2 = eo(prog(t, 0.5, 1.0))
    put(main, pill('MRI: 15 FRACTURES IN 67 PATIENTS', 'MontBlack', 29, NAVY, WARN + (255,), padx=26, h=70), W / 2, 845 + 20 * (1 - q2), a * q2)
    hq = eo(prog(t, 0.0, 0.3)); s = 0.74; cr = 740
    put(main, view('x', s, cr), 290, 1300, a * hq)
    put(main, view('mf', s, cr), 745, 1300, a * hq)
    lq = a * eo(prog(t, 0.6, 1.1))
    label(main, 'X-RAY', 290, 1615, lq, ICE, 34, 'MontBlack', 3)
    label(main, 'MRI', 745, 1615, lq, SKY, 34, 'MontBlack', 3)
    ring(main, glow, bp(745, 1300, s, (318, 240), cr), 58, WARN, a * eo(prog(t, 0.8, 1.3)), t)

def s2(t, main, glow, fx):                                     # the "normal" X-ray
    a = win(t, 3.3, 10.4, 0.35, 0.4)
    if a <= 0: return
    p = eo(prog(t, 3.4, 3.9))
    put(main, fit('THE X-RAY', 'MontBlack', 66, WHITE, 900, track=3), W / 2, 250, a * p, 1, 10 * (1 - p))
    label(main, 'illustrative case  ·  age 80  ·  fall  ·  left hip AP', W / 2, 325, a * eo(prog(t, 3.6, 4.1)), SKY, 34, 'MontXB', 0)
    cx, cy, s, cr = 560, 850, 1.0, 760
    q = eo(prog(t, 3.6, 4.3))
    put(main, view('x', s, cr), cx, cy + 20 * (1 - q), a * q)
    pointer(main, a * eo(prog(t, 4.2, 4.7)), bp(cx, cy, s, (150, 128), cr), 215, 560, 'FEMORAL HEAD', ICE, 30)
    pointer(main, a * eo(prog(t, 4.5, 5.0)), bp(cx, cy, s, (222, 196), cr), 150, 900, 'NECK', ICE, 30)
    pointer(main, a * eo(prog(t, 4.8, 5.3)), bp(cx, cy, s, (352, 140), cr), 790, 540, 'GREATER TROCH.', ICE, 30)
    pointer(main, a * eo(prog(t, 5.1, 5.6)), bp(cx, cy, s, (240, 330), cr), 210, 1060, 'LESSER TROCH.', ICE, 30)
    qc = eo(prog(t, 6.0, 6.6))
    if qc > 0:
        ring(main, glow, bp(cx, cy, s, (300, 230), cr), 120, GOOD, a * qc, t)
        label(main, 'CORTICES INTACT', 790, 1250, a * qc, GOOD, 32, 'MontBlack', 1)
        label(main, 'no line seen', 790, 1298, a * qc, ICE, 30, 'MontXB', 0)
    q = eo(prog(t, 7.4, 7.9))
    if q > 0:
        y = 1470 + 20 * (1 - q)
        put(main, card(880, 210, outline=WARN + (160,)), XC, y, a * q)
        label(main, "BUT SHE STILL CAN'T STAND", XC, y - 40, a * q, WHITE, 42, 'MontBlack', 1)
        label(main, 'hip pain after a fall  ·  unable to stand', XC, y + 36, a * q, SUB, 30, 'MontXB', 0)

def s3(t, main, glow, fx):                                     # the MRI shows it
    a = win(t, 10.2, 18.0, 0.35, 0.4)
    if a <= 0: return
    p = eo(prog(t, 10.3, 10.8))
    put(main, fit('THE MRI', 'MontBlack', 66, WHITE, 900, track=3), W / 2, 250, a * p, 1, 10 * (1 - p))
    label(main, 'schematic coronal T1  ·  same hip', W / 2, 325, a * eo(prog(t, 10.5, 11.0)), SKY, 34, 'MontXB', 0)
    cx, cy, s, cr = 395, 850, 0.9, 740
    q = eo(prog(t, 10.5, 11.2))
    fr = t >= 12.2
    put(main, view('mf' if fr else 'm', s, cr), cx, cy + 20 * (1 - q), a * q)
    if fr: fx['flash'] += 0.15 * math.exp(-((t - 12.2) / 0.08) ** 2)
    pointer(main, a * eo(prog(t, 11.2, 11.7)), bp(cx, cy, s, (284, 520), cr), 800, 1250, 'BRIGHT MARROW', ICE, 30)
    qf = eo(prog(t, 12.4, 12.9))
    if qf > 0:
        ring(main, glow, bp(cx, cy, s, (316, 238), cr), 100, WARN, a * qf, t)
        label(main, 'DARK LINE', 815, 640, a * qf, WARN, 38, 'MontBlack', 1)
        label(main, '+ marrow oedema', 815, 690, a * qf, ICE, 30, 'MontXB', 0)
    q3 = eo(prog(t, 13.6, 14.1))
    pointer(main, a * q3, bp(cx, cy, s, (300, 252), cr), 825, 1000, 'INTERTROCH.', WARN, 30)
    q = eo(prog(t, 15.0, 15.5))
    if q > 0:
        y = 1490 + 20 * (1 - q)
        put(main, card(880, 210, outline=SKY + (160,)), XC, y, a * q)
        label(main, 'OCCULT FRACTURE', XC, y - 40, a * q, WHITE, 44, 'MontBlack', 2)
        label(main, 'invisible on the X-ray, seen on MRI', XC, y + 36, a * q, SUB, 30, 'MontXB', 0)

def s4(t, main, glow, fx):                                     # Haubro 2015
    a = win(t, 17.8, 28.6, 0.35, 0.4)
    if a <= 0: return
    label(main, 'HOW OFTEN?', W / 2, 255, a * eo(prog(t, 17.9, 18.4)), WHITE, 66, 'MontBlack', 2)
    label(main, '67 patients  ·  mean age 80.5  ·  normal X-ray', W / 2, 335, a * eo(prog(t, 18.1, 18.6)), SKY, 32, 'MontXB', 0)
    label(main, 'fall, hip pain, unable to stand  ·  CT + MRI in all', W / 2, 385, a * eo(prog(t, 18.3, 18.8)), SUB, 28, 'MontXB', 0)
    q = eo(prog(t, 18.6, 19.0))
    people(main, 200, 490, 67, 15, a * q, t, 19.4, cols=12, step=62)
    pk = R.eback(prog(t, 20.6, 21.1))
    if pk > 0:
        big = tl('15 IN 67  (22%)', 'MontBlack', 92, WARN)
        put(glow, big, XC, 950, a * 0.3 * clamp(pk), clamp(pk, 0, 1.2)); put(main, big, XC, 950, a * clamp(pk), clamp(pk, 0, 1.2))
        label(main, 'proximal femur fractures found on MRI', XC, 1035, a * eo(prog(t, 20.9, 21.4)), WHITE, 34, 'MontXB', 0)
    q = eo(prog(t, 21.8, 22.3))
    if q > 0:
        yc = 1300 + 20 * (1 - q)
        put(main, card(880, 360, outline=SKY + (150,)), XC, yc, a * q)
        label(main, 'WHERE WAS IT?', XC, yc - 125, a * q, WHITE, 38, 'MontBlack', 2)
        for j, (nm, v) in enumerate([('INTERTROCH.', 7), ('GREATER TR.', 5), ('NECK', 3)]):
            g = eio(prog(t, 22.2 + 0.3 * j, 22.9 + 0.3 * j)); yy = yc - 45 + j * 80
            label(main, nm, 205, yy, a * q, ICE, 30, 'MontBlack', 0)
            bar(main, glow, 340, yy - 24, 340 + 420 * v / 7 * g, yy + 24, SKY, a * q)
            if g > 0.05: label(main, f'{round(v * g)}', 830, yy, a * q, WHITE, 46, 'MontBlack', 0)
    label(main, 'Haubro et al.  ·  Injury 2015', XC, 1620, a * eo(prog(t, 19.0, 19.4)), SUB, 30, 'MontXB', 0)

def s5(t, main, glow, fx):                                     # CT vs MRI + Kirby 2010
    a = win(t, 28.4, 37.0, 0.35, 0.4)
    if a <= 0: return
    label(main, 'CT CAN MISS IT', W / 2, 255, a * eo(prog(t, 28.5, 29.0)), WHITE, 66, 'MontBlack', 2)
    label(main, 'same 67 patients  ·  MRI more accurate than CT', W / 2, 335, a * eo(prog(t, 28.7, 29.2)), SKY, 32, 'MontXB', 0)
    q = eo(prog(t, 29.2, 29.7))
    if q > 0:
        yc = 560 + 20 * (1 - q)
        put(main, card(880, 320, outline=WARN + (160,)), XC, yc, a * q)
        label(main, 'CT SENSITIVITY', XC, yc - 105, a * q, WHITE, 40, 'MontBlack', 2)
        pk = R.eback(prog(t, 29.6, 30.1))
        put(main, tl('87%', 'MontBlack', 110, WARN), XC, yc - 5, a * clamp(pk), clamp(pk, 0, 1.2))
        label(main, '95% CI 60–98%  ·  missed 2 of 15  ·  4 changed site', XC, yc + 105, a * eo(prog(t, 30.2, 30.6)), ICE, 30, 'MontXB', 0)
    q = eo(prog(t, 31.4, 31.9))
    if q > 0:
        yc = 1010 + 20 * (1 - q)
        label(main, 'ED MRI AFTER X-RAY  ·  92 PATIENTS', XC, yc - 140, a * q, SKY, 34, 'MontBlack', 1)
        put(main, card(880, 230, outline=SKY + (150,)), XC, yc, a * q)
        label(main, 'NORMAL X-RAY, YET FRACTURED', XC, yc - 55, a * q, WHITE, 38, 'MontBlack', 1)
        label(main, '13 of 92 patients (14%)', XC, yc + 5, a * q, ICE, 32, 'MontXB', 0)
        label(main, '23 fractures on MRI: 6 hip + 17 pelvic', XC, yc + 60, a * q, WARN, 32, 'MontBlack', 0)
    q = eo(prog(t, 33.2, 33.7))
    if q > 0:
        yc = 1400 + 20 * (1 - q)
        put(main, card(880, 230, outline=GOOD + (150,)), XC, yc, a * q)
        label(main, 'NO FRACTURE ON MRI?', XC, yc - 72, a * q, WHITE, 40, 'MontBlack', 1)
        label(main, '73% had a possible pain source', XC, yc - 18, a * q, GOOD, 34, 'MontBlack', 0)
        label(main, 'muscle oedema or tears  ·  trochanteric bursitis', XC, yc + 34, a * q, SUB, 30, 'MontXB', 0)
        label(main, 'hamstring tendinopathy', XC, yc + 76, a * q, SUB, 30, 'MontXB', 0)
    label(main, 'Haubro, Injury 2015  ·  Kirby, AJR 2010', XC, 1625, a * eo(prog(t, 29.4, 29.8)), SUB, 30, 'MontXB', 0)

TIPS = [("Normal X-ray, can't stand", 'CONSIDER MRI', '15 fractures in 67 patients (22%)'),
        ('CT can miss it', 'CT CAUGHT 13 OF 15 (MRI = REFERENCE)', 'missed 2 of 15 occult fractures'),
        ('Look at the pelvis too', '17 PELVIC + 6 HIP FRACTURES', 'in 13 patients with a normal X-ray')]
def s6(t, main, glow, fx):
    a = win(t, 36.8, 43.4, 0.4, 0.4)
    if a <= 0: return
    label(main, 'TIPS  &  TRICKS', W / 2, 300, a * eo(prog(t, 36.9, 37.4)), SKY, 56, 'MontBlack', 6)
    for i, (h_, sub, ref) in enumerate(TIPS):
        t0 = 37.4 + 1.6 * i; q = eo(prog(t, t0, t0 + 0.5))
        if q <= 0: continue
        y = 580 + i * 340 + 30 * (1 - q)
        put(main, card(880, 290), XC, y, a * q)
        nm = tl(f'0{i + 1}', 'MontBlack', 64, SKY); put(main, nm, 905 - nm.width / 2 + 20, y - 76, a * q)
        lab = fit(h_, 'MontBlack', 42, WHITE, 690); put(main, lab, 125 + lab.width / 2, y - 56, a * q)
        lab = fit(sub, 'MontXB', 32, ICE, 790, track=1); put(main, lab, 125 + lab.width / 2, y + 20, a * q)
        lab = fit(ref, 'MontXB', 30, SKY, 790, track=1); put(main, lab, 125 + lab.width / 2, y + 82, a * q)

def s7(t, main, glow, fx):                                     # takeaway + references
    a = win(t, 43.2, 50.0, 0.4, 0.45)
    if a <= 0: return
    label(main, 'REMEMBER', XC, 330, a * eo(prog(t, 43.3, 43.8)), SKY, 48, 'MontBlack', 14)
    p = R.eback(prog(t, 43.5, 44.1))
    big = fit('NORMAL X-RAY', 'MontBlack', 112, WHITE, 880)
    put(glow, big, XC, 460, a * 0.35 * clamp(p), clamp(p, 0, 1.2)); put(main, big, XC, 460, a * clamp(p), clamp(p, 0, 1.2))
    label(main, 'does not rule out a hip fracture', XC, 570, a * eo(prog(t, 43.9, 44.4)), WARN, 40, 'MontBlack', 0)
    label(main, "still can't stand after a fall? consider MRI", XC, 640, a * eo(prog(t, 44.2, 44.7)), ICE, 34, 'MontXB', 0)
    q = eo(prog(t, 44.6, 45.2))
    refs = ['Haubro M, et al. Injury 2015;46(8):1557–61', 'Kirby MW, Spritzer C.', 'AJR Am J Roentgenol 2010;194(4):1054–60']
    put(main, card(880, 270, fill=(24, 44, 70, 160), outline=SKY + (80,)), XC, 880, a * q)
    for i, r_ in enumerate(refs):
        put(main, fit(r_, 'MontXB', 30, ICE, 820), XC, (800, 880, 940)[i], a * q)
    label(main, 'Save it  ·  Share it with a colleague', XC, 1200, a * eo(prog(t, 45.2, 45.8)), WHITE, 38, 'MontXB', 1)

SCENES = [s1, s2, s3, s4, s5, s6, s7]
if __name__ == '__main__':
    main_cli(TL, SCENES, hook_end=2.8, resume=3.4)
