"""Orthojets EP46 - ORTHO NUMBERS #11 - Hip fracture, post-op Hb 9: transfuse or wait? The FOCUS threshold (8 g/dL)
Sources (verified on PubMed abstracts / PMC full text, 2026-12-15; PubMed is the only verification source):
  Carson JL et al. (FOCUS). N Engl J Med 2011;365(26):2453-62. PMID 22168590, PMC3268062, doi 10.1056/NEJMoa1012452.
    RCT, 47 sites USA + Canada, 2,016 patients aged 50+, cardiovascular disease or risk factors, Hb under 10 g/dL within
    3 days after hip fracture surgery. Mean age 81.6. Liberal = keep Hb 10 g/dL or more; restrictive = symptoms of
    anaemia, or physician discretion if Hb under 8 g/dL. Mean Hb before surgery 11.3, at eligibility screening 9.0.
    Median units 2 vs 0; 59.0% of the restrictive group got no transfusion after randomisation; 65% fewer units.
    Death or inability to walk across a room unaided at 60 days: 35.2% liberal vs 34.7% restrictive (OR 1.01, 95% CI
    0.84-1.22). 60-day death 7.6% vs 6.6% (not significant).
    Symptoms that were indications: chest pain deemed cardiac, congestive heart failure, unexplained tachycardia or
    hypotension unresponsive to fluids. One unit at a time, then reassess. Dementia: transfused when Hb under 8 because
    they might not report symptoms. Excluded: acute MI within 30 days, active bleeding, symptoms of anaemia.
  Carson JL et al. Lancet 2015;385(9974):1183-9. PMID 25499165, doi 10.1016/S0140-6736(14)62286-8. Median follow-up
    3.1 years: deaths 432 vs 409, HR 1.09 (0.95-1.25), p = 0.21.
  Carson JL et al. AABB International Guidelines. JAMA 2023. PMID 37824153, doi 10.1001/jama.2023.12914. Stable
    inpatients: restrictive; clinicians may choose 8 g/dL for orthopaedic surgery or pre-existing cardiovascular disease.
  Zhang J et al. BMC Cardiovasc Disord 2024. PMID 39294606, doi 10.1186/s12872-024-04151-z. Post hoc FOCUS, 805 patients
    with coronary artery disease: in-hospital MI 3.2% liberal vs 6.2% restrictive (OR 0.51, p = 0.048); primary composite
    9.2% vs 9.4% (p = 0.91).
  Carson JL et al. (MINT). N Engl J Med 2023. PMID 37952133, doi 10.1056/NEJMoa2307983. Acute MI + Hb under 10, 3,504
    patients: MI or death at 30 days 16.9% restrictive vs 14.5% liberal (RR 1.15, 0.99-1.34, p = 0.07).
  Diagram: AP of the LEFT hip (kit/femur.py, geometry of ep49) after cephalomedullary nailing of an intertrochanteric
  fracture: trochanteric-entry nail, lag screw at about 130 degrees to the shaft, tip deep in the femoral head.
  The example patient is illustrative. Hb tube drawn to scale.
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


def lerp(a_, b_, r): return a_ + (b_ - a_) * r

# ------------------------------------------------------------------ cephalomedullary nail (bone space)
STEEL = (238, 245, 255)
def stroke(pts, widths):
    """tapered rounded stroke mask through pts with per-point widths, bone space -> canvas"""
    big = Image.new('L', (CWD * SS, CHT * SS)); d = ImageDraw.Draw(big)
    for (p, q, w0, w1) in zip(pts, pts[1:], widths, widths[1:]):
        n = int(max(abs(p[0] - q[0]), abs(p[1] - q[1])) * SS) + 1
        for i in range(n + 1):
            r = i / n; x, y = B((lerp(p[0], q[0], r), lerp(p[1], q[1], r))); w = lerp(w0, w1, r) * SS / 2
            d.ellipse((x * SS - w, y * SS - w, x * SS + w, y * SS + w), fill=255)
    return big.resize((CWD, CHT), Image.LANCZOS)
NAIL = [(338, 108), (322, 210), (305, 310), (297, 380), (284, 560), (274, 705), (262, 860)]
NAIL_M = stroke(NAIL, [40, 40, 36, 29, 28, 28, 28])
LAG0, LAG1 = (354, 333), (135, 122)                    # lateral cortex -> femoral head
_dx, _dy = LAG1[0] - LAG0[0], LAG1[1] - LAG0[1]; _L = math.hypot(_dx, _dy); _u = (_dx / _L, _dy / _L)
LAG_M = stroke([LAG0, LAG1], [24, 22])
def threads():
    big = Image.new('L', (CWD * SS, CHT * SS)); d = ImageDraw.Draw(big); n = (-_u[1], _u[0])
    for i in range(7):
        c = (LAG1[0] - _u[0] * (4 + i * 11), LAG1[1] - _u[1] * (4 + i * 11)); h = 17 if i else 11
        p0 = B((c[0] + n[0] * h - _u[0] * 3, c[1] + n[1] * h - _u[1] * 3)); p1 = B((c[0] - n[0] * h + _u[0] * 3, c[1] - n[1] * h + _u[1] * 3))
        d.line([(p0[0] * SS, p0[1] * SS), (p1[0] * SS, p1[1] * SS)], fill=255, width=5 * SS)
    return big.resize((CWD, CHT), Image.LANCZOS)
LAG_T = ImageChops.lighter(LAG_M, threads())

def build_fixed():
    big = Image.new('L', (CWD * SS, CHT * SS))
    ImageDraw.Draw(big).line([(B(q)[0] * SS, B(q)[1] * SS) for q in FEM.catmull(FRACT_VIS, 8, False)], fill=255, width=6, joint='curve')
    thin = arr(big.resize((CWD, CHT), Image.LANCZOS))
    lay = Image.new('RGBA', (CWD, CHT))
    lay.alpha_composite(bone_xray(img(PELV_M), XRAY, alpha=0.42, seed=21, cortex=7))
    lay.alpha_composite(bone_xray(img(FEMUR_M * (1 - 0.8 * thin)), (140, 184, 226), alpha=0.95, seed=11, cortex=9))
    for m in (LAG_T, NAIL_M):
        lay.alpha_composite(drop_shadow(volume(m, STEEL, 1.0, r=7, relief=0.9), dx=3, dy=5, blur=6, opacity=0.75))
    fa = np.asarray(lay).copy()
    fa[..., 3] = (fa[..., 3] * np.clip((CHT - 30 - _yy) / 200, 0, 1)).astype(np.uint8)
    return drop_shadow(Image.fromarray(fa), dx=8, dy=14, blur=12, opacity=0.5)

_fx = {}
def fixed(s, crop_y=CHT):
    k = (round(s, 3), crop_y)
    if 'b' not in _fx: _fx['b'] = build_fixed()
    if k not in _fx:
        im = _fx['b'].crop((0, 0, CWD, crop_y))
        if crop_y < CHT:
            fa = np.asarray(im).copy(); fy = np.arange(crop_y)[:, None]
            fa[..., 3] = (fa[..., 3] * np.clip((crop_y - 10 - fy) / 110, 0, 1)).astype(np.uint8); im = Image.fromarray(fa)
        _fx[k] = im.resize((int(CWD * s), int(crop_y * s)), Image.LANCZOS)
    return _fx[k]

# ------------------------------------------------------------------ red-cell unit (blood bag)
BLOOD = (188, 44, 58)
_bag = {}
def bag(h, text=True):
    """a red-cell unit hanging from its hook, h px tall, lit like a soft 3-D pouch"""
    h = int(h)
    key = (h, text)
    if key in _bag: return _bag[key]
    S = 3; w0, h0 = 300, 460
    def M(fn):
        im = Image.new('L', (w0 * S, h0 * S)); fn(ImageDraw.Draw(im)); return im.resize((w0 * 2, h0 * 2), Image.LANCZOS)
    R_ = lambda d, b, r, f=255: d.rounded_rectangle([v * S for v in b], r * S, fill=f)
    def pouch(d):
        R_(d, (45, 40, 255, 375), 42); R_(d, (130, 56, 170, 68), 6, 0)
    def ports(d):
        for x in (110, 150, 190): R_(d, (x - 9, 360, x + 9, 418 if x != 150 else 436), 6)
    def blood(d): R_(d, (60, 112, 240, 360), 34)
    lay = Image.new('RGBA', (w0 * 2, h0 * 2))
    lay.alpha_composite(volume(M(ports), (200, 214, 232), 1.0, r=8))
    lay.alpha_composite(volume(M(pouch), (206, 220, 238), 0.92, r=16))
    lay.alpha_composite(volume(M(blood), BLOOD, 1.0, r=34, relief=0.9))
    lay.alpha_composite(volume(M(lambda d: R_(d, (88, 165, 212, 290), 12)), (244, 247, 252), 1.0, r=6, relief=0.3))
    if text:
      t = tl('RBC', 'MontBlack', 80, BLOOD); lay.alpha_composite(t, (w0 - t.width // 2, 2 * 206 - t.height // 2))
      t = tl('1 UNIT', 'MontBlack', 48, NAVY); lay.alpha_composite(t, (w0 - t.width // 2, 2 * 257 - t.height // 2))
    lay = drop_shadow(lay, dx=10, dy=16, blur=14, opacity=0.5)
    _bag[key] = lay.resize((int(w0 * h / h0), h), Image.LANCZOS)
    return _bag[key]

# ------------------------------------------------------------------ Hb tube (to scale)
TX, TY0, TY1, TW = 250, 470, 1290, 120                 # centre x, top (12 g/dL), bottom (6 g/dL), width
def hy(v): return TY1 - (v - 6) / 6 * (TY1 - TY0)
_tube = {}
def tube_glass():
    if 'g' not in _tube:
        m = Image.new('L', (TW + 80, TY1 - TY0 + 160)); big = m.resize((m.width * 3, m.height * 3)); d = ImageDraw.Draw(big)
        d.rounded_rectangle((40 * 3, 30 * 3, (40 + TW) * 3, (TY1 - TY0 + 110) * 3), TW * 1.5, fill=255)
        d.rectangle((40 * 3, 30 * 3, (40 + TW) * 3, 120 * 3), fill=255)
        _tube['m'] = big.resize(m.size, Image.LANCZOS)
        _tube['g'] = drop_shadow(volume(_tube['m'], (96, 126, 164), 0.55, r=16, relief=0.9), dx=8, dy=14, blur=12, opacity=0.45)
        _tube['f'] = volume(_tube['m'], BLOOD, 1.0, r=26, relief=0.9)
    return _tube['g']
def tube(main, a, v):
    if a <= 0: return
    g = tube_glass(); ox, oy = TX - TW // 2 - 40, TY0 - 50
    c = g.copy()
    f = np.asarray(_tube['f']).copy(); lev = hy(v) - oy
    f[..., 3] = (f[..., 3] * np.clip(np.arange(f.shape[0])[:, None] - lev + 0.5, 0, 1)).astype(np.uint8)
    c.alpha_composite(Image.fromarray(f))
    put(main, c, ox + c.width / 2, oy + c.height / 2, a)
    d = ImageDraw.Draw(main)
    d.ellipse((TX - TW / 2 + 3, hy(v) - 11, TX + TW / 2 - 3, hy(v) + 11), fill=(224, 96, 104, int(255 * a)))
    d.ellipse((TX - TW / 2, TY0 - 32, TX + TW / 2, TY0 - 8), fill=(52, 76, 108, int(255 * a)), outline=(170, 194, 222, int(230 * a)), width=4)
    for k in range(6, 13):
        d.line([(TX - TW / 2 - 34, hy(k)), (TX - TW / 2 - 8, hy(k))], fill=ICE + (int(210 * a),), width=4)
        label(main, str(k), TX - TW / 2 - 66, hy(k), a, ICE, 34, 'MontBlack', 0)

TL = Timeline(50.0, [(8.8, 1.2), (16.6, 1.4), (21.8, 1.4), (30.0, 1.8), (36.0, 1.8), (42.8, 1.6), (49.0, 0.8)])

# ------------------------------------------------------------------ scenes
def s1(t, main, glow, fx):                                     # HOOK / cover
    a = win(t, 0, 3.4, 0.0, 0.4)
    if a <= 0: return
    put(main, pill('ORTHO NUMBERS  #11', 'MontXB', 34, NAVY, SKY + (255,), h=70), W / 2, 410, a * eo(prog(t, 0.0, 0.3)))
    q = eo(prog(t, 0.0, 0.25))
    put(main, fit('Hip fracture, post-op Hb 9:', 'MontXB', 48, ICE, 880), W / 2, 500, a * q)
    p = R.eback(prog(t, 0.05, 0.5))
    for i, (txt, yy) in enumerate([('TRANSFUSE', 620), ('OR WAIT?', 755)]):
        k1 = fit(txt, 'MontBlack', 128, WHITE, 860)
        put(glow, k1, W / 2, yy, a * 0.25 * clamp(p), clamp(p, 0, 1.2)); put(main, k1, W / 2, yy, a * clamp(p), clamp(p, 0, 1.2))
    fx['flash'] += 0.2 * math.exp(-((t - 0.45) / 0.08) ** 2)
    q = eo(prog(t, 0.5, 1.0))
    put(main, pill('RCT: 2,016 PATIENTS, ONE NUMBER', 'MontBlack', 32, NAVY, SKY + (255,), h=72), W / 2, 880 + 20 * (1 - q), a * q)
    hq = eo(prog(t, 0.0, 0.3))
    put(main, fixed(0.80, 640), 370, 1215, a * hq)
    sw = 1.0 + 0.012 * math.sin(t * 3)
    b = bag(500); put(main, b, 765, 1190 + 14 * (1 - eo(prog(t, 0.1, 0.6))), a * eo(prog(t, 0.1, 0.5)), sw)

def s2(t, main, glow, fx):                                     # the patient: fixed hip, day 1
    a = win(t, 3.3, 10.6, 0.35, 0.4)
    if a <= 0: return
    p = eo(prog(t, 3.4, 3.9))
    put(main, fit('DAY 1 AFTER SURGERY', 'MontBlack', 62, WHITE, 880, track=2), XC, 250, a * p, 1, 10 * (1 - p))
    label(main, 'woman, 81  ·  ischaemic heart disease', XC, 325, a * eo(prog(t, 3.6, 4.1)), SKY, 34, 'MontXB', 0)
    cx, cy, s, cr = 540, 770, 0.95, 760
    q = eo(prog(t, 3.6, 4.3))
    put(main, fixed(s, cr), cx, cy + 20 * (1 - q), a * q)
    fa = a * eo(prog(t, 5.4, 6.0))
    if fa > 0:
        lay = aa_image(W, H); fracture_line(lay, glow, cx, cy, s, fa, t, cr)
        hole = Image.new('L', (W, H)); m = ImageChops.lighter(NAIL_M, LAG_T).crop((0, 0, CWD, cr)).resize((int(CWD * s), int(cr * s)), Image.LANCZOS)
        hole.paste(m, (int(round(cx - CWD * s / 2)), int(round(cy - cr * s / 2))))
        lay.putalpha(ImageChops.multiply(lay.getchannel('A'), ImageChops.invert(hole))); main.alpha_composite(lay)
    pointer(main, a * eo(prog(t, 4.2, 4.7)), bp(cx, cy, s, (176, 98), cr), 205, 480, 'FEMORAL HEAD', ICE, 30)
    pointer(main, a * eo(prog(t, 4.6, 5.1)), bp(cx, cy, s, (331, 150), cr), 805, 480, 'NAIL', WHITE, 32)
    pointer(main, a * eo(prog(t, 5.0, 5.5)), bp(cx, cy, s, (350, 329), cr), 820, 800, 'LAG SCREW', WHITE, 32)
    pointer(main, a * eo(prog(t, 5.4, 5.9)), bp(cx, cy, s, (248, 285), cr), 200, 975, 'FRACTURE', WARN, 32)
    label(main, 'left hip AP', 800, 1010, a * eo(prog(t, 4.2, 4.7)), SUB, 28, 'MontXB', 0)
    q = eo(prog(t, 6.2, 6.7))
    if q > 0:
        y = 1385 + 20 * (1 - q)
        put(main, card(880, 400, outline=SKY + (150,)), XC, y, a * q)
        put(main, tl('Hb 9.0 g/dL', 'MontBlack', 92, WHITE), XC, y - 115, a * q)
        for i, txt in enumerate(['no chest pain', 'no heart failure', 'pulse and BP normal']):
            qq = eo(prog(t, 6.8 + 0.35 * i, 7.2 + 0.35 * i)); yy = y - 10 + i * 66
            check(ImageDraw.Draw(main), 255, yy, 34, GOOD, a * qq)
            im = tl(txt, 'MontXB', 36, ICE); put(main, im, 300 + im.width / 2, yy, a * qq)

def s3(t, main, glow, fx):                                     # centrepiece: the Hb tube, two triggers, units used
    a = win(t, 10.4, 22.8, 0.35, 0.4)
    if a <= 0: return
    p = R.eback(prog(t, 10.5, 11.0))
    put(main, tl('TWO TRIGGERS', 'MontBlack', 74, WHITE, track=2), XC, 255, a * clamp(p), clamp(p, 0, 1.2))
    label(main, 'FOCUS RCT  ·  age 50+, CVD or risk factors', XC, 335, a * eo(prog(t, 10.7, 11.2)), SKY, 32, 'MontXB', 0)
    q = eo(prog(t, 10.8, 11.3))
    v = lerp(11.3, 9.0, eio(prog(t, 12.2, 13.5)))
    tube(main, a * q, v)
    label(main, 'Hb, g/dL', TX, 412, a * q, SUB, 30, 'MontXB', 0)
    x0 = TX + TW / 2
    # falling level tag
    d = ImageDraw.Draw(main); d.line([(x0 + 4, hy(v)), (x0 + 34, hy(v))], fill=WHITE + (int(255 * a * q),), width=5)
    im = tl(f'{v:.1f}', 'MontBlack', 60, WHITE); put(main, im, x0 + 34 + im.width / 2, hy(v), a * q)
    cap = 'mean before surgery' if t < 12.6 else 'mean at enrolment'
    q = q * max(1 - prog(t, 12.0, 12.2), prog(t, 13.4, 13.7))
    im = tl(cap, 'MontXB', 32, ICE); put(main, im, x0 + 175 + im.width / 2, hy(v), a * q)
    # trigger lines + cards
    for v_, t0, col, head, sub, yc in [(10, 13.8, SKY, 'LIBERAL: 10', 'keep Hb at 10 or above', None),
                                       (8, 15.2, GOOD, 'RESTRICTIVE: 8', 'symptoms, or Hb under 8', None)]:
        g = eio(prog(t, t0, t0 + 0.6))
        if g <= 0: continue
        yv = hy(v_); d = ImageDraw.Draw(main)
        xe = lerp(TX - TW / 2, 385, g)
        d.line([(TX - TW / 2, yv), (xe, yv)], fill=col + (int(255 * a),), width=7)
        ImageDraw.Draw(glow).line([(TX - TW / 2, yv), (xe, yv)], fill=col + (int(120 * a),), width=14)
        qq = eo(prog(t, t0 + 0.3, t0 + 0.8))
        put(main, card(560, 150, outline=col + (200,)), 665, yv, a * qq)
        im = fit(head, 'MontBlack', 46, col, 500); put(main, im, 410 + im.width / 2, yv - 30, a * qq)
        im = fit(sub, 'MontXB', 32, ICE, 510); put(main, im, 410 + im.width / 2, yv + 32, a * qq)
    # units used
    q = eo(prog(t, 17.0, 17.5))
    if q > 0:
        y = 1498 + 20 * (1 - q)
        put(main, card(880, 230, outline=SKY + (130,)), XC, y, a * q)
        label(main, 'MEDIAN UNITS TRANSFUSED', XC, y - 78, a * q, WHITE, 32, 'MontBlack', 1)
        for i in range(2):
            qb = R.eback(prog(t, 17.5 + 0.3 * i, 18.0 + 0.3 * i))
            put(main, bag(150, False), 150 + i * 92, y + 28, a * clamp(qb), clamp(qb, 0, 1.1))
        qn = eo(prog(t, 18.1, 18.5))
        put(main, tl('2', 'MontBlack', 92, SKY), 335, y + 25, a * qn); label(main, 'liberal', 435, y + 30, a * qn, ICE, 32, 'MontXB', 0)
        qn = eo(prog(t, 18.7, 19.2))
        put(main, tl('0', 'MontBlack', 92, GOOD), 620, y + 25, a * qn); label(main, 'restrictive', 770, y + 30, a * qn, ICE, 32, 'MontXB', 0)
    label(main, 'Carson et al.  ·  N Engl J Med 2011', XC, 1660, a * eo(prog(t, 11.4, 11.9)), SUB, 28, 'MontXB', 0)

def s4(t, main, glow, fx):                                     # result
    a = win(t, 22.6, 31.0, 0.35, 0.4)
    if a <= 0: return
    p = R.eback(prog(t, 22.7, 23.2))
    put(main, tl('SIMILAR OUTCOMES', 'MontBlack', 76, WHITE, track=2), XC, 255, a * clamp(p), clamp(p, 0, 1.2))
    label(main, 'more blood, no significant benefit', XC, 335, a * eo(prog(t, 22.9, 23.4)), SKY, 32, 'MontXB', 0)
    rows = [(23.3, 'DEAD OR UNABLE TO WALK', 'across a room unaided, day 60', 35.2, 34.7, 'OR 1.01  (95% CI 0.84–1.22)', 40),
            (25.5, 'DEATH AT 60 DAYS', 'difference not significant', 7.6, 6.6, None, 40)]
    for i, (t0, head, sub, v1, v2, foot, mx) in enumerate(rows):
        q = eo(prog(t, t0, t0 + 0.45))
        if q <= 0: continue
        h = 460 if foot else 390; yc = (660 if i == 0 else 1120) + 20 * (1 - q); top = yc - h / 2
        put(main, card(880, h, outline=SKY + (140,)), XC, yc, a * q)
        label(main, head, XC, top + 62, a * q, WHITE, 42, 'MontBlack', 1)
        label(main, sub, XC, top + 118, a * q, SUB, 30, 'MontXB', 0)
        for j, (nm, v, col) in enumerate([('LIBERAL', v1, SKY), ('RESTRICTIVE', v2, GOOD)]):
            g = eio(prog(t, t0 + 0.3 + 0.35 * j, t0 + 1.0 + 0.35 * j)); yy = top + 205 + j * 100
            im = fit(nm, 'MontBlack', 30, ICE, 270); put(main, im, 105 + im.width / 2, yy, a * q)
            bar(main, glow, 375, yy - 28, 375 + 370 * v / mx * g, yy + 28, col, a * q)
            if g > 0.05: label(main, f'{v * g:.1f}%', 845, yy, a * q, col, 44, 'MontBlack', 0)
        if foot: label(main, foot, XC, top + 400, a * eo(prog(t, t0 + 1.4, t0 + 1.8)), ICE, 34, 'MontXB', 0)
    q = eo(prog(t, 27.4, 27.9))
    if q > 0:
        y = 1460 + 20 * (1 - q)
        put(main, card(880, 190, outline=SKY + (140,)), XC, y, a * q)
        label(main, 'LONG TERM (MEDIAN 3.1 YEARS)', XC, y - 45, a * q, WHITE, 40, 'MontBlack', 1)
        label(main, 'mortality HR 1.09  (95% CI 0.95–1.25), p = 0.21', XC, y + 30, a * q, ICE, 32, 'MontXB', 0)
    label(main, 'Carson et al.  ·  NEJM 2011, Lancet 2015', XC, 1620, a * eo(prog(t, 23.4, 23.8)), SUB, 28, 'MontXB', 0)

SYM = [('CHEST PAIN', 'deemed cardiac in origin'), ('HEART FAILURE', 'signs of congestion'),
       ('FAST PULSE OR LOW BP', 'despite fluids, unexplained'), ('Hb UNDER 8 g/dL', "physician's discretion")]
def s5(t, main, glow, fx):                                     # when to give blood
    a = win(t, 30.8, 37.0, 0.35, 0.4)
    if a <= 0: return
    p = R.eback(prog(t, 30.9, 31.4))
    put(main, tl('WHEN TO TRANSFUSE', 'MontBlack', 70, WHITE, track=1), XC, 255, a * clamp(p), clamp(p, 0, 1.2))
    label(main, 'triggers of the restrictive arm', XC, 335, a * eo(prog(t, 31.1, 31.6)), SKY, 32, 'MontXB', 0)
    qb = eo(prog(t, 31.0, 31.5)); put(main, bag(760), 250, 850 + 20 * (1 - qb), a * qb)
    for i, (h_, sub) in enumerate(SYM):
        t0 = 31.6 + 0.6 * i; q = eo(prog(t, t0, t0 + 0.45))
        if q <= 0: continue
        y = 530 + i * 205
        put(main, card(500, 175, outline=(WARN if i < 3 else SKY) + (190,)), 710 + 30 * (1 - q), y, a * q)
        im = fit(h_, 'MontBlack', 40, WHITE, 440); put(main, im, 490 + im.width / 2 + 30 * (1 - q), y - 30, a * q)
        im = tl(sub, 'MontXB', 28 if len(sub) > 24 else 30, ICE); put(main, im, 490 + im.width / 2 + 30 * (1 - q), y + 34, a * q)
    q = eo(prog(t, 34.4, 34.9))
    if q > 0:
        y = 1425 + 20 * (1 - q)
        put(main, card(880, 200, outline=WARN + (170,)), XC, y, a * q)
        label(main, 'EXCLUDED FROM FOCUS', XC, y - 45, a * q, WARN, 40, 'MontBlack', 1)
        label(main, 'acute MI in last 30 days  ·  active bleeding', XC, y + 30, a * q, ICE, 34, 'MontXB', 0)
    label(main, 'Carson et al.  ·  N Engl J Med 2011', XC, 1620, a * eo(prog(t, 31.6, 32.0)), SUB, 28, 'MontXB', 0)

TIPS = [('One unit, then reassess', 'REASSESS SYMPTOMS BEFORE THE NEXT', 'Carson et al. NEJM 2011  ·  FOCUS protocol'),
        ('Dementia: treat the number', 'MAY NOT REPORT SYMPTOMS: Hb UNDER 8', 'Carson et al. NEJM 2011  ·  FOCUS protocol'),
        ('Coronary disease: caution', 'HOSPITAL MI: RESTRICTIVE 6.2%, LIBERAL 3.2%', 'Zhang et al. 2024  ·  post hoc, n = 805, not proof')]
def s6(t, main, glow, fx):
    a = win(t, 36.8, 43.6, 0.4, 0.4)
    if a <= 0: return
    label(main, 'TIPS  &  TRICKS', XC, 300, a * eo(prog(t, 36.9, 37.4)), SKY, 56, 'MontBlack', 6)
    for i, (h_, sub, ref) in enumerate(TIPS):
        t0 = 37.3 + 1.6 * i; q = eo(prog(t, t0, t0 + 0.5))
        if q <= 0: continue
        y = 580 + i * 340 + 30 * (1 - q)
        put(main, card(880, 290), XC, y, a * q)
        nm = tl(f'0{i + 1}', 'MontBlack', 60, SKY); put(main, nm, 915 - nm.width / 2 + 10, y - 60, a * q)
        lab = fit(h_, 'MontBlack', 42, WHITE, 680); put(main, lab, 110 + lab.width / 2, y - 60, a * q)
        lab = fit(sub, 'MontXB', 32, ICE, 800, track=0); put(main, lab, 110 + lab.width / 2, y + 18, a * q)
        lab = fit(ref, 'MontXB', 30, SKY, 800, track=0); put(main, lab, 110 + lab.width / 2, y + 82, a * q)

def s7(t, main, glow, fx):                                     # takeaway + references
    a = win(t, 43.4, 50.0, 0.4, 0.45)
    if a <= 0: return
    label(main, 'REMEMBER', XC, 330, a * eo(prog(t, 43.5, 44.0)), SKY, 48, 'MontBlack', 14)
    p = R.eback(prog(t, 43.7, 44.3))
    big = fit('8 g/dL', 'MontBlack', 160, WHITE, 880)
    put(glow, big, XC, 470, a * 0.35 * clamp(p), clamp(p, 0, 1.2)); put(main, big, XC, 470, a * clamp(p), clamp(p, 0, 1.2))
    label(main, 'Hb 9, stable, no symptoms: wait', XC, 600, a * eo(prog(t, 44.1, 44.6)), GOOD, 42, 'MontBlack', 0)
    label(main, 'AABB 2023: may use 8 in orthopaedic surgery', XC, 670, a * eo(prog(t, 44.4, 44.9)), ICE, 34, 'MontXB', 0)
    q = eo(prog(t, 44.8, 45.4))
    refs = ['Carson JL, et al. N Engl J Med 2011;365:2453–62', 'Carson JL, et al. Lancet 2015;385:1183–9',
            'Carson JL, et al. (AABB) JAMA 2023;330:1892–902', 'Zhang J, et al. BMC Cardiovasc Disord 2024']
    put(main, card(880, 340, fill=(24, 44, 70, 160), outline=SKY + (80,)), XC, 926, a * q)
    for i, r_ in enumerate(refs):
        put(main, fit(r_, 'MontXB', 30, ICE, 820), XC, 820 + i * 72, a * q)
    label(main, 'Save it  ·  Share it with a colleague', XC, 1260, a * eo(prog(t, 45.4, 46.0)), WHITE, 38, 'MontXB', 1)

SCENES = [s1, s2, s3, s4, s5, s6, s7]
if __name__ == '__main__':
    main_cli(TL, SCENES, hook_end=2.8, resume=3.4)
