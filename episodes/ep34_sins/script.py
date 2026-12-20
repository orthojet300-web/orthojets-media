"""Orthojets EP34 - CLINICAL RULES #11 - SINS (Spinal Instability Neoplastic Score): call the spine surgeon at 7+.
Sources (verified on PubMed abstracts / PMC full text, 2026-12-20; PubMed is the only verification source):
  Fisher CG et al. A novel classification system for spinal instability in neoplastic disease: an evidence-based
    approach and expert consensus from the Spine Oncology Study Group. Spine 2010;35(22):E1221-9. PMID 20562730,
    doi 10.1097/BRS.0b013e3181e16ae2. Systematic review + modified Delphi. Components: global spinal location, type and
    presence of pain, bone lesion quality, spinal alignment, extent of vertebral body collapse, posterolateral
    spinal element involvement. Guides when patients "may benefit from surgical consultation".
  Fourney DR et al. SINS: an analysis of reliability and validity from the Spine Oncology Study Group.
    J Clin Oncol 2011;29(22):3072-7. PMID 21709187, doi 10.1200/JCO.2010.34.3897. 30 patients with spinal tumours.
    Total 0-6 stable, 7-12 potentially unstable, 13-18 unstable. ICC inter-observer 0.846 (95% CI 0.773-0.911),
    intra-observer 0.886. Interobserver kappa by field: location 0.790, pain 0.841, bone quality 0.244, alignment 0.456,
    collapse 0.462, posterolateral 0.492. Predictive validity kappa 0.712. Sensitivity 95.7% and specificity 79.5%
    for potentially unstable or unstable lesions.
  Fisher CG et al. Reliability of SINS among radiologists. AJR 2014;203(4):869-74. PMID 25247954,
    doi 10.2214/AJR.13.12269. 37 radiologists, 10 sites, 30 patients. Binary scale: 0-6 stable, 7-18 current or
    possible instability, surgical consultation recommended. Radiologists rated all unstable cases and 621 of 629
    (98.7%) potentially unstable cases at 7 or more points.
  Fisher CG et al. Reliability of SINS among radiation oncologists. Radiat Oncol 2014;9:69. PMID 24594004,
    doi 10.1186/1748-717X-9-69 (total 0-18; 7-18 = surgical consultation recommended; none of the unstable cases
    rated stable).
  Ivanishvili Z, Fourney DR. Incorporating SINS into a treatment strategy for spinal metastasis: LMNOP. Global Spine J
    2014;4(2):129-36. PMID 25054100, PMC4078113, doi 10.1055/s-0034-1375560. Full text gives the points:
    location junctional (C0-C2, C7-T2, T11-L1, L5-S1) 3, mobile (C3-C6, L2-L4) 2, semirigid (T3-T10) 1, rigid
    (S2-S5) 0; pain mechanical (worse with movement/upright/loading, relieved lying down) 3, local biologic non-mechanical
    1, pain-free 0; bone lytic 2, mixed 1, blastic 0; alignment subluxation/translation 4, de novo deformity (kyphosis or
    scoliosis) 2, normal 0; collapse over 50% 3, under 50% 2, no collapse with over 50% body involved 1, none 0;
    posterolateral (pedicles, facets, costovertebral joints) bilateral 3, unilateral 1, none 0. Total 0-18; surgical
    consultation recommended for 7-18. 7-12 without cord compression may be treated with kyphoplasty/vertebroplasty;
    pedicle screw fixation / multilevel constructs more often for 13-18. Fig. 2 example: 63-year-old woman, multiple
    myeloma, T12 pathologic fracture, persistent mechanical back pain: location 3, pain 3, lytic 2, kyphosis 2, collapse
    under 50% 2, no posterolateral involvement 0 = SINS 12 (potentially unstable); treated with kyphoplasty.
    SINS grades mechanical instability only; neurology, oncology and patient factors are separate letters of LMNOP.
  Diagram: schematic lateral (sagittal) spine, anterior to the left, C1 to sacrum with cervical lordosis, thoracic
  kyphosis, lumbar lordosis and sacral kyphosis; bodies enlarge caudally; zones coloured by SINS location points.
  Close-up T11-L1 with a lytic T12 anterior wedge (collapse under 50%, local kyphosis). Axial schematic vertebra (anterior up):
  body, pedicles, facets (articular processes), transverse processes, laminae, spinous process, canal.
"""
import os, sys, math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'kit'))
from ep_common import *
import femur as FEM

XRAY = (168, 208, 242)
XC = 515
ZCOL = {'J': WARN, 'M': SKY, 'S': (110, 165, 215), 'R': (150, 160, 178)}

# ------------------------------------------------------------------ lateral spine geometry (spine space, unit px)
K = 3                                     # render the spine at 2x and downscale for crisp edges
SPW, SPH = 600, 1260
LEVELS = (['C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7'] + [f'T{i}' for i in range(1, 13)] + [f'L{i}' for i in range(1, 6)])
def zone(lv):
    if lv in ('C1', 'C2', 'C7', 'T1', 'T2', 'T11', 'T12', 'L1', 'L5'): return 'J'
    if lv[0] == 'C' or lv in ('L2', 'L3', 'L4'): return 'M'
    return 'S'
def dims(lv):
    r, n = lv[0], int(lv[1:])
    if r == 'C': return ({1: 16, 2: 30}.get(n, 22), 40 + 1.4 * n, 7)      # height along column, AP depth, disc below
    if r == 'T': return (26 + 0.85 * n, 50 + 1.4 * n, 7)
    return (40 + 1.4 * n, 72 + 1.6 * n, 11)
CTRL = [(0, 0), (80, -15), (160, 0), (345, 28), (530, 6), (650, -30), (770, -8), (925, -4), (1010, 26), (1120, 22)]
_cc = np.array(FEM.catmull(CTRL, 30, False))
def fx_(L): return float(np.interp(L, _cc[:, 0], _cc[:, 1]))
def ang(L): return math.atan2(fx_(L + 4) - fx_(L - 4), 8)
def P(L, u=0.0, v=0.0):
    """point at column length L, offset u along the AP axis (+ = posterior/right), v along the column"""
    a = ang(L); cx, cy = 300 + fx_(L), 60 + L
    return (cx + u * math.cos(a) + v * math.sin(a), cy - u * math.sin(a) + v * math.cos(a))

VERTS = []
_L = 0.0
for lv in LEVELS:
    h, w, disc = dims(lv); VERTS.append((lv, _L + h / 2, h, w)); _L += h + disc
SAC0 = _L
LESION = 'T12'

def body_poly(Lc, h, w, wedge=1.0):
    """rounded body rectangle; wedge less than 1 shortens the ANTERIOR height (u negative = anterior)"""
    ha, hp = h / 2 * wedge, h / 2
    r = min(h, w) * 0.16
    raw = [(-w / 2 + r, -ha), (w / 2 - r, -hp), (w / 2, -hp + r), (w / 2, hp - r), (w / 2 - r, hp), (-w / 2 + r, ha),
           (-w / 2, ha - r * 0.8), (-w / 2, -ha + r * 0.8)]
    return [P(Lc, u, v) for u, v in raw]

def post_poly(lv, Lc, h, w):
    r = lv[0]
    if r == 'C': sp, dn = 0.75 * w, 0.25 * h
    elif r == 'T': sp, dn = 1.0 * w, 1.0 * h
    else: sp, dn = 0.70 * w, 0.20 * h
    u0 = w / 2
    pts = [(u0 - 2, -0.42 * h), (u0 + 0.30 * w, -0.46 * h), (u0 + 0.42 * w, -0.30 * h), (u0 + sp, -0.10 * h + dn),
           (u0 + sp - 0.12 * w, 0.20 * h + dn), (u0 + 0.36 * w, 0.26 * h), (u0 + 0.30 * w, 0.0), (u0 - 2, -0.12 * h)]
    return [P(Lc, u, v) for u, v in pts]

def _mask(polys):
    im = Image.new('L', (SPW * K, SPH * K)); d = ImageDraw.Draw(im)
    for pp in polys: d.polygon([(x * K, y * K) for x, y in pp], fill=255)
    return np.asarray(im, np.float32) / 255

def build_spine():
    zp = {z: [] for z in 'JMSR'}; post = []; les = []
    for lv, Lc, h, w in VERTS:
        if lv == 'C1':
            poly = body_poly(Lc, h, w * 0.55)
        else:
            poly = body_poly(Lc, h, w, 0.62 if lv == LESION else 1.0)
        zp[zone(lv)].append(FEM.catmull(poly, 3))
        post.append((zone(lv), post_poly(lv, Lc, h, w)))
        if lv == LESION: les.append(FEM.catmull(poly, 3))
    # sacrum S1-S5: quads between cross-sections, half-depth tapering
    secs = [(SAC0 + 2 + 40 * i, 46 - 7.5 * i) for i in range(6)]
    for i in range(5):
        (L0, a0), (L1, a1) = secs[i], secs[i + 1]
        q = [P(L0, -a0 - 4, -2), P(L0, a0 * 0.8, -2), P(L1, a1 * 0.8, 3), P(L1, -a1 - 4, 3)]
        zp['J' if i == 0 else 'R'].append(q)
    Z = {z: _mask(v) for z, v in zp.items()}
    PM = {z: _mask([p for zz, p in post if zz == z]) for z in 'JMS'}
    allb = np.maximum(np.clip(sum(Z.values()), 0, 1), 0.62 * np.clip(sum(PM.values()), 0, 1))
    plain = bone_xray(Image.fromarray((allb * 255).astype(np.uint8)), XRAY, alpha=0.97, seed=5, cortex=6 * K)
    # lytic lesion: moth-eaten darker area inside the lesion body
    LM = _mask(les)
    rng = np.random.default_rng(9)
    n = rng.random((SPH * K // 10, SPW * K // 10)).astype(np.float32)
    n = np.asarray(Image.fromarray((n * 255).astype(np.uint8)).resize((SPW * K, SPH * K), Image.BICUBIC)
                   .filter(ImageFilter.GaussianBlur(3 * K)), np.float32) / 255
    lyt = LM * np.clip((n - 0.30) * 2.6, 0, 1) * 0.85
    pa = np.asarray(plain, np.float32).copy()
    pa[..., :3] = pa[..., :3] * (1 - lyt[..., None] * 0.7) + np.array(NAVY, np.float32) * lyt[..., None] * 0.7
    plain = Image.fromarray(np.clip(pa, 0, 255).astype(np.uint8))
    zoned = pa.copy()
    for z in 'JMSR':
        m = np.maximum(Z[z], 0.62 * PM[z] if z in PM else 0) * (1 - (0 if z == 'J' else 0))
        c = np.array(ZCOL[z], np.float32)
        zoned[..., :3] = zoned[..., :3] * (1 - 0.62 * m[..., None]) + c * 0.62 * m[..., None] * (zoned[..., :3] / 255 * 0.5 + 0.6)
    zoned = Image.fromarray(np.clip(zoned, 0, 255).astype(np.uint8))
    return drop_shadow(plain, 8 * K, 14 * K, 12 * K, 0.5), drop_shadow(zoned, 8 * K, 14 * K, 12 * K, 0.5), LM

_SP = {}
def spine(kind):
    if not _SP:
        a, b, lm = build_spine(); _SP['plain'], _SP['zoned'], _SP['lm'] = a, b, lm
    return _SP[kind]

_sc = {}
def spine_img(kind, s, box=None):
    """box = (x0, y0, x1, y1) in spine units; s = canvas px per spine unit"""
    k = (kind, round(s, 3), box)
    if k not in _sc:
        im = spine(kind)
        if box: im = im.crop(tuple(int(v * K) for v in box))
        im = im.resize((max(1, int(im.width * s / K)), max(1, int(im.height * s / K))), Image.LANCZOS)
        if box:
            fa = np.asarray(im).copy(); yy = np.arange(im.height)[:, None].astype(np.float32)
            fa[..., 3] = (fa[..., 3] * np.clip(yy / 70, 0, 1) * np.clip((im.height - 1 - yy) / 70, 0, 1)).astype(np.uint8)
            im = Image.fromarray(fa)
        _sc[k] = im
        if len(_sc) > 40: _sc.clear()
    return _sc[k]

def sp_put(main, kind, cx, cy, s, a, box=None):
    im = spine_img(kind, s, box); put(main, im, cx, cy, a)
    bx = box or (0, 0, SPW, SPH)
    return lambda q: (cx + (q[0] - (bx[0] + bx[2]) / 2) * s, cy + (q[1] - (bx[1] + bx[3]) / 2) * s)

def vert(lv):
    for v in VERTS:
        if v[0] == lv: return v

# ------------------------------------------------------------------ axial vertebra (anterior up)
AW, AH = 620, 560
def build_axial():
    S2 = 3; im = Image.new('L', (AW * S2, AH * S2)); d = ImageDraw.Draw(im)
    def E(cx, cy, rx, ry, f=255): d.ellipse(((cx - rx) * S2, (cy - ry) * S2, (cx + rx) * S2, (cy + ry) * S2), fill=f)
    def Pg(pts, f=255): d.polygon([(x * S2, y * S2) for x, y in pts], fill=f)
    cx = AW / 2
    E(cx, 150, 146, 102)                                                   # vertebral body
    E(cx, 330, 132, 118)                                                   # neural arch (pedicles + laminae ring)
    for sg in (-1, 1):
        Pg([(cx + sg * 104, 290), (cx + sg * 252, 300), (cx + sg * 258, 334), (cx + sg * 112, 340)])     # transverse process
        E(cx + sg * 122, 368, 38, 32)                                                                     # facet / articular process
    Pg([(cx - 24, 430), (cx + 24, 430), (cx + 13, 540), (cx - 13, 540)])                                  # spinous process
    E(cx, 322, 70, 62, 0)                                                   # spinal canal
    m = im.resize((AW, AH), Image.LANCZOS)
    # posterolateral elements region (pedicles + facets), per side
    pl = []
    for sg in (-1, 1):
        r = Image.new('L', (AW * S2, AH * S2)); dr = ImageDraw.Draw(r)
        dr.polygon([((cx + sg * 60) * S2, 238 * S2), ((cx + sg * 136) * S2, 250 * S2), ((cx + sg * 168) * S2, 380 * S2),
                    ((cx + sg * 140) * S2, 406 * S2), ((cx + sg * 96) * S2, 400 * S2), ((cx + sg * 64) * S2, 300 * S2)], fill=255)
        pl.append(np.asarray(r.resize((AW, AH), Image.LANCZOS), np.float32) / 255 * (np.asarray(m, np.float32) / 255))
    lay = bone_xray(m, XRAY, alpha=0.97, seed=7, cortex=7)
    return drop_shadow(lay, 8, 14, 12, 0.5), pl
_AX = {}
def axial():
    if not _AX: _AX['lay'], _AX['pl'] = build_axial()
    return _AX['lay'], _AX['pl']

def tint_layer(m, col, a):
    out = np.zeros(m.shape + (4,), np.uint8); out[..., :3] = col; out[..., 3] = np.clip(m * 255 * a, 0, 255)
    return Image.fromarray(out, 'RGBA')

# ------------------------------------------------------------------ ui helpers
def fit(txt, font, size, col, maxw, track=0):
    im = tl(txt, font, size, col, track=track)
    while im.width > maxw and size > 28:
        size -= 2; im = tl(txt, font, size, col, track=track)
    return im

def pointer(main, a, tip, lx, ly, txt, col=ICE, size=30):
    if a <= 0: return
    lay = aa_image(W, H); d = ImageDraw.Draw(lay)
    lab = tl(txt, 'MontXB', size, col, track=2)
    ex = lx - lab.width / 2 - 8 if lx > tip[0] else lx + lab.width / 2 + 8
    d.line([tip, (ex, ly)], fill=ICE + (int(200 * a),), width=3)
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

def chip(main, glow, txt, x, y, col, a, w=110, h=64, size=38):
    if a <= 0: return
    bar(main, glow, x - w / 2, y - h / 2, x + w / 2, y + h / 2, col, a, 22)
    put(main, tl(txt, 'MontBlack', size, NAVY), x, y, a)

def chip_lines(opts, x0=100, maxx=930, size=28):
    x, n = x0, 1
    for o in opts:
        w = tl(o, 'MontBlack', size, WHITE).width + 30
        if x + w > maxx: x, n = x0, n + 1
        x += w + 12
    return n

def item_h(opts, sub):
    n = chip_lines(opts); return (112 if sub else 70) + n * 56 + (n - 1) * 12 + 24

def opt_chips(main, glow, opts, x0, y0, a, sel=None, selq=0.0, maxx=930, size=28):
    """row(s) of option pills; the selected one fills with the accent. returns the bottom y"""
    x, y = x0, y0
    for i, o in enumerate(opts):
        t_ = tl(o, 'MontBlack', size, WHITE); w = t_.width + 30; h = 56
        if x + w > maxx + 30 * 0 and x > x0 and x + w > maxx: x, y = x0, y + h + 12
        on = (i == sel) and selq > 0
        lay = aa_image(W, H); d = ImageDraw.Draw(lay)
        if on:
            d.rounded_rectangle((x, y, x + w, y + h), h / 2, fill=SKY + (int(255 * a * selq),))
            ImageDraw.Draw(glow).rounded_rectangle((x, y, x + w, y + h), h / 2, fill=SKY + (int(70 * a * selq),))
        d.rounded_rectangle((x, y, x + w, y + h), h / 2, outline=SKY + (int(190 * a),), width=3)
        main.alpha_composite(lay)
        put(main, tl(o, 'MontBlack', size, NAVY if on and selq > 0.5 else WHITE), x + w / 2, y + h / 2, a)
        x += w + 12
    return y + 56

def item_card(main, glow, title, opts, y, a, q, sel=None, selq=0.0, pts=None, sub=None):
    """card with an item title, optional sub-line and option pills; height adapts"""
    hgt = item_h(opts, sub)
    if q <= 0: return hgt
    yc = y + hgt / 2
    put(main, card(880, hgt, fill=(30, 54, 84, 190), outline=SKY + (110,), r=28), XC + 30 * (1 - q), yc, a * q)
    lab = fit(title, 'MontBlack', 36, WHITE, 640, track=1); put(main, lab, 105 + lab.width / 2 + 30 * (1 - q), y + 38, a * q)
    yy = y + 70
    if sub:
        s_ = fit(sub, 'MontXB', 28, ICE, 820); put(main, s_, 105 + s_.width / 2 + 30 * (1 - q), y + 82, a * q); yy = y + 112
    opt_chips(main, glow, opts, 100 + 30 * (1 - q), yy, a * q, sel, selq)
    if pts is not None and selq > 0:
        chip(main, glow, pts, 880, y + 38, SKY, a * q * selq, w=100, h=56, size=34)
    return hgt


TL = Timeline(50.0, [(9.0, 1.4), (17.0, 1.6), (24.0, 1.4), (30.2, 1.6), (36.0, 1.4), (43.0, 1.6), (49.0, 0.8)])

# ------------------------------------------------------------------ scenes
def s1(t, main, glow, fx):                                     # HOOK / cover
    a = win(t, 0, 3.4, 0.0, 0.4)
    if a <= 0: return
    # the lytic T12 close-up rises behind the text block from frame 1 (movement + key image)
    hq = eo(prog(t, 0.0, 0.35))
    lv, Lc, h, w = vert('T12')
    box = (200, 60 + Lc - 120, 440, 60 + Lc + 120)
    to = sp_put(main, 'plain', 560, 1400 - 30 * hq, 1.9, a * hq * 0.95, box)
    les = spine('lm')
    put(main, pill('CLINICAL RULES  #11', 'MontXB', 34, NAVY, SKY + (255,), h=70), W / 2, 410, a * eo(prog(t, 0.0, 0.3)))
    q = eo(prog(t, 0.0, 0.25))
    put(main, fit('Spine metastasis + back pain:', 'MontXB', 46, ICE, 900), W / 2, 500, a * q)
    put(main, fit('call the spine surgeon?', 'MontXB', 46, ICE, 900), W / 2, 560, a * q)
    p = R.eback(prog(t, 0.05, 0.5))
    k1 = fit('SINS 7+', 'MontBlack', 200, WHITE, 860)
    put(glow, k1, W / 2, 715, a * 0.3 * clamp(p), clamp(p, 0, 1.2)); put(main, k1, W / 2, 715, a * clamp(p), clamp(p, 0, 1.2))
    fx['flash'] += 0.2 * math.exp(-((t - 0.45) / 0.08) ** 2)
    p2 = R.eback(prog(t, 0.2, 0.65))
    put(main, fit('SPINAL INSTABILITY NEOPLASTIC SCORE', 'MontBlack', 44, SKY, 880, track=1), W / 2, 865, a * clamp(p2), clamp(p2, 0, 1.2))
    q = eo(prog(t, 0.6, 1.1))
    put(main, pill('6 ITEMS  ·  0 TO 18 POINTS', 'MontBlack', 32, SKY, (40, 68, 104, 255), h=72), W / 2, 965 + 20 * (1 - q), a * q)
    qq = eo(prog(t, 0.7, 1.2))
    pointer(main, a * qq, to(P(Lc, -10, 0)), 220, 1400 - 30 * hq, 'T12 LYTIC', WARN, 32)

def s2(t, main, glow, fx):                                     # item 1: location, on the whole spine
    a = win(t, 3.3, 10.8, 0.35, 0.4)
    if a <= 0: return
    p = eo(prog(t, 3.4, 3.9))
    put(main, fit('1 · LOCATION', 'MontBlack', 66, WHITE, 900, track=3), W / 2, 250, a * p, 1, 10 * (1 - p))
    label(main, 'lateral spine  ·  anterior on the left', W / 2, 325, a * eo(prog(t, 3.6, 4.1)), SKY, 32, 'MontXB', 0)
    q = eo(prog(t, 3.6, 4.4)); s = 1.0
    cx, cy = 300, 990
    zq = eo(prog(t, 5.0, 5.8))
    to = sp_put(main, 'plain', cx, cy + 20 * (1 - q), s, a * q * (1 - zq))
    sp_put(main, 'zoned', cx, cy + 20 * (1 - q), s, a * q * zq)
    tags = [('C1', vert('C1')[1]), ('C7', vert('C7')[1]), ('T12', vert('T12')[1]), ('L5', vert('L5')[1]), ('S1', SAC0 + 8)]
    for i, (nm, Lc) in enumerate(tags):
        tq = eo(prog(t, 4.4 + 0.12 * i, 4.8 + 0.12 * i))
        px, py = to(P(Lc, -dims('L5')[1] / 2 - 30 if nm != 'S1' else -70, 0))
        label(main, nm, px - 32, py, a * tq, ICE, 28, 'MontBlack', 0)
    LEG = [('J', '3', 'JUNCTIONAL', 'C0–C2 · C7–T2', 'T11–L1 · L5–S1'), ('M', '2', 'MOBILE', 'C3–C6 · L2–L4', None),
           ('S', '1', 'SEMIRIGID', 'T3–T10', None), ('R', '0', 'RIGID', 'S2–S5', None)]
    y = 440
    for i, (z, pt, nm, r1, r2) in enumerate(LEG):
        lq = eo(prog(t, 5.8 + 0.7 * i, 6.3 + 0.7 * i))
        hh = 250 if r2 else 190
        if lq > 0:
            yc = y + hh / 2
            put(main, card(470, hh, fill=(30, 54, 84, 190), outline=ZCOL[z] + (210,), r=28), 715 + 30 * (1 - lq), yc, a * lq)
            chip(main, glow, pt, 885 + 30 * (1 - lq), y + 48, ZCOL[z], a * lq, w=84, h=60, size=38)
            l_ = tl(nm, 'MontBlack', 36, WHITE, track=1); put(main, l_, 505 + l_.width / 2 + 30 * (1 - lq), y + 48, a * lq)
            for j, rr in enumerate([r1] + ([r2] if r2 else [])):
                l_ = tl(rr, 'MontXB', 30, ICE); put(main, l_, 505 + l_.width / 2 + 30 * (1 - lq), y + 112 + 54 * j, a * lq)
        y += hh + 24
    label(main, 'Ivanishvili & Fourney  ·  Global Spine J 2014', XC, 1665, a * eo(prog(t, 6.0, 6.4)), SUB, 28, 'MontXB', 0)

def s3(t, main, glow, fx):                                     # pain, bone, collapse on the T12 close-up
    a = win(t, 10.6, 18.6, 0.35, 0.4)
    if a <= 0: return
    p = eo(prog(t, 10.7, 11.2))
    put(main, fit('PAIN · BONE · COLLAPSE', 'MontBlack', 60, WHITE, 820, track=2), W / 2, 250, a * p, 1, 10 * (1 - p))
    label(main, 'example: woman, 63  ·  myeloma  ·  T12', W / 2, 325, a * eo(prog(t, 10.9, 11.4)), SKY, 32, 'MontXB', 0)
    lv, Lc, h, w = vert('T12')
    L0 = vert('T11')[1] - 30; L1 = vert('L1')[1] + 30
    box = (190, 60 + L0, 400, 60 + L1)
    s = 2.7
    q = eo(prog(t, 10.9, 11.6))
    to = sp_put(main, 'plain', 350, 650 + 20 * (1 - q), s, a * q, box)
    lq = eo(prog(t, 11.8, 12.3))
    label(main, 'LYTIC T12', 805, 560, a * lq, WARN, 36, 'MontBlack', 1)
    cq = eo(prog(t, 14.2, 14.7))
    # anterior height vs posterior height: collapse under 50%
    if cq > 0:
        d = ImageDraw.Draw(main)
        for u, col in ((-w / 2, WARN), (w / 2, GOOD)):
            p0, p1 = to(P(Lc, u, -h / 2 * (0.62 if u < 0 else 1))), to(P(Lc, u, h / 2 * (0.62 if u < 0 else 1)))
            d.line([p0, p1], fill=col + (int(255 * a * cq),), width=6)
        for j, ln in enumerate(['ANTERIOR', 'COLLAPSE', 'UNDER 50%']):
            label(main, ln, 805, 630 + 44 * j, a * cq, WARN, 30, 'MontXB', 2)
    rows = [(11.6, 'PAIN', ['MECHANICAL 3', 'LOCAL 1', 'NONE 0'], 0, '+3', 12.4,
             'worse upright or moving, eased lying down'),
            (13.0, 'BONE LESION', ['LYTIC 2', 'MIXED 1', 'BLASTIC 0'], 0, '+2', 13.8, None),
            (14.4, 'BODY COLLAPSE', ['OVER 50% 3', 'UNDER 50% 2', 'NO COLLAPSE, OVER 50% INVOLVED 1', 'NONE 0'], 1, '+2', 15.2, None)]
    y = 940
    for t0, ttl, opts, sel, pts, ts, sub in rows:
        q = eo(prog(t, t0, t0 + 0.45))
        y += item_card(main, glow, ttl, opts, y, a, q, sel, eo(prog(t, ts, ts + 0.4)), pts, sub) + 22

def s4(t, main, glow, fx):                                     # alignment + posterolateral elements (axial)
    a = win(t, 18.4, 25.4, 0.35, 0.4)
    if a <= 0: return
    p = eo(prog(t, 18.5, 19.0))
    put(main, fit('ALIGNMENT · POSTERIOR', 'MontBlack', 60, WHITE, 820, track=2), W / 2, 250, a * p, 1, 10 * (1 - p))
    label(main, 'axial vertebra  ·  anterior at the top', W / 2, 325, a * eo(prog(t, 18.7, 19.2)), SKY, 32, 'MontXB', 0)
    lay, pl = axial()
    q = eo(prog(t, 18.8, 19.5)); s = 0.92; cx, cy = 515, 650
    put(main, lay.resize((int(AW * s), int(AH * s)), Image.LANCZOS) if s != 1 else lay, cx, cy + 20 * (1 - q), a * q)
    def ax(x, y): return (cx + (x - AW / 2) * s, cy + 20 * (1 - q) + (y - AH / 2) * s)
    hq = eo(prog(t, 21.6, 22.2))
    if hq > 0:
        m = np.maximum(pl[0], pl[1])
        tl_ = tint_layer(m, SKY, 0.62 * (0.8 + 0.2 * math.sin(t * 5))).resize((int(AW * s), int(AH * s)), Image.LANCZOS)
        put(main, tl_, cx, cy + 20 * (1 - q), a * hq)
    pointer(main, a * eo(prog(t, 19.4, 19.8)), ax(310, 120), 180, 410, 'BODY', ICE, 30)
    pointer(main, a * eo(prog(t, 19.6, 20.0)), ax(310, 322), 180, 880, 'CANAL', ICE, 30)
    pointer(main, a * eo(prog(t, 21.6, 22.0)), ax(400, 262), 860, 470, 'PEDICLE', SKY, 30)
    pointer(main, a * eo(prog(t, 21.8, 22.2)), ax(445, 372), 860, 880, 'FACET', SKY, 30)
    rows = [(19.8, 'SPINAL ALIGNMENT', ['SUBLUXATION / TRANSLATION 4', 'DE NOVO DEFORMITY 2', 'NORMAL 0'], 1, '+2', 20.8,
             'de novo kyphosis or scoliosis = 2'),
            (22.0, 'POSTEROLATERAL', ['BILATERAL 3', 'UNILATERAL 1', 'NONE 0'], 2, '+0', 23.0,
             'pedicles, facets, costovertebral joints')]
    y = 990
    for t0, ttl, opts, sel, pts, ts, sub in rows:
        q = eo(prog(t, t0, t0 + 0.45))
        y += item_card(main, glow, ttl, opts, y, a, q, sel, eo(prog(t, ts, ts + 0.4)), pts, sub) + 24
    label(main, 'Fisher et al.  ·  Spine 2010', XC, 1665, a * eo(prog(t, 19.2, 19.6)), SUB, 28, 'MontXB', 0)

BANDS = [(0, 6, GOOD, 'STABLE'), (7, 12, SKY, 'POTENTIALLY UNSTABLE'), (13, 18, WARN, 'UNSTABLE')]
def sx(v): return 110 + 820 * v / 18
def s5(t, main, glow, fx):                                     # add it up + the 3 bands
    a = win(t, 25.2, 31.6, 0.35, 0.4)
    if a <= 0: return
    p = R.eback(prog(t, 25.3, 25.8))
    put(main, tl('ADD IT UP', 'MontBlack', 76, WHITE, track=2), W / 2, 250, a * clamp(p), clamp(p, 0, 1.2))
    label(main, 'T12 myeloma fracture  ·  mechanical pain', W / 2, 330, a * eo(prog(t, 25.5, 26.0)), SKY, 32, 'MontXB', 0)
    parts = [('LOCATION', '3'), ('PAIN', '3'), ('BONE', '2'), ('ALIGNMENT', '2'), ('COLLAPSE', '2'), ('POSTERIOR', '0')]
    for i, (nm, v) in enumerate(parts):
        q = eo(prog(t, 25.7 + 0.22 * i, 26.1 + 0.22 * i))
        col, row = i % 3, i // 3
        x = 220 + col * 295; y = 470 + row * 150
        put(main, card(270, 128, fill=(30, 54, 84, 190), outline=SKY + (110,), r=24), x, y + 10 * (1 - q), a * q)
        label(main, nm, x, y - 26 + 10 * (1 - q), a * q, ICE, 28, 'MontXB', 1)
        label(main, v, x, y + 26 + 10 * (1 - q), a * q, WHITE, 50, 'MontBlack', 0)
    pk = R.eback(prog(t, 27.2, 27.7))
    put(main, pill('SINS 12', 'MontBlack', 58, NAVY, SKY + (255,), h=96), W / 2, 790, a * clamp(pk), clamp(pk, 0, 1.2))
    # the scale
    by = 1010; qq = eio(prog(t, 27.6, 28.4))
    for v0, v1, col, nm in BANDS:
        x0 = sx(v0 - 0.5 if v0 else 0); x1 = sx(v1 + 0.5 if v1 < 18 else 18)
        xe = min(x1, sx(0) + (sx(18) - sx(0)) * qq)
        if xe > x0 + 4: bar(main, glow, x0 + 3, by - 30, xe - 3, by + 30, col, a, 16)
    for v in (0, 6, 7, 12, 13, 18):
        x = sx(v) if v in (0, 18) else sx(v + (-0.25 if v in (6, 12) else 0.25))
        label(main, str(v), x, by + 66, a * eo(prog(t, 28.0, 28.4)), WHITE, 32, 'MontBlack', 0)
    for i, (v0, v1, col, nm) in enumerate(BANDS):
        lq = eo(prog(t, 28.4 + 0.3 * i, 28.8 + 0.3 * i))
        xm = (sx(v0) + sx(v1)) / 2
        label(main, nm.split(' ')[0] if i == 1 else nm, xm, by + 120, a * lq, col, 30, 'MontBlack', 1)
        if i == 1: label(main, 'UNSTABLE', xm, by + 158, a * lq, col, 30, 'MontBlack', 1)
    mq = eo(prog(t, 28.6, 29.0))
    if mq > 0:
        mx = sx(12 - 0.25); d = ImageDraw.Draw(main)
        d.polygon([(mx, by - 40), (mx - 20, by - 74), (mx + 20, by - 74)], fill=WHITE + (int(255 * a * mq),))
        label(main, '12', mx, by - 104, a * mq, WHITE, 36, 'MontBlack', 0)
    q = eo(prog(t, 29.2, 29.7))
    if q > 0:
        y = 1370 + 20 * (1 - q)
        put(main, card(880, 230, outline=SKY + (170,)), XC, y, a * q)
        label(main, '7 OR MORE: SURGICAL CONSULT', XC, y - 56, a * q, WHITE, 40, 'MontBlack', 0)
        label(main, 'she had a kyphoplasty', XC, y + 10, a * q, SKY, 32, 'MontXB', 0)
        label(main, '(SINS 7–12, no cord compression)', XC, y + 60, a * q, ICE, 30, 'MontXB', 0)
    label(main, 'Ivanishvili & Fourney  ·  Global Spine J 2014', XC, 1665, a * eo(prog(t, 25.8, 26.2)), SUB, 28, 'MontXB', 0)

def s6(t, main, glow, fx):                                     # does it work?
    a = win(t, 31.4, 37.2, 0.35, 0.4)
    if a <= 0: return
    p = R.eback(prog(t, 31.5, 32.0))
    put(main, tl('DOES IT WORK?', 'MontBlack', 74, WHITE, track=2), W / 2, 250, a * clamp(p), clamp(p, 0, 1.2))
    label(main, '30 cases  ·  Spine Oncology Study Group', W / 2, 330, a * eo(prog(t, 31.7, 32.2)), SKY, 30, 'MontXB', 0)
    q = eo(prog(t, 32.0, 32.4))
    if q > 0:
        yc = 650 + 20 * (1 - q)
        put(main, card(880, 470, outline=SKY + (140,)), XC, yc, a * q)
        label(main, 'POTENTIALLY UNSTABLE OR UNSTABLE', XC, yc - 180, a * q, WHITE, 36, 'MontBlack', 0)
        for j, (nm, v, col) in enumerate([('SENSITIVITY', 95.7, GOOD), ('SPECIFICITY', 79.5, SKY)]):
            g = eio(prog(t, 32.4 + 0.5 * j, 33.2 + 0.5 * j)); yy = yc - 85 + j * 140
            label(main, nm, XC, yy - 2 - 40, a * q, ICE, 30, 'MontXB', 2)
            bar(main, glow, 120, yy, 120 + 600 * v / 100 * g, yy + 54, col, a * q)
            if g > 0.05: label(main, f'{v * g:.1f}%', 840, yy + 27, a * q, col, 46, 'MontBlack', 0)
        label(main, 'inter-observer ICC 0.846', XC, yc + 180, a * q * eo(prog(t, 33.8, 34.2)), ICE, 32, 'MontXB', 0)
    label(main, 'Fourney et al.  ·  J Clin Oncol 2011', XC, 935, a * eo(prog(t, 32.2, 32.6)), SUB, 28, 'MontXB', 0)
    q = eo(prog(t, 34.2, 34.7))
    if q > 0:
        yc = 1240 + 20 * (1 - q)
        put(main, card(880, 360, outline=GOOD + (150,)), XC, yc, a * q)
        label(main, 'RADIOLOGISTS USING SINS', XC, yc - 120, a * q, WHITE, 38, 'MontBlack', 1)
        g = eio(prog(t, 34.6, 35.4))
        label(main, f'{int(round(621 * g))} of 629', XC, yc - 30, a * q, GOOD, 70, 'MontBlack', 0)
        label(main, 'potentially unstable cases scored 7+', XC, yc + 50, a * q, ICE, 32, 'MontXB', 0)
        label(main, '(98.7%), and every unstable case', XC, yc + 100, a * q, ICE, 32, 'MontXB', 0)
    label(main, 'Fisher et al.  ·  AJR 2014  ·  37 radiologists', XC, 1480, a * eo(prog(t, 34.6, 35.0)), SUB, 28, 'MontXB', 0)

TIPS = [('Mechanical pain = 3', 'WORSE UPRIGHT, EASED LYING DOWN', 'the top-scoring pain type'),
        ('Bone quality: least reliable', 'INTER-OBSERVER KAPPA ONLY 0.244', 'Fourney et al. J Clin Oncol 2011'),
        ('SINS = mechanics only', 'NEUROLOGY, TUMOUR TYPE, FITNESS', 'assess them separately (LMNOP)')]
def s7(t, main, glow, fx):
    a = win(t, 37.0, 44.0, 0.4, 0.4)
    if a <= 0: return
    label(main, 'TIPS  &  TRICKS', W / 2, 300, a * eo(prog(t, 37.1, 37.6)), SKY, 56, 'MontBlack', 6)
    for i, (h_, sub, ref) in enumerate(TIPS):
        t0 = 37.6 + 1.6 * i; q = eo(prog(t, t0, t0 + 0.5))
        if q <= 0: continue
        y = 580 + i * 340 + 30 * (1 - q)
        put(main, card(880, 290), XC, y, a * q)
        nm = tl(f'0{i + 1}', 'MontBlack', 64, SKY); put(main, nm, 905 - nm.width / 2 + 20, y - 76, a * q)
        lab = fit(h_, 'MontBlack', 42, WHITE, 690); put(main, lab, 125 + lab.width / 2, y - 56, a * q)
        lab = fit(sub, 'MontXB', 30, ICE, 790, track=1); put(main, lab, 125 + lab.width / 2, y + 20, a * q)
        lab = fit(ref, 'MontXB', 30, SKY, 790, track=1); put(main, lab, 125 + lab.width / 2, y + 82, a * q)

def s8(t, main, glow, fx):                                     # takeaway + references
    a = win(t, 43.8, 50.0, 0.4, 0.45)
    if a <= 0: return
    label(main, 'REMEMBER', XC, 330, a * eo(prog(t, 43.9, 44.4)), SKY, 48, 'MontBlack', 14)
    p = R.eback(prog(t, 44.1, 44.7))
    big = fit('SINS 7+', 'MontBlack', 150, WHITE, 880)
    put(glow, big, XC, 475, a * 0.35 * clamp(p), clamp(p, 0, 1.2)); put(main, big, XC, 475, a * clamp(p), clamp(p, 0, 1.2))
    label(main, 'call the spine surgeon', XC, 600, a * eo(prog(t, 44.5, 45.0)), SKY, 44, 'MontBlack', 0)
    label(main, '0–6 stable  ·  7–12 potentially unstable', XC, 665, a * eo(prog(t, 44.8, 45.3)), ICE, 30, 'MontXB', 0)
    label(main, '13–18 unstable', XC, 710, a * eo(prog(t, 44.8, 45.3)), ICE, 30, 'MontXB', 0)
    q = eo(prog(t, 45.2, 45.8))
    refs = ['Fisher CG, et al. Spine 2010;35(22):E1221–9', 'Fourney DR, et al. J Clin Oncol 2011;29(22):3072–7',
            'Fisher CG, et al. AJR 2014;203(4):869–74', 'Ivanishvili Z, Fourney DR. Global Spine J 2014;4(2):129–36']
    put(main, card(880, 340, fill=(24, 44, 70, 160), outline=SKY + (80,)), XC, 966, a * q)
    for i, r_ in enumerate(refs):
        put(main, fit(r_, 'MontXB', 30, ICE, 820), XC, 860 + i * 72, a * q)
    label(main, 'Save it  ·  Share it with a colleague', XC, 1300, a * eo(prog(t, 45.8, 46.4)), WHITE, 38, 'MontXB', 1)

SCENES = [s1, s2, s3, s4, s5, s6, s7, s8]
if __name__ == '__main__':
    main_cli(TL, SCENES, hook_end=2.8, resume=3.4)
