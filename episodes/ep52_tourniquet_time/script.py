"""Orthojets EP52 - ORTHO NUMBERS #12 - Tourniquet at 2 hours: deflate or carry on?
Sources (verified on PubMed abstracts, 2026-12-21; PubMed is the only verification source):
  Odinsson A, Finsen V. Tourniquet use and its complications in Norway. J Bone Joint Surg Br 2006;88(8):1090-2.
    PMID 16877612, doi 10.1302/0301-620X.88B8.17668.
    Two years, 265 Norwegian orthopaedic surgeons, 71 institutions, 63,484 operations under a tourniquet (questionnaire).
    Most felt the tourniquet could be left on for two hours and re-applied after 15 minutes.
    26 complications that might have been due to the tourniquet (one in 2442 operations); 15 neurological:
    3 upper limb (one in 6155 operations), 12 lower limb (one in 3752). 2 permanent (one in 31,742 operations), the rest
    resolved within six months. One permanent and one transient complication occurred after tourniquet times of 3 hours.
    The incidence is still at least as high as estimated in the 1970s.
  Sapega AA, Heppenstall RB, Chance B, Park YS, Sokolow D. Optimizing tourniquet application and release times in
    extremity surgery. J Bone Joint Surg Am 1985;67(2):303-14. PMID 3968122 (no DOI in PubMed).
    Canine hind limbs, 36 experiments, 3 h total tourniquet time in 7 protocols (3 x 1 h, 2 x 1.5 h, 2 h + 1 h,
    3 h continuous; 5- or 15-min reperfusion intervals). Complete intracellular bioenergetic recovery within 5 min after
    release in all instances. One or more 5-min reperfusion intervals significantly reduced ischaemic cell injury;
    no additional benefit from 15 min. The longest period of continuous ischaemia related most closely to cell damage.
    3 x 1 h and 2 x 1.5 h produced comparatively little muscle damage.
  Noordin S, McEwen JA, Kragh JF, Eisen A, Masri BA. Surgical tourniquets in orthopaedics. J Bone Joint Surg Am
    2009;91(12):2958-67. PMID 19952261, doi 10.2106/JBJS.I.00634. Review: higher tourniquet pressure and higher pressure
    gradients under the cuff = higher risk of nerve injury; measuring limb occlusion pressure (LOP) helps minimise
    pressure; wider, contoured pneumatic cuffs reduce pressure levels and gradients.
  Diagrams: left thigh AP (kit/femur.py) with a pneumatic cuff on the proximal thigh; schematic mid-thigh cross-section
  of the RIGHT thigh viewed from below (medial on the viewer's right): femur with linea aspera, quadriceps anterior,
  adductors medial, hamstrings posterior, femoral artery and vein anteromedial, sciatic nerve posterior to the femur.
"""
import os, sys, math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageChops
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'kit'))
from ep_common import *
import femur as FEM

XRAY = (168, 208, 242)
SS = 2
XC = 510

def arr(m): return np.asarray(m, np.float32) / 255
def img(a): return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))
def lerp(a_, b_, r): return a_ + (b_ - a_) * r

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

# ------------------------------------------------------------------ left thigh AP with a pneumatic cuff
OX, OY = 70, 20
LW, LH = 620, 1330
def B(p): return (p[0] + OX, p[1] + OY)

def mask_poly(pts, smooth=True):
    big = Image.new('L', (LW * SS, LH * SS)); d = ImageDraw.Draw(big)
    pp = FEM.catmull(pts, 8) if smooth else pts
    d.polygon([(B(p)[0] * SS, B(p)[1] * SS) for p in pp], fill=255)
    return big.resize((LW, LH), Image.LANCZOS)

FEMUR_M = arr(mask_poly(FEM.outline()))
# soft-tissue thigh (medial on the viewer's left): wide at the groin, tapering to the knee
THIGH = [(-30, 20), (250, 0), (470, 30), (500, 200), (484, 450), (456, 760), (420, 1060), (404, 1230), (400, 1330),
         (124, 1330), (120, 1230), (110, 1060), (92, 760), (70, 450), (52, 260), (10, 140)]
THIGH_M = arr(mask_poly(THIGH, smooth=True).filter(ImageFilter.GaussianBlur(2)))
CUFF_Y0, CUFF_Y1 = 430, 610
def cuff_mask():
    big = Image.new('L', (LW * SS, LH * SS)); d = ImageDraw.Draw(big)
    top = [(x, CUFF_Y0 + 22 * math.sin(math.pi * (x - 50) / 445)) for x in range(50, 496, 15)]
    bot = [(x, CUFF_Y1 + 22 * math.sin(math.pi * (x - 50) / 445)) for x in range(495, 49, -15)]
    d.polygon([(B(p)[0] * SS, B(p)[1] * SS) for p in top + bot], fill=255)
    return big.resize((LW, LH), Image.LANCZOS)
CUFF_M = cuff_mask()
CUFF_COL = (86, 124, 176)
_yy, _xx = np.mgrid[0:LH, 0:LW].astype(np.float32)

def build_limb():
    lay = Image.new('RGBA', (LW, LH))
    fade = np.clip((_yy - 40) / 190, 0, 1) * np.clip((LH - 20 - _yy) / 160, 0, 1)
    lay.alpha_composite(volume(img(THIGH_M * fade), (78, 112, 156), 0.72, r=40, relief=0.9))
    lay.alpha_composite(bone_xray(img(FEMUR_M * np.clip((LH - 60 - _yy) / 140, 0, 1)), XRAY, alpha=0.97, seed=11, cortex=9))
    cuff = volume(CUFF_M, CUFF_COL, 1.0, r=14, relief=0.9)
    lay.alpha_composite(drop_shadow(cuff, dx=4, dy=8, blur=8, opacity=0.6))
    d = ImageDraw.Draw(lay)                               # velcro seam
    seam = [(B((x, (CUFF_Y0 + CUFF_Y1) / 2 + 22 * math.sin(math.pi * (x - 50) / 445)))) for x in range(60, 486, 10)]
    d.line(seam, fill=(170, 200, 232, 150), width=4)
    return drop_shadow(lay, dx=8, dy=14, blur=12, opacity=0.45)

_lb = {}
def limb(s):
    k = round(s, 3)
    if 'b' not in _lb: _lb['b'] = build_limb()
    if k not in _lb:
        _lb[k] = _lb['b'].resize((int(LW * s), int(LH * s)), Image.LANCZOS)
        if len(_lb) > 40: b = _lb['b']; _lb.clear(); _lb['b'] = b
    return _lb[k]

def lp(cx, cy, s, q):
    c = B(q); return cx - LW * s / 2 + c[0] * s, cy - LH * s / 2 + c[1] * s

def tubing(main, cx, cy, s, a, end):
    """inflation tube from the lateral end of the cuff to a point on the canvas"""
    if a <= 0: return
    p0 = lp(cx, cy, s, (492, (CUFF_Y0 + CUFF_Y1) / 2 + 2))
    pts = FEM.catmull([p0, (p0[0] + 60, p0[1] - 10), (end[0] - 40, end[1] + 60), end], 12, False)
    d = ImageDraw.Draw(main)
    d.line(pts, fill=(20, 34, 54, int(200 * a)), width=14, joint='curve')
    d.line(pts, fill=CUFF_COL + (int(255 * a),), width=9, joint='curve')

def clock(main, glow, cx, cy, r, minutes, a, col=None):
    """tourniquet timer ring: 0-120 min sweep, h:mm in the centre"""
    if a <= 0: return
    col = col or (WARN if minutes >= 119.5 else SKY)
    lay = aa_image(W, H); d = ImageDraw.Draw(lay)
    d.ellipse((cx - r - 8, cy - r - 2, cx + r + 8, cy + r + 14), fill=(6, 14, 26, int(120 * a)))
    d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(28, 50, 80, int(235 * a)), outline=(120, 150, 186, int(200 * a)), width=4)
    d.arc((cx - r + 14, cy - r + 14, cx + r - 14, cy + r - 14), 0, 360, fill=(52, 78, 112, int(255 * a)), width=18)
    sweep = 360 * clamp(minutes / 120)
    if sweep > 1:
        d.arc((cx - r + 14, cy - r + 14, cx + r - 14, cy + r - 14), -90, -90 + sweep, fill=col + (int(255 * a),), width=18)
        ImageDraw.Draw(glow).arc((cx - r + 14, cy - r + 14, cx + r - 14, cy + r - 14), -90, -90 + sweep, fill=col + (int(110 * a),), width=30)
    for k in range(12):
        ang = math.radians(-90 + k * 30); r0, r1 = r - 44, r - 34
        d.line([(cx + r0 * math.cos(ang), cy + r0 * math.sin(ang)), (cx + r1 * math.cos(ang), cy + r1 * math.sin(ang))],
               fill=ICE + (int(170 * a),), width=3)
    main.alpha_composite(lay)
    m = int(round(minutes))
    txt = f'{m // 60}:{m % 60:02d}'
    put(main, fit(txt, 'MontBlack', int(r * 0.62), WHITE, r * 1.3), cx, cy - r * 0.06, a)
    put(main, tl('h : min', 'MontXB', 28, SUB), cx, cy + r * 0.4, a)

# ------------------------------------------------------------------ mid-thigh cross-section (right thigh, from below)
SW = 680; SC = SW / 2
FAT, MUSC, MUSC2, MUSC3 = (214, 186, 140), (178, 82, 92), (166, 76, 102), (186, 92, 84)
NERVE, ART, VEIN = (244, 212, 104), (214, 60, 66), (86, 116, 196)
FEM_C, FEM_R = (0, -18), 64
def smask(fn):
    big = Image.new('L', (SW * SS, SW * SS)); fn(ImageDraw.Draw(big), lambda x, y: ((SC + x) * SS, (SC + y) * SS))
    return big.resize((SW, SW), Image.LANCZOS)
def ell(d, P, cx, cy, rx, ry, f=255):
    (x0, y0), (x1, y1) = P(cx - rx, cy - ry), P(cx + rx, cy + ry); d.ellipse((x0, y0, x1, y1), fill=f)
def sector(a0, a1):
    big = Image.new('L', (SW * SS, SW * SS)); d = ImageDraw.Draw(big)
    P = lambda x, y: ((SC + x) * SS, (SC + y) * SS)
    ell(d, P, 0, 0, 236, 214)
    wedge = Image.new('L', big.size); dw = ImageDraw.Draw(wedge)
    dw.polygon([P(*FEM_C)] + [P(FEM_C[0] + 600 * math.cos(math.radians(a)), FEM_C[1] + 600 * math.sin(math.radians(a)))
                              for a in np.linspace(a0, a1, 30)], fill=255)
    m = ImageChops.multiply(big, wedge)
    sep = Image.new('L', big.size); ds = ImageDraw.Draw(sep)     # thin fascial septa between compartments
    for a in (a0, a1):
        ds.line([P(*FEM_C), P(FEM_C[0] + 600 * math.cos(math.radians(a)), FEM_C[1] + 600 * math.sin(math.radians(a)))], fill=255, width=7 * SS)
    m = ImageChops.subtract(m, sep)
    return m.resize((SW, SW), Image.LANCZOS)

ANT_M = sector(150, 345)        # quadriceps (anterior, top)
MED_M = sector(-15, 75)         # adductors (medial, viewer's right)
POS_M = sector(75, 150)         # hamstrings (posterior, bottom)
SKIN_M = smask(lambda d, P: ell(d, P, 0, 0, 262, 240))
def _femur(d, P):
    ell(d, P, FEM_C[0], FEM_C[1], FEM_R, FEM_R)
    d.polygon([P(-16, FEM_C[1] + 54), P(16, FEM_C[1] + 54), P(0, FEM_C[1] + 82)], fill=255)   # linea aspera
FEMX_M = smask(_femur)
ARTP, VEINP, NERVP = (150, -86), (176, -56), (18, 152)
ART_M = smask(lambda d, P: ell(d, P, *ARTP, 17, 17))
VEIN_M = smask(lambda d, P: ell(d, P, *VEINP, 20, 17))
NERV_M = smask(lambda d, P: ell(d, P, *NERVP, 25, 18))
def _ring(d, P):
    ell(d, P, 0, 0, 302, 280); ell(d, P, 0, 0, 266, 244, 0)
CUFFR_M = smask(_ring)

def build_section():
    lay = Image.new('RGBA', (SW, SW))
    lay.alpha_composite(volume(SKIN_M, FAT, 1.0, r=18, relief=0.6))
    for m, c in ((ANT_M, MUSC), (MED_M, MUSC2), (POS_M, MUSC3)):
        lay.alpha_composite(volume(m, c, 1.0, r=14, relief=0.7))
    # muscle fibre texture: faint radial streaks
    tex = Image.new('RGBA', (SW, SW)); dt = ImageDraw.Draw(tex)
    rng = np.random.default_rng(5)
    for _ in range(90):
        a = rng.uniform(0, 2 * math.pi); r0 = rng.uniform(80, 150); r1 = r0 + rng.uniform(40, 80)
        dt.line([(SC + FEM_C[0] + r0 * math.cos(a), SC + FEM_C[1] + r0 * math.sin(a)),
                 (SC + FEM_C[0] + r1 * math.cos(a), SC + FEM_C[1] + r1 * math.sin(a))], fill=(255, 210, 210, 26), width=2)
    musc = ImageChops.lighter(ImageChops.lighter(ANT_M, MED_M), POS_M)
    tex.putalpha(ImageChops.multiply(tex.getchannel('A'), musc)); lay.alpha_composite(tex)
    lay.alpha_composite(drop_shadow(bone_xray(FEMX_M, XRAY, 1.0, cortex=16, seed=4), dx=3, dy=5, blur=6, opacity=0.6))
    for m, c in ((VEIN_M, VEIN), (ART_M, ART), (NERV_M, NERVE)):
        lay.alpha_composite(drop_shadow(volume(m, c, 1.0, r=6, relief=0.9), dx=2, dy=3, blur=3, opacity=0.6))
    return drop_shadow(lay, dx=8, dy=14, blur=12, opacity=0.5)

_sec = {}
def section():
    if 's' not in _sec:
        _sec['s'] = build_section()
        _sec['c'] = drop_shadow(volume(CUFFR_M, CUFF_COL, 1.0, r=10, relief=0.9), dx=3, dy=6, blur=8, opacity=0.6)
    return _sec['s'], _sec['c']

SEC_CX, SEC_CY = 520, 830
def sp(p): return SEC_CX + p[0], SEC_CY + p[1]

TL = Timeline(50.0, [(9.6, 1.4), (17.4, 1.6), (21.6, 1.2), (28.6, 1.8), (35.6, 1.8), (42.6, 1.6), (49.0, 0.9)])

# ------------------------------------------------------------------ scenes
def s1(t, main, glow, fx):                                     # HOOK / cover
    a = win(t, 0, 3.4, 0.0, 0.4)
    if a <= 0: return
    put(main, pill('ORTHO NUMBERS  #12', 'MontXB', 34, NAVY, SKY + (255,), h=70), W / 2, 410, a * eo(prog(t, 0.0, 0.3)))
    q = eo(prog(t, 0.0, 0.25))
    put(main, fit('Tourniquet at 2 hours:', 'MontXB', 50, ICE, 880), W / 2, 500, a * q)
    p = R.eback(prog(t, 0.05, 0.5))
    for txt, yy in [('DEFLATE', 620), ('OR CARRY ON?', 755)]:
        k1 = fit(txt, 'MontBlack', 128, WHITE, 860)
        put(glow, k1, W / 2, yy, a * 0.25 * clamp(p), clamp(p, 0, 1.2)); put(main, k1, W / 2, yy, a * clamp(p), clamp(p, 0, 1.2))
    fx['flash'] += 0.2 * math.exp(-((t - 0.45) / 0.08) ** 2)
    q = eo(prog(t, 0.5, 1.0))
    put(main, pill('63,484 OPERATIONS, ONE NUMBER', 'MontBlack', 32, NAVY, SKY + (255,), h=72), W / 2, 880 + 20 * (1 - q), a * q)
    hq = eo(prog(t, 0.0, 0.3)); s = 0.42
    tubing(main, 330, 1260, s, a * hq, (640, 1170))
    put(main, limb(s), 330, 1260 + 14 * (1 - hq), a * hq)
    mins = lerp(96, 120, eio(prog(t, 0.1, 1.2)))
    clock(main, glow, 760, 1170, 145, mins, a * eo(prog(t, 0.05, 0.4)))
    label(main, 'TOURNIQUET TIME', 760, 1360, a * eo(prog(t, 0.3, 0.7)), SUB, 30, 'MontXB', 2)

def s2(t, main, glow, fx):                                     # the 2-hour limit: limb + cuff + timer
    a = win(t, 3.3, 11.2, 0.35, 0.4)
    if a <= 0: return
    p = eo(prog(t, 3.4, 3.9))
    put(main, fit('THE 2-HOUR LIMIT', 'MontBlack', 70, WHITE, 880, track=2), XC, 250, a * p, 1, 10 * (1 - p))
    label(main, '265 surgeons  ·  71 institutions  ·  Norway', XC, 325, a * eo(prog(t, 3.6, 4.1)), SKY, 34, 'MontXB', 0)
    cx, cy, s = 290, 880, 0.6
    q = eo(prog(t, 3.6, 4.3))
    tubing(main, cx, cy, s, a * q, (700, 560))
    put(main, limb(s), cx, cy + 20 * (1 - q), a * q)
    mins = 120 * eio(prog(t, 4.4, 7.6))
    clock(main, glow, 770, 650, 150, mins, a * eo(prog(t, 3.8, 4.3)))
    pointer(main, a * eo(prog(t, 4.6, 5.1)), lp(cx, cy, s, (470, 525)), 780, 900, 'PNEUMATIC CUFF', ICE, 30)
    pointer(main, a * eo(prog(t, 5.0, 5.5)), lp(cx, cy, s, (290, 800)), 800, 1040, 'FEMUR', ICE, 30)
    label(main, 'left thigh AP', cx, 1305, a * eo(prog(t, 4.6, 5.1)), SUB, 28, 'MontXB', 0)
    q = eo(prog(t, 7.4, 7.9))
    if q > 0:
        y = 1470 + 20 * (1 - q)
        put(main, card(880, 260, outline=SKY + (150,)), XC, y, a * q)
        put(main, fit('MOST SAID: 2 HOURS', 'MontBlack', 64, WHITE, 820), XC, y - 60, a * q)
        label(main, 'then re-apply after a 15-minute break', XC, y + 30, a * eo(prog(t, 8.0, 8.5)), ICE, 34, 'MontXB', 0)
        label(main, "surgeons' opinion in a survey, not a trial", XC, y + 86, a * eo(prog(t, 8.3, 8.8)), SUB, 28, 'MontXB', 0)
    label(main, 'Odinsson & Finsen  ·  J Bone Joint Surg Br 2006', XC, 1660, a * eo(prog(t, 4.0, 4.5)), SUB, 28, 'MontXB', 0)

def s3(t, main, glow, fx):                                     # centrepiece: under the cuff (cross-section)
    a = win(t, 11.0, 22.6, 0.35, 0.4)
    if a <= 0: return
    p = R.eback(prog(t, 11.1, 11.6))
    put(main, tl('UNDER THE CUFF', 'MontBlack', 74, WHITE, track=2), XC, 250, a * clamp(p), clamp(p, 0, 1.2))
    label(main, 'right mid-thigh, seen from below', XC, 325, a * eo(prog(t, 11.3, 11.8)), SKY, 32, 'MontXB', 0)
    sec, cuff = section()
    q = eo(prog(t, 11.3, 12.0))
    put(main, sec, SEC_CX, SEC_CY + 20 * (1 - q), a * q)
    cq = eo(prog(t, 12.4, 13.0))
    put(main, cuff, SEC_CX, SEC_CY, a * cq, 1 + 0.06 * (1 - cq))
    # inward pressure arrows around the cuff
    pr = eo(prog(t, 13.0, 13.6))
    if pr > 0:
        d = ImageDraw.Draw(main); pul = 0.5 + 0.5 * math.sin(t * 5)
        for k in range(7):
            ang = math.radians([18, 126, 162, 198, 234, 306, 342][k]); ro = 335 + 12 * pul; ri = 305 + 12 * pul
            ex, ey = SEC_CX + ri * math.cos(ang), SEC_CY + ri * 0.93 * math.sin(ang)
            sx, sy = SEC_CX + (ro + 30) * math.cos(ang), SEC_CY + (ro + 30) * 0.93 * math.sin(ang)
            if not (60 < sx < 960 and 200 < sy < 1700): continue
            d.line([(sx, sy), (ex, ey)], fill=WHITE + (int(220 * a * pr),), width=6)
            ux, uy = (ex - sx), (ey - sy); L = math.hypot(ux, uy); ux, uy = ux / L, uy / L
            d.polygon([(ex + ux * 6, ey + uy * 6), (ex - ux * 16 - uy * 11, ey - uy * 16 + ux * 11),
                       (ex - ux * 16 + uy * 11, ey - uy * 16 - ux * 11)], fill=WHITE + (int(220 * a * pr),))
    # labels
    pointer(main, a * eo(prog(t, 13.4, 13.9)), sp((-60, -150)), 200, 440, 'QUADRICEPS', ICE, 30)
    pointer(main, a * eo(prog(t, 13.8, 14.3)), sp((-26, -40)), 150, 760, 'FEMUR', ICE, 30)
    pointer(main, a * eo(prog(t, 14.2, 14.7)), sp(ARTP), 790, 440, 'FEMORAL A + V', ICE, 30)
    pointer(main, a * eo(prog(t, 14.6, 15.1)), sp((-120, 120)), 190, 1170, 'HAMSTRINGS', ICE, 30)
    pointer(main, a * eo(prog(t, 15.0, 15.5)), sp((140, 70)), 846, 1085, 'ADDUCTORS', ICE, 28)
    nq = eo(prog(t, 15.4, 15.9))
    if nq > 0:
        pul = 0.6 + 0.4 * math.sin(t * 6)
        gd = ImageDraw.Draw(glow); x, y = sp(NERVP)
        gd.ellipse((x - 46, y - 40, x + 46, y + 40), fill=WARN + (int(170 * a * nq * pul),))
        pointer(main, a * nq, sp(NERVP), 790, 1200, 'SCIATIC NERVE', WARN, 32)
    lq = eo(prog(t, 12.2, 12.7))
    label(main, 'ANT', SEC_CX, SEC_CY - 352, a * lq, SUB, 28, 'MontXB', 2)
    label(main, 'MED', SEC_CX + 382, SEC_CY, a * lq, SUB, 28, 'MontXB', 2)
    label(main, 'POST', SEC_CX, SEC_CY + 352, a * lq, SUB, 28, 'MontXB', 2)
    q = eo(prog(t, 16.2, 16.7))
    if q > 0:
        y = 1440 + 20 * (1 - q)
        put(main, card(880, 290, outline=WARN + (170,)), XC, y, a * q)
        put(main, fit('15 OF 26: NERVE', 'MontBlack', 68, WARN, 820), XC, y - 70, a * q)
        label(main, 'most were neurological (arm and leg)', XC, y + 10, a * q, ICE, 34, 'MontXB', 0)
        label(main, 'higher pressure: linked to nerve injury', XC, y + 80, a * eo(prog(t, 18.8, 19.3)), WHITE, 34, 'MontBlack', 0)
    label(main, 'Odinsson 2006  ·  Noordin et al. JBJS Am 2009', XC, 1660, a * eo(prog(t, 16.4, 16.9)), SUB, 28, 'MontXB', 0)

def s4(t, main, glow, fx):                                     # how often
    a = win(t, 22.4, 30.2, 0.35, 0.4)
    if a <= 0: return
    p = R.eback(prog(t, 22.5, 23.0))
    put(main, tl('HOW OFTEN?', 'MontBlack', 80, WHITE, track=2), XC, 250, a * clamp(p), clamp(p, 0, 1.2))
    label(main, '63,484 operations under a tourniquet', XC, 325, a * eo(prog(t, 22.7, 23.2)), SKY, 34, 'MontXB', 0)
    q = eo(prog(t, 23.0, 23.5))
    if q > 0:
        y = 545 + 20 * (1 - q)
        put(main, card(880, 230, outline=SKY + (140,)), XC, y, a * q)
        label(main, 'POSSIBLE TOURNIQUET COMPLICATIONS', XC, y - 70, a * q, WHITE, 32, 'MontBlack', 1)
        put(main, tl('26', 'MontBlack', 110, SKY), 250, y + 30, a * q)
        im = tl('1 in 2,442 operations', 'MontXB', 42, ICE); put(main, im, 360 + im.width / 2, y + 30, a * q)
    q = eo(prog(t, 24.4, 24.9))
    if q > 0:
        y = 905 + 20 * (1 - q); top = y - 190
        put(main, card(880, 380, outline=WARN + (160,)), XC, y, a * q)
        label(main, '15 NERVE COMPLICATIONS', XC, top + 60, a * q, WARN, 40, 'MontBlack', 1)
        for j, (nm, n, rate, w) in enumerate([('LOWER LIMB', 12, '1 in 3,752', 6155 / 3752), ('UPPER LIMB', 3, '1 in 6,155', 1.0)]):
            g = eio(prog(t, 24.8 + 0.4 * j, 25.5 + 0.4 * j)); yy = top + 160 + j * 130
            im = tl(nm, 'MontBlack', 32, ICE); put(main, im, 105 + im.width / 2, yy - 40, a * q)
            im = tl(f'{n} cases', 'MontXB', 30, SUB); put(main, im, 105 + im.width / 2, yy + 8, a * q)
            bar(main, glow, 380, yy - 30, 380 + 300 * w / (6155 / 3752) * g, yy + 30, WARN if j == 0 else SKY, a * q)
            if g > 0.05: label(main, rate, 380 + 300 * w / (6155 / 3752) * g + 110 if j else 820, yy, a * q * clamp(g * 2 - 1), WHITE, 32, 'MontBlack', 0)
    q = eo(prog(t, 26.6, 27.1))
    if q > 0:
        y = 1320 + 20 * (1 - q)
        put(main, card(880, 260, outline=SKY + (140,)), XC, y, a * q)
        label(main, 'PERMANENT: 2  (1 in 31,742)', XC, y - 70, a * q, WHITE, 44, 'MontBlack', 0)
        label(main, 'the rest resolved within 6 months', XC, y - 8, a * q, ICE, 32, 'MontXB', 0)
        put(main, fit('after 3 h of tourniquet: 1 permanent, 1 transient', 'MontBlack', 34, WARN, 820), XC, y + 62, a * eo(prog(t, 27.4, 27.9)))
    label(main, 'Odinsson & Finsen  ·  J Bone Joint Surg Br 2006', XC, 1620, a * eo(prog(t, 23.2, 23.6)), SUB, 28, 'MontXB', 0)

def s5(t, main, glow, fx):                                     # why a break helps (Sapega)
    a = win(t, 30.0, 37.2, 0.35, 0.4)
    if a <= 0: return
    p = R.eback(prog(t, 30.1, 30.6))
    put(main, tl('WHY A BREAK HELPS', 'MontBlack', 70, WHITE, track=1), XC, 250, a * clamp(p), clamp(p, 0, 1.2))
    label(main, 'canine model  ·  3 h of tourniquet in total', XC, 325, a * eo(prog(t, 30.3, 30.8)), SKY, 32, 'MontXB', 0)
    X0, X1 = 110, 910; px = (X1 - X0) / 185                   # 180 min + 5 min break
    rows = [(30.6, '3 h CONTINUOUS', [(0, 180, WARN)], 'most cell damage'),
            (31.8, '1.5 h + 5 min + 1.5 h', [(0, 90, GOOD), (95, 185, GOOD)], 'comparatively little damage')]
    for i, (t0, head, segs, res) in enumerate(rows):
        q = eo(prog(t, t0, t0 + 0.45))
        if q <= 0: continue
        y = 540 + i * 270 + 20 * (1 - q)
        put(main, card(880, 240, outline=(WARN if i == 0 else GOOD) + (170,)), XC, y, a * q)
        im = tl(head, 'MontBlack', 40, WHITE); put(main, im, 110 + im.width / 2, y - 62, a * q)
        g = eio(prog(t, t0 + 0.3, t0 + 1.2))
        for (m0, m1, col) in segs:
            e = min(m1, m0 + (185 * g - m0)) if 185 * g > m0 else m0
            if e > m0: bar(main, glow, X0 + m0 * px, y - 14, X0 + e * px, y + 34, col, a * q, r=12)
        im = tl(res, 'MontXB', 32, WARN if i == 0 else GOOD)
        put(main, im, XC, y + 80, a * eo(prog(t, t0 + 1.0, t0 + 1.4)))
    for k, (txt, col) in enumerate([('muscle energy fully back within 5 min', GOOD),
                                   ('5-min breaks: less cell injury', GOOD),
                                   ('15-min breaks: no extra benefit', SKY),
                                   ('longest unbroken ischaemia: most damage', WARN)]):
        qq = eo(prog(t, 33.4 + 0.5 * k, 33.8 + 0.5 * k))
        if qq <= 0: continue
        yy = 1150 + k * 92
        check(ImageDraw.Draw(main), 125, yy, 34, col, a * qq) if col != WARN else cross(ImageDraw.Draw(main), 125, yy, 32, col, a * qq)
        im = fit(txt, 'MontXB', 36, ICE, 760); put(main, im, 170 + im.width / 2, yy, a * qq)
    label(main, 'Sapega et al.  ·  J Bone Joint Surg Am 1985', XC, 1620, a * eo(prog(t, 30.8, 31.2)), SUB, 28, 'MontXB', 0)

TIPS = [('Call the time at 2 hours', 'MOST SURGEONS SET THE LIMIT AT 2 h', 'Odinsson & Finsen 2006  ·  national survey'),
        ('Need longer? Deflate first', 'A 5-MIN BREAK RESTORED MUSCLE ENERGY', 'Sapega et al. 1985  ·  canine model'),
        ('Set pressure from the LOP', 'WIDE, CONTOURED CUFF = LOWER PRESSURE', 'Noordin et al. JBJS Am 2009  ·  review')]
def s6(t, main, glow, fx):
    a = win(t, 37.0, 43.6, 0.4, 0.4)
    if a <= 0: return
    label(main, 'TIPS  &  TRICKS', XC, 300, a * eo(prog(t, 37.1, 37.6)), SKY, 56, 'MontBlack', 6)
    for i, (h_, sub, ref) in enumerate(TIPS):
        t0 = 37.5 + 1.6 * i; q = eo(prog(t, t0, t0 + 0.5))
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
    big = fit('2 HOURS', 'MontBlack', 160, WHITE, 880)
    put(glow, big, XC, 470, a * 0.35 * clamp(p), clamp(p, 0, 1.2)); put(main, big, XC, 470, a * clamp(p), clamp(p, 0, 1.2))
    label(main, 'then deflate: a break before re-inflating', XC, 600, a * eo(prog(t, 44.1, 44.6)), GOOD, 40, 'MontBlack', 0)
    label(main, 'measure the LOP, use a wide contoured cuff', XC, 670, a * eo(prog(t, 44.4, 44.9)), ICE, 34, 'MontXB', 0)
    label(main, 'survey opinion + canine data, not an RCT', XC, 728, a * eo(prog(t, 44.6, 45.1)), SUB, 28, 'MontXB', 0)
    q = eo(prog(t, 44.8, 45.4))
    refs = ['Odinsson A, Finsen V. JBJS Br 2006;88:1090–2', 'Sapega AA, et al. JBJS Am 1985;67:303–14',
            'Noordin S, et al. JBJS Am 2009;91:2958–67']
    put(main, card(880, 280, fill=(24, 44, 70, 160), outline=SKY + (80,)), XC, 900, a * q)
    for i, r_ in enumerate(refs):
        put(main, fit(r_, 'MontXB', 30, ICE, 820), XC, 820 + i * 80, a * q)
    label(main, 'Save it  ·  Share it with a colleague', XC, 1200, a * eo(prog(t, 45.4, 46.0)), WHITE, 38, 'MontXB', 1)

SCENES = [s1, s2, s3, s4, s5, s6, s7]
if __name__ == '__main__':
    main_cli(TL, SCENES, hook_end=2.8, resume=3.4)
