"""Orthojets EP62 - ORTHO NUMBERS #13 - After ankle ORIF: weight-bear at 2 weeks or 6?
Sources (verified on PubMed abstracts, 2026-12-28; PubMed is the only verification source):
  Bretherton CP, Achten J, Jogarah V, et al; WAX Investigators. Early versus delayed weight-bearing following operatively
    treated ankle fracture (WAX): a non-inferiority, multicentre, randomised controlled trial. Lancet 2024;403(10446):2787-97.
    PMID 38848738, doi 10.1016/S0140-6736(24)00710-4 (erratum Lancet 2025;405:978, PMID 40121066).
    Usual instruction: avoid walking for 6 weeks after surgery (delayed); early = walking 2 weeks after surgery.
    Pragmatic, multicentre, randomised non-inferiority trial, 561 adults (18+) with acute surgery for an unstable ankle
    fracture, 23 UK NHS hospitals; delayed n=280, early n=281. Excluded: hindfoot nail, no protective ankle sensation
    (eg peripheral neuropathy), no capacity to consent, unable to adhere. Not masked. Primary outcome OMAS at 4 months
    (per protocol); non-inferiority margin -6 points. Primary data from 480 (86%).
    OMAS at 4 months: early 65.9 vs delayed 61.2; adjusted mean difference 4.47 (95% CI 0.58 to 8.37, p=0.024);
    superiority (ITT) 4.42 (0.53 to 8.32, p=0.026) in favour of early weight-bearing.
    Complications (one or more): early 46 (16%) vs delayed 39 (14%); adjusted OR 1.18 (0.80 to 1.75), p=0.40.
    Mean NHS + PSS costs GBP 725 (early) vs 785 (delayed). Probability early WB cost-effective above 80%.
    Conclusion: early WB clinically non-inferior and highly likely cost-effective.
  Bretherton CP et al. WAX protocol. BMC Musculoskelet Disord 2021;22:672. PMID 34372803, doi 10.1186/s12891-021-04560-7.
    Early group: weight-bear as pain allows from randomisation, 2 weeks after surgery; delayed: no weight-bearing for a
    further 4 weeks.
  Smeeing DPJ et al. Weight-bearing and mobilization in the postoperative care of ankle fractures: systematic review and
    meta-analysis of RCTs and cohort studies. PLoS One 2015;10(2):e0118320. PMID 25695796, doi 10.1371/journal.pone.0118320.
    25 articles. Ankle exercises: earlier return to work/daily activities vs immobilisation (MD -20.76 days, 95% CI -40.02
    to -1.50). Complications: no difference early vs late weight-bearing (RR 1.26, 95% CI 0.56 to 2.85).
  Diagram: right ankle AP (mortise) schematic, fibula on the viewer's left (lateral), medial malleolus on the right;
  lateral malleolus tip lower than medial; oblique Weber B fibular fracture at the joint line fixed with a lateral plate
  and screws; talus under the plafond with even joint space.
"""
import os, sys, math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'kit'))
from ep_common import *
import femur as FEM

XRAY = (168, 208, 242)
METAL = (236, 242, 250)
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

def down_arrow(main, glow, x, y0, y1, col, a, w=26):
    if a <= 0: return
    d = ImageDraw.Draw(main)
    d.rounded_rectangle((x - w / 2, y0, x + w / 2, y1 - 34), 8, fill=col + (int(240 * a),))
    d.polygon([(x - w * 1.5, y1 - 40), (x + w * 1.5, y1 - 40), (x, y1)], fill=col + (int(240 * a),))
    ImageDraw.Draw(glow).rounded_rectangle((x - w / 2, y0, x + w / 2, y1 - 34), 8, fill=col + (int(90 * a),))

# ------------------------------------------------------------------ right ankle AP (mortise) with a lateral fibular plate
AW, AH = 600, 880
OX, OY = 40, 30
def B(p): return (p[0] + OX, p[1] + OY)

def mask_poly(pts, smooth=True):
    big = Image.new('L', (AW * SS, AH * SS)); d = ImageDraw.Draw(big)
    pp = FEM.catmull(pts, 8) if smooth else pts
    d.polygon([(B(p)[0] * SS, B(p)[1] * SS) for p in pp], fill=255)
    return big.resize((AW, AH), Image.LANCZOS)

TIBIA = [(272, 0), (410, 0), (414, 300), (436, 430), (468, 530), (486, 610), (490, 690), (482, 736), (462, 748),
         (446, 728), (438, 668), (424, 636), (380, 616), (300, 606), (236, 612), (206, 604), (202, 560), (216, 470), (250, 380), (266, 300)]
FIBULA = [(150, 0), (198, 0), (204, 300), (200, 450), (196, 560), (190, 640), (186, 722), (170, 792), (142, 804),
          (122, 772), (126, 700), (130, 620), (138, 450), (146, 300)]
TALUS = [(212, 646), (250, 628), (300, 618), (360, 620), (410, 636), (430, 670), (428, 770), (400, 830), (252, 842),
         (198, 810), (196, 730), (202, 680)]
SOFT = [(110, 0), (470, 0), (500, 420), (540, 620), (548, 760), (520, 880), (90, 880), (84, 760), (92, 600), (96, 420)]
FRACT = [(193, 606), (176, 578), (158, 548), (138, 512)]     # oblique Weber B line, joint level -> proximal-lateral
PLATE = [(127, 420), (127, 450), (124, 540), (121, 620), (117, 700), (116, 724)]   # contoured to the lateral fibula
def plate_x(y):
    for (x0, y0), (x1, y1) in zip(PLATE, PLATE[1:]):
        if y0 <= y <= y1: return x0 + (x1 - x0) * (y - y0) / (y1 - y0)
    return PLATE[-1][0]
SCREWS = [450, 494, 538, 640, 680]

TIB_M = arr(mask_poly(TIBIA)); FIB_M = arr(mask_poly(FIBULA)); TAL_M = arr(mask_poly(TALUS))
SOFT_M = arr(mask_poly(SOFT).filter(ImageFilter.GaussianBlur(6)))
_yy, _xx = np.mgrid[0:AH, 0:AW].astype(np.float32)

def fract_mask():
    big = Image.new('L', (AW * SS, AH * SS)); d = ImageDraw.Draw(big)
    d.line([(B(p)[0] * SS, B(p)[1] * SS) for p in FRACT], fill=255, width=6 * SS, joint='curve')
    return arr(big.resize((AW, AH), Image.LANCZOS))
FRACT_M = fract_mask()

def plate_mask():
    big = Image.new('L', (AW * SS, AH * SS)); d = ImageDraw.Draw(big)
    pts = [(B(p)[0] * SS, B(p)[1] * SS) for p in PLATE]
    d.line(pts, fill=255, width=24 * SS, joint='curve')
    for p_ in (pts[0], pts[-1]): d.ellipse((p_[0] - 12 * SS, p_[1] - 12 * SS, p_[0] + 12 * SS, p_[1] + 12 * SS), fill=255)
    return big.resize((AW, AH), Image.LANCZOS)
def screws_mask():
    big = Image.new('L', (AW * SS, AH * SS)); d = ImageDraw.Draw(big)
    for y in SCREWS:
        x_end = 196 if y < 560 else 190
        (x0, y0), (x1, y1) = B((plate_x(y), y - 6)), B((x_end, y + 6))
        d.rectangle((x0 * SS, y0 * SS, x1 * SS, y1 * SS), fill=255)
        for k in range(int(plate_x(y) + 16), int(x_end), 12):         # thread teeth
            (tx, ty) = B((k, y))
            d.polygon([(tx * SS, (ty - 9) * SS), ((tx + 6) * SS, (ty - 6) * SS), ((tx + 6) * SS, (ty + 6) * SS), (tx * SS, (ty + 9) * SS)], fill=255)
    return big.resize((AW, AH), Image.LANCZOS)

def build_ankle(fixed=True):
    lay = Image.new('RGBA', (AW, AH))
    fade = np.clip((_yy - 10) / 160, 0, 1)
    lay.alpha_composite(volume(img(SOFT_M * fade * np.clip((AH - 6 - _yy) / 110, 0, 1)), (72, 104, 148), 0.55, r=40, relief=0.9))
    fib = FIB_M * fade * (1 - 0.9 * FRACT_M)
    lay.alpha_composite(bone_xray(img(fib), XRAY, alpha=0.97, seed=7, cortex=8))
    lay.alpha_composite(bone_xray(img(TIB_M * fade), XRAY, alpha=0.97, seed=11, cortex=11))
    lay.alpha_composite(bone_xray(img(TAL_M), XRAY, alpha=0.95, seed=5, cortex=9))
    if fixed:
        sm = screws_mask()
        lay.alpha_composite(drop_shadow(volume(sm, METAL, 1.0, r=3, relief=0.7), dx=2, dy=3, blur=3, opacity=0.5))
        lay.alpha_composite(drop_shadow(volume(plate_mask(), METAL, 1.0, r=6, relief=0.9), dx=3, dy=5, blur=5, opacity=0.6))
        d = ImageDraw.Draw(lay)
        for y in SCREWS:                                            # screw heads in the plate holes
            cx, cy = B((plate_x(y), y))
            d.ellipse((cx - 9, cy - 9, cx + 9, cy + 9), fill=(150, 166, 190, 255))
            d.line([(cx - 5, cy), (cx + 5, cy)], fill=(80, 96, 120, 255), width=3)
    return drop_shadow(lay, dx=8, dy=14, blur=12, opacity=0.45)

_ab = {}
def ankle(s, fixed=True):
    k = (round(s, 3), fixed)
    if ('b', fixed) not in _ab: _ab[('b', fixed)] = build_ankle(fixed)
    if k not in _ab:
        _ab[k] = _ab[('b', fixed)].resize((int(AW * s), int(AH * s)), Image.LANCZOS)
        if len(_ab) > 40:
            keep = {kk: v for kk, v in _ab.items() if kk[0] == 'b'}; _ab.clear(); _ab.update(keep)
    return _ab[k]

def ap(cx, cy, s, q):
    c = B(q); return cx - AW * s / 2 + c[0] * s, cy - AH * s / 2 + c[1] * s

# ------------------------------------------------------------------ week timeline (0-8 weeks)
def week_axis(main, x0, x1, y, a, upto=8):
    d = ImageDraw.Draw(main); px = (x1 - x0) / 8
    d.line([(x0, y), (x1, y)], fill=SUB + (int(200 * a),), width=3)
    for w in range(0, upto + 1):
        x = x0 + w * px
        d.line([(x, y - 10), (x, y + 10)], fill=SUB + (int(200 * a),), width=3)
        if w % 2 == 0: label(main, str(w), x, y + 36, a, SUB, 30, 'MontXB', 0)
    label(main, 'weeks after surgery', (x0 + x1) / 2, y + 84, a, SUB, 28, 'MontXB', 0)

TL = Timeline(50.0, [(9.8, 1.6), (17.6, 1.4), (24.6, 1.8), (31.6, 1.8), (38.4, 1.6), (44.6, 1.0), (49.0, 0.9)])

# ------------------------------------------------------------------ scenes
def s1(t, main, glow, fx):                                     # HOOK / cover
    a = win(t, 0, 3.4, 0.0, 0.4)
    if a <= 0: return
    put(main, pill('ORTHO NUMBERS  #13', 'MontXB', 34, NAVY, SKY + (255,), h=70), W / 2, 410, a * eo(prog(t, 0.0, 0.3)))
    q = eo(prog(t, 0.0, 0.25))
    put(main, fit('After ankle ORIF, weight-bear at', 'MontXB', 46, ICE, 900), W / 2, 500, a * q)
    p = R.eback(prog(t, 0.05, 0.5))
    k1 = fit('2 WEEKS', 'MontBlack', 136, WHITE, 880)
    put(glow, k1, W / 2, 625, a * 0.25 * clamp(p), clamp(p, 0, 1.2)); put(main, k1, W / 2, 625, a * clamp(p), clamp(p, 0, 1.2))
    p2 = R.eback(prog(t, 0.2, 0.65))
    k2 = fit('OR 6?', 'MontBlack', 136, SKY, 880)
    put(glow, k2, W / 2, 765, a * 0.25 * clamp(p2), clamp(p2, 0, 1.2)); put(main, k2, W / 2, 765, a * clamp(p2), clamp(p2, 0, 1.2))
    fx['flash'] += 0.2 * math.exp(-((t - 0.45) / 0.08) ** 2)
    q = eo(prog(t, 0.5, 1.0))
    put(main, pill('WAX RCT  ·  561 PATIENTS', 'MontBlack', 32, NAVY, SKY + (255,), h=72), W / 2, 890 + 20 * (1 - q), a * q)
    hq = eo(prog(t, 0.0, 0.3)); s = 0.44
    put(main, ankle(s), 300, 1250 + 14 * (1 - hq), a * hq)
    # weight arrow pressing down at the side
    aq = eo(prog(t, 0.3, 0.9))
    down_arrow(main, glow, 690, 1050, 1050 + 220 * aq, GOOD, a * aq)
    label(main, 'LOAD IT?', 720, 1340, a * eo(prog(t, 0.5, 0.9)), WHITE, 40, 'MontBlack', 1)
    label(main, 'unstable fracture, fixed', 720, 1395, a * eo(prog(t, 0.6, 1.0)), SUB, 28, 'MontXB', 0)

def s2(t, main, glow, fx):                                     # the trial: two strategies on a week timeline
    a = win(t, 3.3, 11.4, 0.35, 0.4)
    if a <= 0: return
    p = eo(prog(t, 3.4, 3.9))
    put(main, fit('THE WAX TRIAL', 'MontBlack', 80, WHITE, 880, track=2), XC, 250, a * p, 1, 10 * (1 - p))
    label(main, '561 adults  ·  23 UK hospitals  ·  Lancet 2024', XC, 325, a * eo(prog(t, 3.6, 4.1)), SKY, 34, 'MontXB', 0)
    q = eo(prog(t, 3.8, 4.3))
    if q > 0:
        put(main, card(880, 160, outline=SKY + (140,)), XC, 470 + 20 * (1 - q), a * q)
        label(main, 'UNSTABLE ANKLE FRACTURE, OPERATED', XC, 440 + 20 * (1 - q), a * q, WHITE, 36, 'MontBlack', 0)
        label(main, 'randomised: early vs delayed weight-bearing', XC, 500 + 20 * (1 - q), a * q, ICE, 32, 'MontXB', 0)
    X0, X1 = 140, 900; px = (X1 - X0) / 8
    ax = eo(prog(t, 4.4, 4.9))
    week_axis(main, X0, X1, 1130, a * ax)
    rows = [(4.8, 'EARLY  ·  n = 281', 2, GOOD, 'walk as pain allows from week 2'),
            (6.2, 'DELAYED  ·  n = 280', 6, WARN, 'no weight-bearing until week 6')]
    for i, (t0, head, wk, col, sub) in enumerate(rows):
        qq = eo(prog(t, t0, t0 + 0.45))
        if qq <= 0: continue
        y = 700 + i * 200
        im = tl(head, 'MontBlack', 40, col); put(main, im, X0 + im.width / 2 - 20, y - 56, a * qq)
        g = eio(prog(t, t0 + 0.3, t0 + 1.4)); xe = X0 + 8 * px * g
        bar(main, glow, X0, y - 20, min(xe, X0 + wk * px), y + 28, (92, 112, 140), a * qq, r=12)
        if xe > X0 + wk * px: bar(main, glow, X0 + wk * px, y - 20, xe, y + 28, col, a * qq, r=12)
        if g > 0.5:
            d = ImageDraw.Draw(main); xm = X0 + wk * px
            d.line([(xm, y - 34), (xm, y + 42)], fill=WHITE + (int(230 * a * qq),), width=5)
        im = fit(sub, 'MontXB', 32, ICE, 800); put(main, im, X0 + im.width / 2 - 20, y + 74, a * eo(prog(t, t0 + 1.0, t0 + 1.4)))
    q = eo(prog(t, 7.8, 8.3))
    if q > 0:
        y = 1400 + 20 * (1 - q)
        put(main, card(880, 230, outline=SKY + (150,)), XC, y, a * q)
        put(main, fit('PRIMARY: OMAS AT 4 MONTHS', 'MontBlack', 50, WHITE, 820), XC, y - 50, a * q)
        label(main, 'Olerud-Molander Ankle Score  ·  margin -6 points', XC, y + 30, a * eo(prog(t, 8.2, 8.7)), ICE, 30, 'MontXB', 0)
    label(main, 'Bretherton et al.  ·  Lancet 2024 (WAX)', XC, 1660, a * eo(prog(t, 4.0, 4.5)), SUB, 28, 'MontXB', 0)

def s3(t, main, glow, fx):                                     # centrepiece: the fixed ankle, loaded at week 2
    a = win(t, 11.2, 18.4, 0.35, 0.4)
    if a <= 0: return
    p = R.eback(prog(t, 11.3, 11.8))
    put(main, tl('WHAT IS LOADED', 'MontBlack', 74, WHITE, track=2), XC, 250, a * clamp(p), clamp(p, 0, 1.2))
    label(main, 'right ankle AP (mortise), after ORIF', XC, 325, a * eo(prog(t, 11.5, 12.0)), SKY, 32, 'MontXB', 0)
    cx, cy, s = 470, 880, 0.92
    q = eo(prog(t, 11.5, 12.2))
    fixed_q = eo(prog(t, 12.6, 13.2))
    put(main, ankle(s, False), cx, cy + 20 * (1 - q), a * q * (1 - fixed_q))
    put(main, ankle(s, True), cx, cy + 20 * (1 - q), a * q * fixed_q)
    fq = eo(prog(t, 12.0, 12.5))
    if fq > 0:                                                 # highlight the fracture line
        gd = ImageDraw.Draw(glow)
        gd.line([ap(cx, cy, s, p_) for p_ in FRACT], fill=WARN + (int(200 * a * fq * (1 - 0.6 * fixed_q)),), width=18)
    pointer(main, a * eo(prog(t, 12.2, 12.7)), ap(cx, cy, s, (168, 566)), 150, 1060, 'WEBER B', WARN, 32)
    pointer(main, a * eo(prog(t, 13.2, 13.7)), ap(cx, cy, s, (121, 690)), 210, 1340, 'LATERAL PLATE', ICE, 32)
    pointer(main, a * eo(prog(t, 13.6, 14.1)), ap(cx, cy, s, (172, 300)), 150, 560, 'FIBULA', ICE, 32)
    pointer(main, a * eo(prog(t, 14.0, 14.5)), ap(cx, cy, s, (360, 300)), 820, 470, 'TIBIA', ICE, 32)
    pointer(main, a * eo(prog(t, 14.4, 14.9)), ap(cx, cy, s, (320, 740)), 830, 1320, 'TALUS', ICE, 32)
    pointer(main, a * eo(prog(t, 14.8, 15.3)), ap(cx, cy, s, (470, 700)), 850, 1180, 'MED MALL', ICE, 32)
    lq = eo(prog(t, 15.4, 16.0))
    if lq > 0:                                                  # load through the plafond onto the talus
        pul = 0.5 + 0.5 * math.sin(t * 5)
        for k, xo in enumerate((270, 330, 390)):
            x, ytop = ap(cx, cy, s, (xo, 470)); _, ybot = ap(cx, cy, s, (xo, 600))
            down_arrow(main, glow, x, ytop - 10 * pul, ybot - 10 * pul, GOOD, a * lq, w=18)
    q = eo(prog(t, 15.8, 16.3))
    if q > 0:
        y = 1500 + 20 * (1 - q)
        put(main, card(880, 210, outline=GOOD + (170,)), XC, y, a * q)
        put(main, fit('EARLY: WEIGHT-BEAR FROM WEEK 2', 'MontBlack', 50, GOOD, 820), XC, y - 40, a * q)
        label(main, 'as pain allows, in the WAX protocol', XC, y + 40, a * q, ICE, 32, 'MontXB', 0)

def s4(t, main, glow, fx):                                     # the result: OMAS bars + CI against the margin
    a = win(t, 18.2, 25.8, 0.35, 0.4)
    if a <= 0: return
    p = R.eback(prog(t, 18.3, 18.8))
    put(main, tl('THE RESULT', 'MontBlack', 84, WHITE, track=2), XC, 250, a * clamp(p), clamp(p, 0, 1.2))
    label(main, 'ankle function (OMAS) at 4 months', XC, 325, a * eo(prog(t, 18.5, 19.0)), SKY, 34, 'MontXB', 0)
    BX0, BW = 350, 520
    for i, (name, val, col, t0) in enumerate([('EARLY', 65.9, GOOD, 18.8), ('DELAYED', 61.2, WARN, 19.3)]):
        qq = eo(prog(t, t0, t0 + 0.4))
        if qq <= 0: continue
        y = 480 + i * 150
        im = tl(name, 'MontBlack', 40, col); put(main, im, 110 + im.width / 2, y, a * qq)
        g = eio(prog(t, t0 + 0.2, t0 + 1.2))
        bar(main, glow, BX0, y - 40, BX0 + BW * (val / 75) * g, y + 40, col, a * qq)
        if g > 0.3: label(main, f'{val * clamp(g * 1.2):.1f}', BX0 + BW * (val / 75) * g - 70, y, a * qq, NAVY, 40, 'MontBlack', 0)
    # forest plot: difference + 95% CI vs the -6 non-inferiority margin
    q = eo(prog(t, 20.6, 21.1))
    if q > 0:
        y = 1060
        put(main, card(880, 460, outline=SKY + (150,)), XC, y, a * q)
        label(main, 'EARLY MINUS DELAYED (OMAS POINTS)', XC, y - 180, a * q, WHITE, 32, 'MontBlack', 0)
        F0, F1, V0, V1 = 120, 900, -8, 10
        fx_ = lambda v: F0 + (v - V0) / (V1 - V0) * (F1 - F0)
        d = ImageDraw.Draw(main); ya = y + 50
        d.line([(F0, ya), (F1, ya)], fill=SUB + (int(220 * a * q),), width=3)
        for v in (-6, 0, 5, 10):
            d.line([(fx_(v), ya - 10), (fx_(v), ya + 10)], fill=SUB + (int(220 * a * q),), width=3)
            label(main, str(v), fx_(v), ya + 40, a * q, SUB, 30, 'MontXB', 0)
        mq = eo(prog(t, 21.2, 21.6))
        for yy in range(int(y - 120), int(ya), 22):             # dashed margin and zero lines
            d.line([(fx_(-6), yy), (fx_(-6), yy + 12)], fill=WARN + (int(230 * a * mq),), width=4)
            d.line([(fx_(0), yy), (fx_(0), yy + 12)], fill=ICE + (int(170 * a * mq),), width=3)
        label(main, 'MARGIN', fx_(-6) + 6, y - 140, a * mq, WARN, 28, 'MontBlack', 1)
        label(main, 'NO DIFF', fx_(0), y - 140, a * mq, ICE, 28, 'MontBlack', 1)
        cq = eio(prog(t, 21.8, 22.8)); yc = y - 30
        if cq > 0:
            lo, hi, pt = 0.58, 8.37, 4.47
            xl, xh = fx_(pt) - (fx_(pt) - fx_(lo)) * cq, fx_(pt) + (fx_(hi) - fx_(pt)) * cq
            d.line([(xl, yc), (xh, yc)], fill=GOOD + (int(255 * a),), width=8)
            for xx in (xl, xh): d.line([(xx, yc - 18), (xx, yc + 18)], fill=GOOD + (int(255 * a),), width=6)
            d.ellipse((fx_(pt) - 18, yc - 18, fx_(pt) + 18, yc + 18), fill=GOOD + (int(255 * a),))
            ImageDraw.Draw(glow).line([(xl, yc), (xh, yc)], fill=GOOD + (int(120 * a),), width=20)
        label(main, '+4.47  (95% CI 0.58 to 8.37)', XC, y + 165, a * eo(prog(t, 22.6, 23.0)), GOOD, 38, 'MontBlack', 0)
    q = eo(prog(t, 23.2, 23.7))
    if q > 0:
        put(main, fit('NON-INFERIOR, SLIGHTLY BETTER', 'MontBlack', 46, WHITE, 860), XC, 1380 + 20 * (1 - q), a * q)
        label(main, 'superiority test (ITT): +4.42, p = 0.026', XC, 1450 + 20 * (1 - q), a * eo(prog(t, 23.6, 24.0)), ICE, 32, 'MontXB', 0)
    label(main, 'Bretherton et al.  ·  Lancet 2024 (WAX)', XC, 1660, a * eo(prog(t, 18.8, 19.2)), SUB, 28, 'MontXB', 0)

def s5(t, main, glow, fx):                                     # safety + cost
    a = win(t, 25.6, 32.8, 0.35, 0.4)
    if a <= 0: return
    p = R.eback(prog(t, 25.7, 26.2))
    put(main, tl('IS IT SAFE?', 'MontBlack', 84, WHITE, track=2), XC, 250, a * clamp(p), clamp(p, 0, 1.2))
    label(main, 'one or more complications', XC, 325, a * eo(prog(t, 25.9, 26.4)), SKY, 34, 'MontXB', 0)
    for i, (name, n, pc, col, t0) in enumerate([('EARLY', 46, 16, GOOD, 26.2), ('DELAYED', 39, 14, WARN, 26.6)]):
        qq = eo(prog(t, t0, t0 + 0.4))
        if qq <= 0: continue
        y = 470 + i * 140
        im = tl(name, 'MontBlack', 40, col); put(main, im, 110 + im.width / 2, y, a * qq)
        g = eio(prog(t, t0 + 0.2, t0 + 1.1))
        bar(main, glow, 350, y - 36, 350 + 22 * pc * g, y + 36, col, a * qq)
        if g > 0.6:
            im = tl(f'{n}  ({pc}%)', 'MontBlack', 40, WHITE); put(main, im, 350 + 22 * pc + 30 + im.width / 2, y, a * qq)
    q = eo(prog(t, 27.6, 28.1))
    if q > 0:
        y = 860 + 20 * (1 - q)
        put(main, card(880, 200, outline=SKY + (150,)), XC, y, a * q)
        put(main, fit('OR 1.18  (0.80 to 1.75)  ·  p = 0.40', 'MontBlack', 44, WHITE, 820), XC, y - 34, a * q)
        label(main, 'no significant difference in complications', XC, y + 44, a * q, ICE, 32, 'MontXB', 0)
    q = eo(prog(t, 28.8, 29.3))
    if q > 0:
        y = 1110 + 20 * (1 - q)
        put(main, card(880, 200, outline=GOOD + (150,)), XC, y, a * q)
        put(main, fit('COST: £725 vs £785', 'MontBlack', 52, GOOD, 820), XC, y - 34, a * q)
        put(main, fit('mean NHS + social care  ·  difference not significant', 'MontXB', 32, ICE, 820), XC, y + 44, a * q)
    q = eo(prog(t, 30.0, 30.5))
    if q > 0:
        y = 1380 + 20 * (1 - q)
        put(main, card(880, 230, outline=SKY + (120,)), XC, y, a * q)
        label(main, 'META-ANALYSIS, 25 ARTICLES', XC, y - 60, a * q, SKY, 34, 'MontBlack', 1)
        put(main, fit('early vs late WB complications: RR 1.26', 'MontXB', 34, WHITE, 820), XC, y + 4, a * q)
        label(main, '95% CI 0.56 to 2.85  ·  no difference', XC, y + 60, a * q, ICE, 30, 'MontXB', 0)
    label(main, 'WAX, Lancet 2024  ·  Smeeing et al. PLoS One 2015', XC, 1620, a * eo(prog(t, 26.2, 26.6)), SUB, 28, 'MontXB', 0)

TIPS = [('Weight-bear from week 2', 'AS PAIN ALLOWS, AFTER ACUTE ORIF', 'WAX RCT  ·  Lancet 2024'),
        ('Check who was excluded', 'HINDFOOT NAIL, NO PROTECTIVE SENSATION', 'eg peripheral neuropathy  ·  WAX criteria'),
        ('Get the ankle moving', 'EXERCISES: BACK TO WORK ~21 DAYS SOONER', 'vs immobilisation  ·  Smeeing et al. 2015')]
def s6(t, main, glow, fx):
    a = win(t, 32.6, 39.6, 0.4, 0.4)
    if a <= 0: return
    label(main, 'TIPS  &  TRICKS', XC, 300, a * eo(prog(t, 32.7, 33.2)), SKY, 56, 'MontBlack', 6)
    for i, (h_, sub, ref) in enumerate(TIPS):
        t0 = 33.1 + 1.6 * i; q = eo(prog(t, t0, t0 + 0.5))
        if q <= 0: continue
        y = 580 + i * 340 + 30 * (1 - q)
        put(main, card(880, 290), XC, y, a * q)
        nm = tl(f'0{i + 1}', 'MontBlack', 60, SKY); put(main, nm, 915 - nm.width / 2 + 10, y - 60, a * q)
        lab = fit(h_, 'MontBlack', 42, WHITE, 680); put(main, lab, 110 + lab.width / 2, y - 60, a * q)
        lab = fit(sub, 'MontXB', 32, ICE, 800, track=0); put(main, lab, 110 + lab.width / 2, y + 18, a * q)
        lab = fit(ref, 'MontXB', 30, SKY, 800, track=0); put(main, lab, 110 + lab.width / 2, y + 82, a * q)

def s7(t, main, glow, fx):                                     # takeaway + references
    a = win(t, 39.4, 50.0, 0.4, 0.45)
    if a <= 0: return
    label(main, 'REMEMBER', XC, 330, a * eo(prog(t, 39.5, 40.0)), SKY, 48, 'MontBlack', 14)
    p = R.eback(prog(t, 39.7, 40.3))
    big = fit('2 WEEKS', 'MontBlack', 160, WHITE, 880)
    put(glow, big, XC, 470, a * 0.35 * clamp(p), clamp(p, 0, 1.2)); put(main, big, XC, 470, a * clamp(p), clamp(p, 0, 1.2))
    label(main, 'not 6: non-inferior, slightly better function', XC, 600, a * eo(prog(t, 40.6, 41.1)), GOOD, 38, 'MontBlack', 0)
    label(main, 'complications similar: 16% vs 14%', XC, 670, a * eo(prog(t, 41.6, 42.1)), ICE, 34, 'MontXB', 0)
    label(main, 'pragmatic, unblinded RCT  ·  OMAS at 4 months', XC, 728, a * eo(prog(t, 42.4, 42.9)), SUB, 28, 'MontXB', 0)
    q = eo(prog(t, 43.4, 44.0))
    refs = ['Bretherton CP, et al. Lancet 2024;403:2787–97', 'Smeeing DPJ, et al. PLoS One 2015;10:e0118320']
    put(main, card(880, 220, fill=(24, 44, 70, 160), outline=SKY + (80,)), XC, 890, a * q)
    for i, r_ in enumerate(refs):
        put(main, fit(r_, 'MontXB', 30, ICE, 820), XC, 845 + i * 90, a * q)
    label(main, 'Save it  ·  Share it with a colleague', XC, 1160, a * eo(prog(t, 45.0, 45.6)), WHITE, 38, 'MontXB', 1)

SCENES = [s1, s2, s3, s4, s5, s6, s7]
if __name__ == '__main__':
    main_cli(TL, SCENES, hook_end=2.8, resume=3.4)
