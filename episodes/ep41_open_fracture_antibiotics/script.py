"""Orthojets EP41 - ORTHO NUMBERS #9 - Open fracture: antibiotics within 1 hour?
Sources (verified on PubMed abstracts / metadata, 2026-12-05; PubMed is the only verification source):
  Lack WD, Karunakar MA, Angerame MR, et al. Type III open tibia fractures: immediate antibiotic prophylaxis minimizes
    infection. J Orthop Trauma 2015;29(1):1-6. PMID 25526095, doi 10.1097/BOT.0000000000000262.
    Retrospective prognostic study, level 1 trauma centre, 137 patients with type III open tibia fractures.
    Outcome: deep infection within 90 days. Time to surgical debridement NOT associated with infection (univariate).
    Multivariate: wound coverage beyond 5 days OR 7.39 (95% CI 2.33-23.45, P<0.001); antibiotics beyond 66 minutes
    (time from injury) OR 3.78 (95% CI 1.16-12.31, P=0.03). Infection: immediate antibiotics + early coverage 1 of 36
    (2.8%); delay in either 6 of 59 (10.2%); delay in both 17 of 42 (40.5%). Authors: prehospital antibiotics may
    substantially improve outcomes for severe open fractures.
  Gosselin RA, Roberts I, Gillespie WJ. Antibiotics for preventing infection in open limb fractures. Cochrane Database
    Syst Rev 2004;(1):CD003764. PMID 14974035, doi 10.1002/14651858.CD003764.pub2. 7 studies, 913 participants:
    antibiotics vs none/placebo, early infection RR 0.41 (95% CI 0.27-0.63), ARR 0.08, NNT 13 (8-25).
  Weber D, Dulai SK, Bergman J, et al. J Orthop Trauma 2014;28(11):613-9. PMID 25050748,
    doi 10.1097/BOT.0000000000000197. Prospective, 3 Canadian level 1 centres, 736 subjects: no association between
    infection and time to surgery (OR 0.97) or antibiotics (OR 1.0); grade 3B/3C OR 12.87 vs grade 1.
  Okhuereigbe D, Raffetto M, Li V, et al. J Orthop Trauma 2025. PMID 40237478, doi 10.1097/BOT.0000000000002996.
    191 GA type III open tibias: median arrival-to-antibiotic 44 min; 1-hour threshold aOR 1.02 (0.39-2.68), 3 h aOR 1.08;
    90-day deep SSI 10.5%.
  Siebler J, Ogden B, Deans C, et al. J Am Acad Orthop Surg 2020;28(1):e34-e40. PMID 30998566,
    doi 10.5435/JAAOS-D-18-00528. ED protocol: antibiotics within 1 h of admission 34% -> 84%; mean 97 -> 46 min.
  Diagram: schematic AP view of a RIGHT lower leg (patient facing the viewer, so the fibula / lateral side is on the
  viewer's LEFT, the subcutaneous medial tibia on the viewer's right). Displaced tibial shaft fracture with the proximal
  fragment's spike through a medial skin wound (open fracture) and a fibular shaft fracture at a similar level.
"""
import os, sys, math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageChops
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'kit'))
from ep_common import *

TL = Timeline(49.0, [(8.0, 1.6), (14.6, 1.2), (17.2, 1.2), (23.8, 1.4), (29.6, 1.6), (35.8, 1.6), (41.8, 1.6),
                     (47.0, 1.0)])

# ------------------------------------------------------------------ diagram: right lower leg, AP (canvas DW x DH)
DW, DH = 760, 1060
XRAY = (170, 210, 242)
SS = 2

def catmull(pts, n=10):
    P = pts + pts[:3]
    out = []
    for i in range(len(pts)):
        p0, p1, p2, p3 = pts[i - 1], P[i], P[i + 1], P[i + 2]
        for k in range(n):
            t = k / n; t2, t3 = t * t, t ** 3
            out.append(tuple(0.5 * (2 * p1[j] + (-p0[j] + p2[j]) * t + (2 * p0[j] - 5 * p1[j] + 4 * p2[j] - p3[j]) * t2 +
                                    (-p0[j] + 3 * p1[j] - 3 * p2[j] + p3[j]) * t3) for j in range(2)))
    return out

def rot(pts, c, deg):
    th = math.radians(deg); co, si = math.cos(th), math.sin(th)
    return [(c[0] + (x - c[0]) * co - (y - c[1]) * si, c[1] + (x - c[0]) * si + (y - c[1]) * co) for x, y in pts]

# proximal tibial fragment, tilted so its oblique distal spike exits through the medial skin (viewer's right)
_TIB_P0 = [(300, -40), (540, -40), (532, 60), (498, 180), (484, 300), (482, 420), (490, 500), (500, 540), (470, 520),
           (430, 490), (392, 452), (380, 300), (372, 180), (338, 60)]
PIVOT = (420, -40)
TIB_PROX = rot(_TIB_P0, PIVOT, -11)
TIP = rot([(500, 540)], PIVOT, -11)[0]
# distal tibial fragment, displaced laterally, down to the medial malleolus
TIB_DIST = [(330, 556), (372, 562), (420, 586), (438, 630), (440, 760), (446, 880), (466, 960), (500, 1010), (510, 1100),
            (290, 1100), (300, 1010), (318, 940), (330, 820), (328, 680)]
FIB_PROX = [(168, -40), (252, -40), (246, 40), (230, 120), (226, 300), (226, 524), (194, 560), (194, 300), (192, 120),
            (176, 40)]
FIB_DIST = [(180, 590), (214, 552), (218, 600), (222, 760), (232, 900), (252, 1000), (266, 1100), (196, 1100), (196, 1000),
            (192, 900), (190, 760)]
SKIN = [(80, -40), (640, -40), (622, 120), (600, 300), (566, 460), (546, 620), (530, 800), (522, 960), (520, 1100),
        (150, 1100), (150, 960), (136, 800), (110, 620), (86, 460), (74, 300), (72, 120)]
WOUND = (572, 500)

def poly_mask(pts, smooth=True):
    big = Image.new('L', (DW * SS, DH * SS)); d = ImageDraw.Draw(big)
    pp = catmull(pts, 8) if smooth else pts
    d.polygon([(x * SS, y * SS) for x, y in pp], fill=255)
    return big.resize((DW, DH), Image.LANCZOS)

_yy = np.arange(DH, dtype=np.float32)[:, None] * np.ones((1, DW), np.float32)
_FADE = np.clip((_yy - 10) / 200.0, 0, 1) * np.clip((DH - 20 - _yy) / 140.0, 0, 1)
def faded(m):
    return Image.fromarray((np.asarray(m, np.float32) * _FADE).astype(np.uint8))

def build():
    skin_m = faded(poly_mask(SKIN))
    # wound notch: a gap in the skin around the bone spike
    wd = Image.new('L', (DW * SS, DH * SS)); ImageDraw.Draw(wd).ellipse(
        ((WOUND[0] - 34) * SS, (WOUND[1] - 46) * SS, (WOUND[0] + 34) * SS, (WOUND[1] + 46) * SS), fill=255)
    wd = wd.resize((DW, DH), Image.LANCZOS).filter(ImageFilter.GaussianBlur(3))
    skin_m = ImageChops.subtract(skin_m, wd)
    soft = volume(skin_m, (84, 124, 170), alpha=0.75, r=20, relief=0.6)
    bones = Image.new('RGBA', (DW, DH))
    for i, (p, sm) in enumerate([(TIB_PROX, False), (TIB_DIST, False), (FIB_PROX, False), (FIB_DIST, False)]):
        m = faded(poly_mask(p, sm).filter(ImageFilter.GaussianBlur(0.8)))
        bones.alpha_composite(bone_xray(m, XRAY, alpha=0.96, seed=11 + i))
    lay = Image.new('RGBA', (DW, DH)); lay.alpha_composite(soft)
    # raw tissue at the wound (dark red rim)
    wl = Image.new('RGBA', (DW * SS, DH * SS)); d = ImageDraw.Draw(wl)
    d.ellipse(((WOUND[0] - 36) * SS, (WOUND[1] - 48) * SS, (WOUND[0] + 36) * SS, (WOUND[1] + 48) * SS),
              fill=(120, 40, 50, 200), outline=(200, 80, 80, 230), width=6 * SS)
    lay.alpha_composite(wl.resize((DW, DH), Image.LANCZOS))
    lay.alpha_composite(bones)
    pad = 40
    big = Image.new('RGBA', (DW + 2 * pad, DH + 2 * pad)); big.alpha_composite(lay, (pad, pad))
    big = drop_shadow(big, dx=10, dy=16, blur=14, opacity=0.55)
    return big.crop((pad, pad, pad + DW, pad + DH))

LEG = build()

_dc = {}
def diagram(s):
    k = round(s, 3)
    if k not in _dc:
        _dc[k] = LEG.resize((int(DW * s), int(DH * s)), Image.LANCZOS) if abs(s - 1) > 1e-3 else LEG
    return _dc[k]

def dp(q, cx, cy, s): return cx - DW * s / 2 + q[0] * s, cy - DH * s / 2 + q[1] * s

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
    main.alpha_composite(lay); put(main, lab, lx, ly, a)

def zone(main, glow, c, rx, ry, t, a, col):
    if a <= 0: return
    k = 1 + 0.05 * math.sin(t * 4)
    lay = aa_image(W, H); d = ImageDraw.Draw(lay)
    d.ellipse((c[0] - rx * k, c[1] - ry * k, c[0] + rx * k, c[1] + ry * k), fill=col + (int(60 * a),))
    n = 30
    for i in range(0, n, 2):
        a0, a1 = 360 * i / n, 360 * (i + 1) / n
        d.arc((c[0] - rx * k, c[1] - ry * k, c[0] + rx * k, c[1] + ry * k), a0, a1, fill=col + (int(240 * a),), width=5)
    main.alpha_composite(lay)
    ImageDraw.Draw(glow).ellipse((c[0] - rx, c[1] - ry, c[0] + rx, c[1] + ry), fill=col + (int(60 * a),))

def clock(main, glow, cx, cy, r, mins, a, warn_after=66, show_mark=True):
    """a stopwatch dial: 0-90 min around the ring, sweep to `mins`, coral after 66 min"""
    if a <= 0: return
    lay = aa_image(W, H); d = ImageDraw.Draw(lay); g = ImageDraw.Draw(glow)
    d.ellipse((cx - r - 16, cy - r - 16, cx + r + 16, cy + r + 16), fill=(24, 44, 70, int(220 * a)), outline=SKY + (int(160 * a),), width=4)
    d.arc((cx - r, cy - r, cx + r, cy + r), 0, 360, fill=(60, 90, 125, int(230 * a)), width=18)
    full = 90.0
    m1 = min(mins, warn_after)
    if m1 > 0:
        d.arc((cx - r, cy - r, cx + r, cy + r), -90, -90 + 360 * m1 / full, fill=GOOD + (int(255 * a),), width=18)
    if mins > warn_after:
        d.arc((cx - r, cy - r, cx + r, cy + r), -90 + 360 * warn_after / full, -90 + 360 * mins / full, fill=WARN + (int(255 * a),), width=18)
        g.ellipse((cx - r, cy - r, cx + r, cy + r), outline=WARN + (int(90 * a),), width=30)
    if show_mark:
        ang = math.radians(-90 + 360 * warn_after / full)
        p0 = (cx + (r - 26) * math.cos(ang), cy + (r - 26) * math.sin(ang))
        p1 = (cx + (r + 26) * math.cos(ang), cy + (r + 26) * math.sin(ang))
        d.line([p0, p1], fill=WHITE + (int(255 * a),), width=6)
    ang = math.radians(-90 + 360 * mins / full)
    d.line([(cx, cy), (cx + (r - 34) * math.cos(ang), cy + (r - 34) * math.sin(ang))], fill=WHITE + (int(255 * a),), width=6)
    d.ellipse((cx - 10, cy - 10, cx + 10, cy + 10), fill=WHITE + (int(255 * a),))
    d.rounded_rectangle((cx - 22, cy - r - 44, cx + 22, cy - r - 18), 6, fill=SKY + (int(255 * a),))
    main.alpha_composite(lay)
    col = WARN if mins > warn_after else WHITE
    nb = tl(f'{int(round(mins))} min', 'MontBlack', 34, col)
    put(main, nb, cx, cy + r * 0.42, a)

def gauge(main, glow, y, a, t0, t, name, v, col, note, txt=None):
    q = eo(prog(t, t0, t0 + 0.4))
    if q <= 0: return
    y = y + 20 * (1 - q)
    put(main, card(880, 230), XC, y, a * q)
    im = fit(name, 'MontBlack', 42, WHITE, 540); put(main, im, 120 + im.width / 2, y - 55, a * q)
    g_ = eio(prog(t, t0 + 0.2, t0 + 1.1))
    s = txt if (txt and g_ >= 1) else f'{v * g_:.1f}%'
    nb = tl(s, 'MontBlack', 70, col); put(main, nb, 905 - nb.width / 2, y - 55, a * q)
    d = ImageDraw.Draw(main)
    d.rounded_rectangle((120, y + 10, 910, y + 40), 15, fill=(60, 90, 125, int(200 * a * q)))
    d.rounded_rectangle((120, y + 10, 120 + max(30, 790 * v / 100 * g_), y + 40), 15, fill=col + (int(255 * a * q),))
    ImageDraw.Draw(glow).rounded_rectangle((120, y + 10, 120 + 790 * v / 100 * g_, y + 40), 15, fill=col + (int(60 * a * q),))
    im = fit(note, 'MontXB', 30, SUB, 790); put(main, im, 120 + im.width / 2, y + 82, a * q)

# ------------------------------------------------------------------ scenes
XC = 515
def s1(t, main, glow, fx):                                     # HOOK / cover
    a = win(t, 0, 3.4, 0.0, 0.4)
    if a <= 0: return
    put(main, pill('ORTHO NUMBERS  #9', 'MontXB', 34, NAVY, SKY + (255,), h=70), W / 2, 420, a * eo(prog(t, 0.0, 0.3)))
    q = eo(prog(t, 0.0, 0.25))
    put(main, fit('Open fracture: antibiotics', 'MontXB', 46, ICE, 860), W / 2, 520, a * q)
    p = R.eback(prog(t, 0.05, 0.5))
    k1 = fit('66 MIN', 'MontBlack', 170, WHITE, 860)
    put(glow, k1, W / 2, 670, a * 0.3 * clamp(p), clamp(p, 0, 1.2)); put(main, k1, W / 2, 670, a * clamp(p), clamp(p, 0, 1.2))
    fx['flash'] += 0.2 * math.exp(-((t - 0.45) / 0.08) ** 2)
    q = eo(prog(t, 0.4, 0.9))
    put(main, fit('after 66 min = 3.8x odds of deep infection', 'MontXB', 40, WARN, 860), W / 2, 820 + 20 * (1 - q), a * q)
    put(main, fit('type III open tibia  ·  J Orthop Trauma 2015', 'MontXB', 30, SUB, 860), W / 2, 885 + 20 * (1 - q), a * q)
    hq = eo(prog(t, 0.0, 0.35)); cx, cy, s = 400, 1360, 0.56
    put(main, diagram(s), cx, cy + 20 * (1 - hq), a * hq)
    P = lambda q_: dp(q_, cx, cy + 20 * (1 - hq), s)
    zone(main, glow, P(WOUND), 60 * s, 76 * s, t, a * eo(prog(t, 0.3, 0.7)), WARN)
    mins = 90 * eio(prog(t, 0.2, 1.6)) * 0.84
    clock(main, glow, 790, 1330, 110, mins, a * hq)

def s2(t, main, glow, fx):                                     # antibiotics work at all
    a = win(t, 3.3, 9.2, 0.35, 0.4)
    if a <= 0: return
    p = eo(prog(t, 3.4, 3.9))
    put(main, tl('DO ANTIBIOTICS HELP?', 'MontBlack', 58, WHITE, track=2), XC, 262, a * p, 1, 10 * (1 - p))
    label(main, 'open limb fractures  ·  7 trials  ·  913 patients', XC, 335, a * eo(prog(t, 3.6, 4.1)), SKY, 32, 'MontXB', 0)
    rows = [(3.9, 'RR 0.41', 'early infection', 'vs none or placebo', GOOD),
            (4.9, '8%', 'absolute risk reduction', '95% CI 4–12%', GOOD),
            (5.9, 'NNT 13', 'to prevent 1 infection', '95% CI 8–25', GOOD)]
    for i, (t0, num, l1, l2, col) in enumerate(rows):
        q = eo(prog(t, t0, t0 + 0.45))
        if q <= 0: continue
        y = 560 + i * 270 + 20 * (1 - q)
        put(main, card(880, 230, outline=col + (150,)), XC, y, a * q)
        pk = R.eback(prog(t, t0 + 0.1, t0 + 0.6))
        nb = fit(num, 'MontBlack', 72, col, 340); put(main, nb, 125 + nb.width / 2, y, a * q * clamp(pk), clamp(pk, 0, 1.2))
        x0 = 125 + max(nb.width, 150) + 34
        im = fit(l1, 'MontBlack', 40, WHITE, 905 - x0); put(main, im, x0 + im.width / 2, y - 30, a * q)
        im = fit(l2, 'MontXB', 30, SUB, 905 - x0); put(main, im, x0 + im.width / 2, y + 34, a * q)
    q = eo(prog(t, 6.9, 7.4))
    if q > 0:
        put(main, pill('YES. THE QUESTION IS WHEN.', 'MontBlack', 38, NAVY, SKY + (255,), h=74), XC, 1400 + 15 * (1 - q), a * q)
    label(main, 'Gosselin et al.  ·  Cochrane Review 2004', XC, 1520, a * eo(prog(t, 7.1, 7.6)), SUB, 28, 'MontXB', 0)

STEPS = [  # (start, head, sub, colour)
    (10.4, 'TYPE III OPEN TIBIA', '137 patients  ·  level 1 trauma centre', None),
    (12.4, 'THE CLOCK STARTS AT INJURY', 'time from injury to antibiotics', None),
    (14.6, 'ANTIBIOTICS AFTER 66 MIN', 'deep infection: odds ratio 3.78', WARN),
    (17.2, 'WOUND COVER AFTER 5 DAYS', 'deep infection: odds ratio 7.39', WARN),
    (20.0, 'TIME TO DEBRIDEMENT', 'not a predictor of infection here', GOOD),
    (22.2, 'BOTH CLOCKS MATTER', 'independent predictors  ·  multivariate', None),
]
CX, CY, S = 360, 880, 0.78
CLK = (800, 720)
def s3(t, main, glow, fx):                                     # centrepiece: the open tibia and the two clocks
    a = win(t, 9.0, 24.2, 0.35, 0.45)
    if a <= 0: return
    q = eo(prog(t, 9.1, 9.6))
    put(main, tl('THE 66-MINUTE STUDY', 'MontBlack', 58, WHITE, track=2), XC, 262, a * q, 1, 8 * (1 - q))
    label(main, 'Right leg  ·  AP view  ·  open tibia fracture', XC, 335, a * eo(prog(t, 9.3, 9.8)), SKY, 32, 'MontXB', 0)
    bp = eo(prog(t, 9.2, 10.1))
    cy = CY + 24 * (1 - bp)
    put(main, diagram(S), CX, cy, a * bp)
    P = lambda q_: dp(q_, CX, cy, S)
    la = a * eo(prog(t, 9.6, 10.0)) * (1 - eo(prog(t, 12.2, 12.5)))
    pointer(main, la, P((440, 330)), 760, 470, 'TIBIA', ICE, 31)
    pointer(main, la, P((212, 140)), 150, 430, 'FIBULA', ICE, 31)
    pointer(main, la, P(TIP), 800, 940, 'BONE OUT', ICE, 31)
    pointer(main, la, P((560, 528)), 800, 1060, 'WOUND', ICE, 31)
    cur = None
    for i, st in enumerate(STEPS):
        t1 = STEPS[i + 1][0] if i < len(STEPS) - 1 else 24.2
        if st[0] <= t < t1: cur = i
    def act(i): return a * eo(prog(t, STEPS[i][0], STEPS[i][0] + 0.4)) * (1.0 if cur == i else 0.45)
    # fracture zone + wound
    if cur is not None:
        zone(main, glow, P((420, 540)), 150 * S, 110 * S, t, act(0) if cur == 0 else 0, SKY)
    if cur is not None and cur >= 3:
        zone(main, glow, P(WOUND), 70 * S, 90 * S, t, act(3) if cur in (3, 5) else a * 0.35, WARN)
    # antibiotic stopwatch
    if t >= STEPS[1][0]:
        ca = a * eo(prog(t, STEPS[1][0], STEPS[1][0] + 0.4))
        mins = 88 * eio(prog(t, STEPS[1][0] + 0.3, STEPS[2][0] + 1.2))
        clock(main, glow, CLK[0], CLK[1], 105, mins, ca)
        label(main, 'ANTIBIOTICS', CLK[0], CLK[1] + 170, ca, SKY, 30, 'MontBlack', 2)
    if t >= STEPS[3][0]:
        qa = a * eo(prog(t, STEPS[3][0], STEPS[3][0] + 0.4))
        y = 1080
        put(main, card(300, 150, outline=WARN + (170,)), CLK[0], y, qa)
        label(main, '> 5 DAYS', CLK[0], y - 22, qa, WARN, 50, 'MontBlack', 0)
        label(main, 'WOUND COVER', CLK[0], y + 38, qa, SUB, 28, 'MontXB', 0)
    pa = a * eo(prog(t, 10.2, 10.6))
    if pa > 0:
        y = 1470
        put(main, card(880, 230, outline=SKY + (160,)), XC, y, pa)
        if cur is not None:
            t0, nm, sub, col = STEPS[cur]
            q = eo(prog(t, t0, t0 + 0.35))
            im = fit(nm, 'MontBlack', 46, col or WHITE, 800); put(main, im, XC, y - 40, pa * q)
            im = fit(sub, 'MontXB', 34, SKY if col is None else ICE, 800); put(main, im, XC, y + 46, pa * q)
        dd = ImageDraw.Draw(main)
        for k in range(len(STEPS)):
            on = t >= STEPS[k][0]
            x = XC - 2.5 * 90 + k * 90; yy = 1640
            colk = (SKY if on else (70, 95, 125)) + (int(255 * pa),)
            dd.ellipse((x - 14, yy - 14, x + 14, yy + 14), fill=colk)

def s4(t, main, glow, fx):                                     # infection by delay
    a = win(t, 24.0, 30.4, 0.4, 0.45)
    if a <= 0: return
    put(main, fit('DEEP INFECTION WITHIN 90 DAYS', 'MontBlack', 54, WHITE, 860, track=1), XC, 262, a * eo(prog(t, 24.1, 24.6)))
    label(main, 'on time = antibiotics by 66 min + cover by 5 days', XC, 340, a * eo(prog(t, 24.3, 24.8)), SKY, 32, 'MontXB', 0)
    gauge(main, glow, 560, a, 24.7, t, 'Both on time', 2.8, GOOD, '1 of 36 patients', '2.8%')
    gauge(main, glow, 840, a, 25.6, t, 'One delayed', 10.2, WARN, '6 of 59 patients', '10.2%')
    gauge(main, glow, 1120, a, 26.5, t, 'Both delayed', 40.5, WARN, '17 of 42 patients', '40.5%')
    q = eo(prog(t, 27.6, 28.1))
    if q > 0:
        put(main, pill('1 IN 36  VS  17 IN 42', 'MontBlack', 40, NAVY, SKY + (255,), h=72), XC, 1390 + 15 * (1 - q), a * q)
    label(main, 'Lack et al.  ·  J Orthop Trauma 2015  ·  observational', XC, 1500, a * eo(prog(t, 27.9, 28.4)), SUB, 28, 'MontXB', 0)

def s5(t, main, glow, fx):                                     # is the exact hour proven?
    a = win(t, 30.2, 36.4, 0.4, 0.45)
    if a <= 0: return
    label(main, 'IS 1 HOUR PROVEN?', XC, 262, a * eo(prog(t, 30.3, 30.8)), WHITE, 62, 'MontBlack', 3)
    label(main, 'other cohorts found no timing effect', XC, 340, a * eo(prog(t, 30.5, 31.0)), SKY, 32, 'MontXB', 0)
    rows = [(30.9, 'aOR 1.02', 'at the 1-hour cut-off', '191 type III tibias (2025)', SKY),
            (31.9, 'OR 1.0', 'time to antibiotics', '736 patients (2014)', SKY),
            (32.9, 'OR 0.97', 'time to surgery', 'same 736-patient cohort', SKY)]
    for i, (t0, num, l1, l2, col) in enumerate(rows):
        q = eo(prog(t, t0, t0 + 0.45))
        if q <= 0: continue
        y = 540 + i * 255 + 20 * (1 - q)
        put(main, card(880, 225, outline=col + (150,)), XC, y, a * q)
        pk = R.eback(prog(t, t0 + 0.1, t0 + 0.6))
        nb = fit(num, 'MontBlack', 66, col, 340); put(main, nb, 125 + nb.width / 2, y, a * q * clamp(pk), clamp(pk, 0, 1.2))
        x0 = 125 + max(nb.width, 150) + 30
        im = fit(l1, 'MontBlack', 40, WHITE, 905 - x0); put(main, im, x0 + im.width / 2, y - 30, a * q)
        im = fit(l2, 'MontXB', 30, SUB, 905 - x0); put(main, im, x0 + im.width / 2, y + 34, a * q)
    q = eo(prog(t, 33.9, 34.4))
    if q > 0:
        y = 1330 + 15 * (1 - q)
        put(main, card(880, 170, outline=GOOD + (150,)), XC, y, a * q)
        label(main, 'Exact hour: mixed data', XC, y - 28, a * q, WHITE, 44, 'MontBlack', 0)
        label(main, 'giving antibiotics: proven (RR 0.41)', XC, y + 36, a * q, GOOD, 34, 'MontXB', 0)
    label(main, 'Okhuereigbe et al. JOT 2025  ·  Weber et al. JOT 2014', XC, 1510, a * eo(prog(t, 34.2, 34.7)), SUB, 28, 'MontXB', 0)

TIPS = [('Give them in the ED, on arrival', 'THE CLOCK RUNS FROM INJURY, NOT THEATRE', 'Lack et al. J Orthop Trauma 2015'),
        ('Make it a standing protocol', 'WITHIN 1 H OF ARRIVAL: 34% BEFORE, 84% AFTER', 'Siebler et al. JAAOS 2020'),
        ('Plan wound cover early', 'COVER AFTER 5 DAYS: ODDS RATIO 7.39', 'Lack et al. J Orthop Trauma 2015')]
def s6(t, main, glow, fx):
    a = win(t, 36.2, 42.6, 0.4, 0.4)
    if a <= 0: return
    label(main, 'TIPS  &  TRICKS', XC, 300, a * eo(prog(t, 36.3, 36.8)), SKY, 56, 'MontBlack', 6)
    for i, (h_, sub, ref) in enumerate(TIPS):
        t0 = 36.8 + 1.5 * i; q = eo(prog(t, t0, t0 + 0.5))
        if q <= 0: continue
        y = 640 + i * 350 + 30 * (1 - q)
        put(main, card(880, 280), XC, y, a * q)
        nm = tl(f'0{i + 1}', 'MontBlack', 64, SKY); put(main, nm, 905 - nm.width / 2 + 20, y - 70, a * q)
        lab = fit(h_, 'MontBlack', 42, WHITE, 690); put(main, lab, 125 + lab.width / 2, y - 52, a * q)
        lab = fit(sub, 'MontXB', 30, ICE, 760, track=0); put(main, lab, 125 + lab.width / 2, y + 22, a * q)
        lab = fit(ref, 'MontXB', 28, SKY, 790, track=1); put(main, lab, 125 + lab.width / 2, y + 82, a * q)

def s7(t, main, glow, fx):                                     # takeaway + references
    a = win(t, 42.4, 49.0, 0.4, 0.45)
    if a <= 0: return
    label(main, 'REMEMBER', XC, 380, a * eo(prog(t, 42.5, 43.0)), SKY, 48, 'MontBlack', 14)
    p = R.eback(prog(t, 42.7, 43.3))
    big = fit('ANTIBIOTICS FIRST', 'MontBlack', 100, WHITE, 880)
    put(glow, big, XC, 520, a * 0.35 * clamp(p), clamp(p, 0, 1.2)); put(main, big, XC, 520, a * clamp(p), clamp(p, 0, 1.2))
    label(main, 'give them as early as you can', XC, 640, a * eo(prog(t, 43.1, 43.6)), GOOD, 38, 'MontBlack', 0)
    label(main, 'After 66 min: OR 3.78 (1 centre, type III tibia)', XC, 705, a * eo(prog(t, 43.4, 43.9)), SKY, 32, 'MontXB', 0)
    label(main, 'Antibiotics vs none: RR 0.41, NNT 13', XC, 760, a * eo(prog(t, 43.6, 44.1)), SKY, 32, 'MontXB', 0)
    q = eo(prog(t, 43.8, 44.4))
    refs = ['Lack WD, et al. J Orthop Trauma 2015;29:1–6', 'Gosselin RA, et al. Cochrane 2004;CD003764',
            'Weber D, et al. J Orthop Trauma 2014;28:613–9', 'Okhuereigbe D, et al. J Orthop Trauma 2025',
            'Siebler J, et al. JAAOS 2020;28:e34–40']
    put(main, card(880, 460, fill=(24, 44, 70, 160), outline=SKY + (80,)), XC, 1060, a * q)
    for i, r_ in enumerate(refs):
        put(main, fit(r_, 'MontXB', 28, ICE, 820), XC, 900 + i * 80, a * q)
    label(main, 'Save it  ·  Share it with a colleague', XC, 1400, a * eo(prog(t, 44.4, 45.0)), WHITE, 38, 'MontXB', 1)

SCENES = [s1, s2, s3, s4, s5, s6, s7]
if __name__ == '__main__':
    main_cli(TL, SCENES, hook_end=2.8, resume=3.4)
