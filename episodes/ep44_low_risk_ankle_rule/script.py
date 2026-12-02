"""Orthojets EP44 - CLINICAL RULES #8 - Low Risk Ankle Rule in children: X-ray or not?
Sources (verified on PubMed abstracts / metadata, 2026-12-02; PubMed is the only verification source):
  Boutis K, Komar L, Jaramillo D, et al. Sensitivity of a clinical examination to predict need for radiography in children
    with ankle injuries: a prospective study. Lancet 2001;358(9299):2118-21. PMID 11784626, doi 10.1016/S0140-6736(01)07218-X.
    2 tertiary-care paediatric EDs in North America; healthy children aged 3-16 y with acute ankle injuries.
    Low-risk examination = signs restricted to the distal fibula. Low-risk injuries (management not affected by absence of a
    radiograph) = avulsion, buckle and non-displaced Salter-Harris I and II fractures of the distal fibula; high-risk
    fractures = all other fractures. 607 enrolled, 581 (95.7%) followed up. None of the 381 children with low-risk
    examinations had a high-risk fracture: NPV 100% (95% CI 99.2-100), sensitivity 100% (93.3-100). Radiographs could be
    omitted in 62.8% (children with low-risk examinations) vs only 12.0% reduction with the Ottawa ankle rules (p<0.0001).
  Boutis K, Grootendorst P, Willan A, et al. Effect of the Low Risk Ankle Rule on the frequency of radiography in children
    with ankle injuries. CMAJ 2013;185(15):E731-8. PMID 23939215, doi 10.1503/cmaj.122050. 6 Canadian EDs, children 3-16 y,
    2151 enrolled (1055 intervention, 1096 control). Baseline radiography 96.5% (intervention) and 90.2% (control).
    Implementation: between-group difference -21.9% (95% CI -28.6 to -15.2) in radiography, no significant difference in
    patient or physician satisfaction, sustained in phase 3. Sensitivity 100% (85.4-100), specificity 53.1% (48.1-58.1).
  Boutis K, von Keyserlingk C, Willan A, et al. Ann Emerg Med 2015;66(5):455-463.e4. PMID 26187612,
    doi 10.1016/j.annemergmed.2015.05.027. Health care costs $36.93 less per patient at intervention sites (P=.02);
    missed clinically important fractures 0.1% vs 0.9% (no significant difference).
  Gravel J, Hedrei P, Grimard G, Gouin S. Ann Emerg Med 2009;54(4):534-540.e1. PMID 19647341,
    doi 10.1016/j.annemergmed.2009.06.507. Single paediatric ED, 272 children: Low-Risk Exam sensitivity 0.87 (0.75-0.94),
    specificity 0.54; missed 6 important fractures; Ottawa sensitivity 1.00, specificity 0.27.
  Boutis K, Willan AR, Babyn P, et al. Pediatrics 2007;119(6):e1256-63. PMID 17545357, doi 10.1542/peds.2006-2958.
    RCT, ages 5-18, low-risk ankle fractures: removable brace vs below-knee walking cast. Return to baseline activities by
    4 weeks 80.8% (brace) vs 59.5% (cast); activity score 91.3% vs 85.3%.
  Diagram: schematic AP view of a child's RIGHT ankle (patient facing the viewer, so the fibula / lateral side is on the
  viewer's LEFT): distal tibia with its physis and epiphysis + medial malleolus, distal fibula with its physis at about the
  level of the tibial plafond, lateral malleolus reaching lower than the medial malleolus, talar dome in the mortise.
"""
import os, sys, math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageChops
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'kit'))
from ep_common import *

TL = Timeline(49.0, [(7.8, 1.6), (12.8, 1.2), (15.6, 1.2), (23.6, 1.6), (29.4, 1.8), (35.6, 1.6), (41.6, 1.8),
                     (46.4, 1.0)])

# ------------------------------------------------------------------ diagram: child's right ankle, AP (canvas DW x DH)
DW, DH = 760, 1060
XRAY = (170, 210, 242)

def catmull(pts, n=10, closed=True):
    P = pts + pts[:3]
    out = []
    for i in range(len(pts)):
        p0, p1, p2, p3 = pts[i - 1], P[i], P[i + 1], P[i + 2]
        for k in range(n):
            t = k / n; t2, t3 = t * t, t ** 3
            out.append(tuple(0.5 * (2 * p1[j] + (-p0[j] + p2[j]) * t + (2 * p0[j] - 5 * p1[j] + 4 * p2[j] - p3[j]) * t2 +
                                    (-p0[j] + 3 * p1[j] - 3 * p2[j] + p3[j]) * t3) for j in range(2)))
    return out

# tibia: shaft -> flared metaphysis, physis gap at y ~ 585-600, epiphysis with plafond and medial malleolus (viewer's right)
TIB_META = [(330, -40), (560, -40), (566, 200), (584, 380), (618, 500), (640, 572), (600, 586), (470, 580), (380, 584),
            (290, 590), (262, 560), (284, 470), (312, 360), (326, 200)]
TIB_EPI = [(290, 604), (380, 598), (470, 594), (600, 600), (646, 616), (652, 700), (640, 790), (614, 842), (590, 830),
           (580, 760), (560, 722), (480, 716), (400, 716), (310, 720), (282, 690), (278, 640)]
# fibula: slender shaft -> metaphysis, physis gap at y ~ 690-702 (about plafond level), lateral malleolus to y ~ 900
FIB_META = [(176, -40), (236, -40), (238, 200), (246, 420), (256, 560), (262, 640), (258, 684), (196, 690), (150, 684),
            (146, 630), (158, 520), (170, 400), (178, 200)]
FIB_EPI = [(150, 704), (200, 700), (260, 698), (268, 740), (262, 800), (240, 862), (206, 904), (176, 890), (150, 840),
           (138, 770)]
TALUS = [(312, 736), (400, 724), (480, 724), (560, 738), (576, 790), (584, 860), (560, 930), (470, 960), (370, 960),
         (296, 930), (276, 860), (280, 780)]
CALC = [(250, 990), (330, 956), (560, 964), (640, 1000), (650, 1080), (240, 1080)]
FIB_PHY = [(148, 696), (262, 694)]
TIB_PHY = [(268, 594), (380, 590), (470, 587), (640, 594)]
SS = 2

def poly_mask(pts):
    big = Image.new('L', (DW * SS, DH * SS)); d = ImageDraw.Draw(big)
    d.polygon([(x * SS, y * SS) for x, y in catmull(pts, 8)], fill=255)
    return big.resize((DW, DH), Image.LANCZOS)

_yy = np.arange(DH, dtype=np.float32)[:, None] * np.ones((1, DW), np.float32)
_FADE = np.clip((_yy - 10) / 220.0, 0, 1) * np.clip((DH - 20 - _yy) / 120.0, 0, 1)
def faded(m):
    return Image.fromarray((np.asarray(m, np.float32) * _FADE).astype(np.uint8))

def build():
    polys = [TIB_META, TIB_EPI, FIB_META, FIB_EPI, TALUS, CALC]
    masks = [faded(poly_mask(p)) for p in polys]
    union = masks[0]
    for m in masks[1:]: union = ImageChops.lighter(union, m)
    soft_m = union.filter(ImageFilter.MaxFilter(55)).filter(ImageFilter.GaussianBlur(22))
    soft_m = faded(soft_m.point(lambda v: 255 if v > 90 else int(v * 255 / 90)))
    soft = volume(soft_m, (64, 98, 140), alpha=0.55, r=18, relief=0.6)
    bones = Image.new('RGBA', (DW, DH))
    for i, m in enumerate(masks):
        bones.alpha_composite(bone_xray(m, XRAY, alpha=0.96 if i < 5 else 0.6, seed=5 + i))
    lay = Image.new('RGBA', (DW, DH)); lay.alpha_composite(soft); lay.alpha_composite(bones)
    pad = 40
    big = Image.new('RGBA', (DW + 2 * pad, DH + 2 * pad)); big.alpha_composite(lay, (pad, pad))
    big = drop_shadow(big, dx=10, dy=16, blur=14, opacity=0.55)
    return big.crop((pad, pad, pad + DW, pad + DH))

ANKLE = build()

_dc = {}
def diagram(s):
    k = round(s, 3)
    if k not in _dc:
        _dc[k] = ANKLE.resize((int(DW * s), int(DH * s)), Image.LANCZOS) if abs(s - 1) > 1e-3 else ANKLE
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

def press(main, glow, p, t, a, col, r0=13):
    if a <= 0: return
    d = ImageDraw.Draw(main); g = ImageDraw.Draw(glow)
    for k in range(2):
        ph = (t * 1.1 + k * 0.5) % 1.0; r = r0 + 44 * ph
        d.ellipse((p[0] - r, p[1] - r, p[0] + r, p[1] + r), outline=col + (int(230 * a * (1 - ph)),), width=4)
    d.ellipse((p[0] - r0, p[1] - r0, p[0] + r0, p[1] + r0), fill=col + (int(255 * a),))
    g.ellipse((p[0] - 30, p[1] - 30, p[0] + 30, p[1] + 30), fill=col + (int(150 * a),))

def zone(main, glow, c, rx, ry, t, a, col):
    """translucent zone that breathes, with a dashed rim"""
    if a <= 0: return
    k = 1 + 0.05 * math.sin(t * 4)
    lay = aa_image(W, H); d = ImageDraw.Draw(lay)
    d.ellipse((c[0] - rx * k, c[1] - ry * k, c[0] + rx * k, c[1] + ry * k), fill=col + (int(70 * a),))
    n = 30
    for i in range(0, n, 2):
        a0, a1 = 360 * i / n, 360 * (i + 1) / n
        d.arc((c[0] - rx * k, c[1] - ry * k, c[0] + rx * k, c[1] + ry * k), a0, a1, fill=col + (int(240 * a),), width=5)
    main.alpha_composite(lay)
    ImageDraw.Draw(glow).ellipse((c[0] - rx, c[1] - ry, c[0] + rx, c[1] + ry), fill=col + (int(60 * a),))

def physis_lines(main, P, a, col=None):
    """dark physeal gaps drawn over the bone so the growth plates read clearly"""
    if a <= 0: return
    lay = aa_image(W, H); d = ImageDraw.Draw(lay)
    c = col or (30, 54, 84)
    d.line([P(q) for q in FIB_PHY], fill=c + (int(235 * a),), width=7)
    d.line([P(q) for q in TIB_PHY], fill=c + (int(235 * a),), width=7, joint='curve')
    main.alpha_composite(lay)

def injury(main, glow, P, kind, a, t, s):
    """low-risk distal fibular injuries, drawn on the diagram (non-displaced)"""
    if a <= 0: return
    lay = aa_image(W, H); d = ImageDraw.Draw(lay); g = ImageDraw.Draw(glow)
    col = SKY; pl = eio(clamp((t % 10) * 1.0))
    if kind == 0:                                          # avulsion: small fleck off the tip of the lateral malleolus
        c = P((196, 936)); r = 22 * s
        d.ellipse((c[0] - r * 1.3, c[1] - r, c[0] + r * 1.3, c[1] + r), fill=XRAY + (int(240 * a),), outline=col + (int(255 * a),), width=4)
        d.line([P((166, 886)), P((222, 896))], fill=col + (int(255 * a),), width=5)
        g.ellipse((c[0] - 40, c[1] - 40, c[0] + 40, c[1] + 40), fill=col + (int(110 * a),))
    elif kind == 1:                                        # buckle: cortical bulge of the distal fibular metaphysis
        for side, xs in ((-1, 150), (1, 258)):
            pts = [P((xs, 586)), P((xs + side * 24, 622)), P((xs, 658))]
            d.line(pts, fill=col + (int(255 * a),), width=10, joint='curve')
            g.line(pts, fill=col + (int(110 * a),), width=26)
    elif kind in (2, 3):                                   # Salter-Harris I (through the physis) / II (+ metaphyseal corner)
        pts = [P(q) for q in FIB_PHY]
        d.line(pts, fill=col + (int(255 * a),), width=8); g.line(pts, fill=col + (int(110 * a),), width=24)
        if kind == 3:
            pts = [P((210, 694)), P((236, 650)), P((256, 612))]
            d.line(pts, fill=col + (int(255 * a),), width=8, joint='curve'); g.line(pts, fill=col + (int(110 * a),), width=24)
    main.alpha_composite(lay)

def gauge(main, glow, y, a, t0, t, name, v, col, note, txt=None):
    q = eo(prog(t, t0, t0 + 0.4))
    if q <= 0: return
    y = y + 20 * (1 - q)
    put(main, card(880, 230), XC, y, a * q)
    im = fit(name, 'MontBlack', 42, WHITE, 540); put(main, im, 120 + im.width / 2, y - 55, a * q)
    g_ = eio(prog(t, t0 + 0.2, t0 + 1.1))
    s = txt if (txt and g_ >= 1) else f'{round(v * g_)}%'
    nb = tl(s, 'MontBlack', 70, col); put(main, nb, 905 - nb.width / 2, y - 55, a * q)
    d = ImageDraw.Draw(main)
    d.rounded_rectangle((120, y + 10, 910, y + 40), 15, fill=(60, 90, 125, int(200 * a * q)))
    d.rounded_rectangle((120, y + 10, 120 + max(30, 790 * v / 100 * g_), y + 40), 15, fill=col + (int(255 * a * q),))
    ImageDraw.Draw(glow).rounded_rectangle((120, y + 10, 120 + 790 * v / 100 * g_, y + 40), 15, fill=col + (int(60 * a * q),))
    im = fit(note, 'MontXB', 30, SUB, 790); put(main, im, 120 + im.width / 2, y + 82, a * q)

# ------------------------------------------------------------------ scenes
XC = 515
FIB_ZONE = (204, 780)
def s1(t, main, glow, fx):                                     # HOOK / cover
    a = win(t, 0, 3.4, 0.0, 0.4)
    if a <= 0: return
    put(main, pill('CLINICAL RULES  #8', 'MontXB', 34, NAVY, SKY + (255,), h=70), W / 2, 420, a * eo(prog(t, 0.0, 0.3)))
    q = eo(prog(t, 0.0, 0.25))
    put(main, fit('Child, twisted ankle:', 'MontXB', 46, ICE, 860), W / 2, 520, a * q)
    p = R.eback(prog(t, 0.05, 0.5))
    k1 = fit('X-RAY OR NOT?', 'MontBlack', 124, WHITE, 860)
    put(glow, k1, W / 2, 650, a * 0.3 * clamp(p), clamp(p, 0, 1.2)); put(main, k1, W / 2, 650, a * clamp(p), clamp(p, 0, 1.2))
    fx['flash'] += 0.2 * math.exp(-((t - 0.45) / 0.08) ** 2)
    p2 = R.eback(prog(t, 0.2, 0.65))
    put(main, fit('LOW RISK ANKLE RULE', 'MontBlack', 60, SKY, 840, track=2), W / 2, 790, a * clamp(p2), clamp(p2, 0, 1.2))
    q = eo(prog(t, 0.6, 1.1))
    put(main, fit('signs only at the distal fibula?', 'MontXB', 42, WHITE, 860), W / 2, 880 + 20 * (1 - q), a * q)
    hq = eo(prog(t, 0.0, 0.35)); cx, cy, s = 540, 1370, 0.62
    put(main, diagram(s), cx, cy + 20 * (1 - hq), a * hq)
    P = lambda q_: dp(q_, cx, cy + 20 * (1 - hq), s)
    physis_lines(main, P, a * hq)
    zone(main, glow, P(FIB_ZONE), 80 * s, 150 * s, t, a * eo(prog(t, 0.3, 0.7)), GOOD)

def s2(t, main, glow, fx):                                     # context: most kids are X-rayed, most are low-risk
    a = win(t, 3.3, 9.0, 0.35, 0.4)
    if a <= 0: return
    p = eo(prog(t, 3.4, 3.9))
    put(main, tl('CHILD ANKLE INJURY', 'MontBlack', 60, WHITE, track=2), XC, 262, a * p, 1, 10 * (1 - p))
    label(main, 'in the emergency department  ·  ages 3–16', XC, 335, a * eo(prog(t, 3.6, 4.1)), SKY, 34, 'MontXB', 0)
    gauge(main, glow, 600, a, 3.9, t, 'X-rayed at baseline', 96.5, WARN, 'intervention EDs, before the rule (CMAJ 2013)', '96.5%')
    gauge(main, glow, 930, a, 5.0, t, 'Had a low-risk exam', 62.8, GOOD, '381 of 607 children (Lancet 2001)', '62.8%')
    q = eo(prog(t, 6.3, 6.8))
    if q > 0:
        y = 1300 + 20 * (1 - q)
        put(main, card(880, 200, outline=SKY + (150,)), XC, y, a * q)
        label(main, 'Most could skip the X-ray', XC, y - 32, a * q, WHITE, 48, 'MontBlack', 0)
        label(main, 'if the exam is low-risk', XC, y + 40, a * q, SKY, 36, 'MontXB', 0)
    label(main, 'Boutis et al.  ·  Lancet 2001  ·  CMAJ 2013', XC, 1500, a * eo(prog(t, 6.6, 7.1)), SUB, 28, 'MontXB', 0)

STEPS = [  # (start, head, sub, colour)
    (10.6, 'SIGNS ONLY AT THE DISTAL FIBULA', 'tenderness / swelling: low-risk exam', GOOD),
    (12.8, 'SIGNS ANYWHERE ELSE', 'tibia, medial side: X-ray', WARN),
    (15.0, 'AVULSION', 'low-risk injury of the distal fibula', None),
    (17.0, 'BUCKLE', 'low-risk injury of the distal fibula', None),
    (19.0, 'SALTER-HARRIS I', 'non-displaced  ·  through the physis', None),
    (21.2, 'SALTER-HARRIS II', 'non-displaced  ·  physis + metaphysis', None),
]
CX, CY, S = 480, 870, 0.78
def s3(t, main, glow, fx):                                     # centrepiece: the low-risk exam on the ankle
    a = win(t, 8.8, 24.2, 0.35, 0.45)
    if a <= 0: return
    q = eo(prog(t, 8.9, 9.4))
    put(main, tl('THE LOW-RISK EXAM', 'MontBlack', 60, WHITE, track=2), XC, 262, a * q, 1, 8 * (1 - q))
    label(main, "Child's right ankle  ·  AP view", XC, 335, a * eo(prog(t, 9.1, 9.6)), SKY, 34, 'MontXB', 0)
    bp = eo(prog(t, 9.0, 9.9))
    cy = CY + 24 * (1 - bp)
    put(main, diagram(S), CX, cy, a * bp)
    P = lambda q_: dp(q_, CX, cy, S)
    physis_lines(main, P, a * bp)
    la = a * eo(prog(t, 9.4, 9.8)) * (1 - eo(prog(t, 10.4, 10.7)))
    pointer(main, la, P((200, 420)), 170, 520, 'FIBULA', ICE, 31)
    pointer(main, la, P((440, 400)), 860, 470, 'TIBIA', ICE, 31)
    pointer(main, la, P((430, 840)), 860, 1170, 'TALUS', ICE, 31)
    pointer(main, la, P((560, 592)), 880, 760, 'PHYSIS', ICE, 31)
    pointer(main, la, P((150, 696)), 140, 1000, 'PHYSIS', ICE, 31)
    cur = None
    for i, st in enumerate(STEPS):
        t1 = STEPS[i + 1][0] if i < len(STEPS) - 1 else 24.2
        if st[0] <= t < t1: cur = i
    def act(i): return a * eo(prog(t, STEPS[i][0], STEPS[i][0] + 0.4)) * (1.0 if cur == i else 0.4)
    if t >= STEPS[0][0]:
        zone(main, glow, P(FIB_ZONE), 92 * S, 170 * S, t, act(0) if cur in (0, 1) else a * 0.5, GOOD)
        press(main, glow, P((210, 800)), t, act(0) if cur in (0, 1) else 0, GOOD, 12)
    if t >= STEPS[1][0] and cur == 1:
        aa = act(1)
        zone(main, glow, P((616, 760)), 60 * S, 100 * S, t + 0.3, aa, WARN)
        zone(main, glow, P((440, 470)), 110 * S, 90 * S, t + 0.6, aa, WARN)
    if cur is not None and cur >= 2:
        injury(main, glow, P, cur - 2, act(cur), t, S)
    pa = a * eo(prog(t, 10.2, 10.6))
    if pa > 0:
        y = 1460
        put(main, card(880, 230, outline=SKY + (160,)), XC, y, pa)
        if cur is not None:
            t0, nm, sub, col = STEPS[cur]
            q = eo(prog(t, t0, t0 + 0.35))
            im = fit(nm, 'MontBlack', 46, col or WHITE, 800); put(main, im, XC, y - 40, pa * q)
            im = fit(sub, 'MontXB', 34, SKY if col is None else ICE, 800); put(main, im, XC, y + 46, pa * q)
        dd = ImageDraw.Draw(main)
        for k in range(len(STEPS)):
            on = t >= STEPS[k][0]
            x = XC - 2.5 * 90 + k * 90; yy = 1630
            colk = (SKY if on else (70, 95, 125)) + (int(255 * pa),)
            dd.ellipse((x - 14, yy - 14, x + 14, yy + 14), fill=colk)

def s4(t, main, glow, fx):                                     # derivation accuracy
    a = win(t, 24.0, 30.4, 0.4, 0.45)
    if a <= 0: return
    label(main, 'HOW GOOD IS IT?', XC, 262, a * eo(prog(t, 24.1, 24.6)), WHITE, 62, 'MontBlack', 3)
    label(main, 'prospective  ·  607 children  ·  2 paediatric EDs', XC, 340, a * eo(prog(t, 24.3, 24.8)), SKY, 34, 'MontXB', 0)
    gauge(main, glow, 560, a, 24.7, t, 'Sensitivity', 100, GOOD, '0 of 381 low-risk exams had a high-risk fracture')
    gauge(main, glow, 840, a, 25.6, t, 'Fewer X-rays: this rule', 62.8, GOOD, 'potential reduction', '62.8%')
    gauge(main, glow, 1120, a, 26.5, t, 'Fewer X-rays: Ottawa', 12.0, WARN, 'same children, Ottawa ankle rules', '12.0%')
    q = eo(prog(t, 27.6, 28.1))
    if q > 0:
        put(main, pill('NPV 100%', 'MontBlack', 40, NAVY, SKY + (255,), h=72), XC, 1390 + 15 * (1 - q), a * q)
    label(main, 'Boutis et al.  ·  Lancet 2001', XC, 1500, a * eo(prog(t, 27.9, 28.4)), SUB, 28, 'MontXB', 0)

def s5(t, main, glow, fx):                                     # implementation
    a = win(t, 30.2, 36.4, 0.4, 0.45)
    if a <= 0: return
    label(main, 'IN REAL LIFE', XC, 262, a * eo(prog(t, 30.3, 30.8)), WHITE, 64, 'MontBlack', 4)
    label(main, 'implementation  ·  6 Canadian EDs  ·  2151 children', XC, 340, a * eo(prog(t, 30.5, 31.0)), SKY, 32, 'MontXB', 0)
    rows = [(30.9, '21.9%', 'fewer ankle X-rays', 'vs control EDs (absolute)', GOOD),
            (31.8, '100%', 'sensitivity', 'specificity 53.1%', GOOD),
            (32.7, 'NO', 'significant change', 'patient or physician satisfaction', GOOD),
            (33.6, '$36.93', 'less per patient', 'health care cost', GOOD)]
    for i, (t0, num, l1, l2, col) in enumerate(rows):
        q = eo(prog(t, t0, t0 + 0.45))
        if q <= 0: continue
        y = 540 + i * 255 + 20 * (1 - q)
        put(main, card(880, 225, outline=col + (150,)), XC, y, a * q)
        pk = R.eback(prog(t, t0 + 0.1, t0 + 0.6))
        nb = fit(num, 'MontBlack', 74, col, 330); put(main, nb, 125 + nb.width / 2, y, a * q * clamp(pk), clamp(pk, 0, 1.2))
        x0 = 125 + max(nb.width, 150) + 30
        im = fit(l1, 'MontBlack', 42, WHITE, 900 - x0); put(main, im, x0 + im.width / 2, y - 30, a * q)
        im = fit(l2, 'MontXB', 30, SUB, 900 - x0); put(main, im, x0 + im.width / 2, y + 34, a * q)
    label(main, 'Boutis et al.  ·  CMAJ 2013  ·  Ann Emerg Med 2015', XC, 1560, a * eo(prog(t, 34.0, 34.5)), SUB, 28, 'MontXB', 0)

TIPS = [('Ages 3–16, acute injury only', 'THE POPULATION IT WAS BUILT ON', 'Boutis et al. Lancet 2001'),
        ('Another centre: sensitivity 87%', '272 CHILDREN: 6 IMPORTANT FRACTURES MISSED', 'Gravel et al. Ann Emerg Med 2009'),
        ('Low-risk fracture? Brace, not cast', 'BACK TO ACTIVITY, 4 WK: 80.8% VS 59.5% (RCT)', 'Boutis et al. Pediatrics 2007')]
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
        lab = fit(sub, 'MontXB', 30, ICE, 740, track=0); put(main, lab, 125 + lab.width / 2, y + 22, a * q)
        lab = fit(ref, 'MontXB', 28, SKY, 790, track=1); put(main, lab, 125 + lab.width / 2, y + 82, a * q)

def s7(t, main, glow, fx):                                     # takeaway + references
    a = win(t, 42.4, 49.0, 0.4, 0.45)
    if a <= 0: return
    label(main, 'REMEMBER', XC, 380, a * eo(prog(t, 42.5, 43.0)), SKY, 48, 'MontBlack', 14)
    p = R.eback(prog(t, 42.7, 43.3))
    big = fit('DISTAL FIBULA ONLY', 'MontBlack', 100, WHITE, 880)
    put(glow, big, XC, 520, a * 0.35 * clamp(p), clamp(p, 0, 1.2)); put(main, big, XC, 520, a * clamp(p), clamp(p, 0, 1.2))
    label(main, 'low-risk exam: X-ray usually not needed', XC, 640, a * eo(prog(t, 43.1, 43.6)), GOOD, 40, 'MontBlack', 0)
    label(main, 'Sensitivity 100% (Boutis)  ·  87% at one other centre', XC, 705, a * eo(prog(t, 43.4, 43.9)), SKY, 32, 'MontXB', 0)
    label(main, 'X-rays down 21.9 points vs control EDs', XC, 760, a * eo(prog(t, 43.6, 44.1)), SKY, 32, 'MontXB', 0)
    q = eo(prog(t, 43.8, 44.4))
    refs = ['Boutis K, et al. Lancet 2001;358:2118–21', 'Boutis K, et al. CMAJ 2013;185:E731–8',
            'Boutis K, et al. Ann Emerg Med 2015;66:455–63', 'Gravel J, et al. Ann Emerg Med 2009;54:534–40',
            'Boutis K, et al. Pediatrics 2007;119:e1256–63']
    put(main, card(880, 460, fill=(24, 44, 70, 160), outline=SKY + (80,)), XC, 1060, a * q)
    for i, r_ in enumerate(refs):
        put(main, fit(r_, 'MontXB', 28, ICE, 820), XC, 900 + i * 80, a * q)
    label(main, 'Save it  ·  Share it with a colleague', XC, 1400, a * eo(prog(t, 44.4, 45.0)), WHITE, 38, 'MontXB', 1)

SCENES = [s1, s2, s3, s4, s5, s6, s7]
if __name__ == '__main__':
    main_cli(TL, SCENES, hook_end=2.8, resume=3.4)
