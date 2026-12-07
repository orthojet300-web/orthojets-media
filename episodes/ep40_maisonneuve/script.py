"""Orthojets EP40 - DON'T MISS #11 - Ankle X-ray, no fibula fracture: just a sprain? The Maisonneuve fracture.
Sources (verified on PubMed abstracts / metadata, 2026-12-07; PubMed is the only verification source):
  Pankovich AM. Maisonneuve fracture of the fibula. J Bone Joint Surg Am 1976;58(3):337-42. PMID 816799 (no DOI).
    17 cases; five stages; a strong EXTERNAL-ROTATION force with the foot in slight supination (initial stages), may change
    to neutral or slight pronation later. Severe ankle injury: complete diastasis of the distal tibiofibular syndesmosis and
    often rupture of the anteromedial capsule and deltoid ligament or fracture of the medial malleolus.
  Kasper S, Bartonicek J, Kostlivy K, Malik J, Tucek M. Maisonneuve fracture. Rozhl Chir 2020;99(2):77-85. PMID 32349489,
    doi 10.33699/PIS.2020.99.2.77-85. 70 patients (47 M, 23 F), mean age 48, ankle fracture-dislocation involving the
    proximal quarter of the fibula; ankle X-ray 3 views + lower-leg X-ray 2 views; CT in 59. Fibular fracture subcapital in
    64, fibular head in 6. In 24% the fibular fracture was seen ONLY on the lateral radiograph of the lower leg.
    Medial malleolus fracture 27 (39%), complete deltoid lesion 36 (51%), medial structures intact 7 (10%).
    Posterior malleolus fracture 54 (77%). Conclusion: CT is an indispensable part of assessment.
  Tucek M, Bartonicek J, Fojtik P, Kamin K, Rammelt S. Injury to the posterior malleolus in Maisonneuve fractures.
    Eur J Trauma Emerg Surg 2024;50(3):1007-14. PMID 38041703, doi 10.1007/s00068-023-02394-7. 100 prospective patients:
    posterior malleolus fracture in 74; displaced over 2 mm in 72% of these.
  Bartonicek J, Fojtik P, Bunganicova E, Tucek M. Maisonneuve ankle fracture. Rozhl Chir 2023;102(2):48-59. PMID 37185026,
    doi 10.33699/PIS.2023.102.2.48-59. Definition: ankle fracture-dislocation always with a fracture of the proximal quarter
    of the fibula and rupture of the anterior and interosseous tibiofibular ligaments. Main goal: anatomical reduction of
    the distal fibula into the fibular notch. Closed reduction: malposition in up to 50%, so open reduction preferred.
  Stufkens SA et al. Evidence-based treatment of Maisonneuve fractures. J Foot Ankle Surg 2011;50(1):62-7. PMID 21172642,
    doi 10.1053/j.jfas.2010.08.017. 6 level-4 series, 83 patients. Grade B/C recommendation: the proximal fibular fracture
    does not require direct internal fixation.
  Fruhauf J et al. Nonoperative treatment of Maisonneuve fractures. Eur J Trauma Emerg Surg 2026;52(1). PMID 42257851,
    doi 10.1007/s00068-026-03229-x. 17 prospective patients with a stable form (no or minimal displacement on CT):
    nonoperative; all fractures healed within 3 months; mean AOFAS 96.9.
  Wang C et al. Medicine (Baltimore) 2024;103(19):e38105. PMID 38728515, doi 10.1097/MD.0000000000038105. Case report;
    lesson: to avoid missing it, the physical examination should always extend to 2 neighbouring joints.
  Diagram: schematic AP view of a RIGHT leg (patient facing the viewer, so the fibula / lateral side is on the viewer's
  LEFT): distal femur (faded), tibial plateau, fibular head just below the lateral tibial condyle, slender fibular shaft,
  distal tibia with plafond and medial malleolus, lateral malleolus reaching lower than the medial one, talus in the mortise.
"""
import os, sys, math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageChops
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'kit'))
from ep_common import *

TL = Timeline(46.6, [(8.2, 1.2), (11.2, 1.0), (14.0, 1.0), (17.0, 1.2), (20.4, 1.4), (26.8, 1.8), (33.4, 1.8),
                     (39.6, 1.8), (45.6, 0.8)])

# ------------------------------------------------------------------ diagram: right leg, AP (canvas DW x DH)
DW, DH = 600, 1400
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

FEMUR = [(236, -80), (400, -80), (408, 20), (432, 90), (450, 140), (420, 162), (370, 156), (318, 142), (266, 156),
         (214, 162), (182, 140), (198, 90), (226, 20)]
TIBIA = [(190, 200), (260, 184), (318, 192), (380, 184), (440, 200), (446, 240), (428, 290), (388, 350), (364, 440),
         (352, 620), (348, 800), (352, 960), (366, 1070), (384, 1140), (392, 1196), (390, 1250), (376, 1262), (364, 1226),
         (346, 1206), (290, 1202), (244, 1206), (232, 1170), (244, 1080), (262, 960), (270, 800), (270, 620), (264, 440),
         (240, 350), (206, 290), (188, 244)]
FIBULA = [(150, 262), (178, 246), (204, 258), (210, 292), (196, 330), (186, 364), (184, 600), (190, 900), (204, 1060),
          (228, 1130), (252, 1190), (252, 1250), (236, 1300), (214, 1314), (194, 1288), (180, 1210), (174, 1120),
          (166, 900), (162, 600), (160, 364), (150, 332), (138, 298), (138, 272)]
TALUS = [(256, 1214), (300, 1208), (344, 1210), (362, 1224), (366, 1264), (356, 1318), (300, 1336), (252, 1320),
         (242, 1268), (246, 1230)]
SS = 2

def poly_mask(pts):
    big = Image.new('L', (DW * SS, DH * SS)); d = ImageDraw.Draw(big)
    d.polygon([(x * SS, y * SS) for x, y in catmull(pts, 8)], fill=255)
    return big.resize((DW, DH), Image.LANCZOS)

_yy = np.arange(DH, dtype=np.float32)[:, None] * np.ones((1, DW), np.float32)
_FADE = np.clip((_yy + 20) / 150.0, 0, 1) * np.clip((DH - 10 - _yy) / 60.0, 0, 1)
def faded(m):
    return Image.fromarray((np.asarray(m, np.float32) * _FADE).astype(np.uint8))

def build():
    polys = [FEMUR, TIBIA, FIBULA, TALUS]
    masks = [faded(poly_mask(p)) for p in polys]
    union = masks[0]
    for m in masks[1:]: union = ImageChops.lighter(union, m)
    soft_m = union.filter(ImageFilter.MaxFilter(55)).filter(ImageFilter.GaussianBlur(22))
    soft_m = faded(soft_m.point(lambda v: 255 if v > 90 else int(v * 255 / 90)))
    soft = volume(soft_m, (64, 98, 140), alpha=0.5, r=18, relief=0.6)
    bones = Image.new('RGBA', (DW, DH))
    for i, m in enumerate(masks):
        bones.alpha_composite(bone_xray(m, XRAY, alpha=0.6 if i == 0 else 0.96, seed=7 + i))
    lay = Image.new('RGBA', (DW, DH)); lay.alpha_composite(soft); lay.alpha_composite(bones)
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

def pointer(main, a, tip, lx, ly, lines, col=ICE, size=30, lcol=ICE):
    """leader line from tip to a (possibly 2-line) label centred at lx, ly"""
    if a <= 0: return
    if isinstance(lines, str): lines = [lines]
    labs = [tl(s_, 'MontXB', size, col, track=2) for s_ in lines]
    wmax = max(l.width for l in labs)
    lay = aa_image(W, H); d = ImageDraw.Draw(lay)
    ex = lx - wmax / 2 + 10 if lx > tip[0] else lx + wmax / 2 - 10
    ey = ly + (len(labs) - 1) * (size + 6) / 2 if len(labs) > 1 else ly
    d.line([tip, (ex, ly)], fill=lcol + (int(210 * a),), width=3)
    d.ellipse((tip[0] - 6, tip[1] - 6, tip[0] + 6, tip[1] + 6), fill=lcol + (int(255 * a),))
    main.alpha_composite(lay)
    for i, l in enumerate(labs):
        put(main, l, lx, ly + i * (size + 8), a)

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
    d.ellipse((c[0] - rx * k, c[1] - ry * k, c[0] + rx * k, c[1] + ry * k), fill=col + (int(60 * a),))
    n = 30
    for i in range(0, n, 2):
        a0, a1 = 360 * i / n, 360 * (i + 1) / n
        d.arc((c[0] - rx * k, c[1] - ry * k, c[0] + rx * k, c[1] + ry * k), a0, a1, fill=col + (int(240 * a),), width=5)
    main.alpha_composite(lay)
    ImageDraw.Draw(glow).ellipse((c[0] - rx, c[1] - ry, c[0] + rx, c[1] + ry), fill=col + (int(60 * a),))

FX_LINE = [(134, 322), (170, 346), (214, 362)]          # oblique subcapital fracture of the proximal fibula
def fibula_fracture(main, glow, P, a, col=WARN):
    if a <= 0: return
    lay = aa_image(W, H); d = ImageDraw.Draw(lay)
    pts = [P(q) for q in FX_LINE]
    d.line(pts, fill=(18, 34, 56, int(255 * a)), width=9, joint='curve')
    d.line([(x, y - 6) for x, y in pts], fill=col + (int(255 * a),), width=3, joint='curve')
    d.line([(x, y + 6) for x, y in pts], fill=col + (int(255 * a),), width=3, joint='curve')
    main.alpha_composite(lay)
    ImageDraw.Draw(glow).line(pts, fill=col + (int(150 * a),), width=30)

def syndesmosis(main, glow, P, a, t, col=WARN):
    """torn distal tibiofibular ligaments: broken fibres + widening arrows between tibia and fibula"""
    if a <= 0: return
    lay = aa_image(W, H); d = ImageDraw.Draw(lay)
    for k, y in enumerate((1100, 1135, 1170)):
        x0, x1 = 206 + (y - 1100) * 0.3, 250 + (y - 1100) * 0.05
        xm = (x0 + x1) / 2
        d.line([P((x0, y)), P((xm - 4, y + 6))], fill=col + (int(255 * a),), width=6)
        d.line([P((xm + 4, y - 6)), P((x1, y))], fill=col + (int(255 * a),), width=6)
    w = 8 * (0.5 + 0.5 * math.sin(t * 5))
    ya = 1150
    xl0, y_ = P((214, ya)); xl1 = P((160 - w, ya))[0]
    d.line([(xl0, y_), (xl1 + 4, y_)], fill=col + (int(255 * a),), width=6)
    d.polygon([(xl1, y_), (xl1 + 22, y_ - 13), (xl1 + 22, y_ + 13)], fill=col + (int(255 * a),))
    arrow(d, P((248, ya))[0], P((248, ya))[1], P((304 + w, ya))[0], col, a, 6)
    main.alpha_composite(lay)
    ImageDraw.Draw(glow).ellipse(P((190, 1080)) + P((280, 1200)), fill=col + (int(70 * a),))

def medial(main, glow, P, a, col=WARN):
    """medial side: deltoid ligament torn OR medial malleolus fractured"""
    if a <= 0: return
    lay = aa_image(W, H); d = ImageDraw.Draw(lay)
    d.line([P((350, 1212)), P((394, 1200))], fill=(18, 34, 56, int(255 * a)), width=11)          # medial malleolus fracture
    d.line([P((350, 1206)), P((394, 1194))], fill=col + (int(255 * a),), width=3)
    d.line([P((384, 1266)), P((376, 1282))], fill=col + (int(255 * a),), width=12)               # deltoid: torn band
    d.line([P((370, 1294)), P((358, 1312))], fill=col + (int(255 * a),), width=12)
    main.alpha_composite(lay)
    ImageDraw.Draw(glow).ellipse(P((330, 1170)) + P((420, 1320)), fill=col + (int(70 * a),))

def rotation(main, glow, P, a, t):
    """curved arrow around the ankle: external rotation force"""
    if a <= 0: return
    lay = aa_image(W, H); d = ImageDraw.Draw(lay)
    c = P((305, 1345)); rx, ry = 200 * (P((1, 0))[0] - P((0, 0))[0]), 46 * (P((1, 0))[0] - P((0, 0))[0])
    sweep = 150 * eo(clamp((t % 2.2) / 1.2))
    a0 = 340
    pts = [(c[0] + rx * math.cos(math.radians(a0 - u)), c[1] + ry * math.sin(math.radians(a0 - u))) for u in np.linspace(0, sweep, 30)]
    if len(pts) > 2 and sweep > 10:
        d.line(pts, fill=SKY + (int(255 * a),), width=8, joint='curve')
        x1, y1 = pts[-1]; x0, y0 = pts[-3]
        ang = math.atan2(y1 - y0, x1 - x0)
        hd = [(x1 + 22 * math.cos(ang), y1 + 22 * math.sin(ang)),
              (x1 + 16 * math.cos(ang + 2.3), y1 + 16 * math.sin(ang + 2.3)),
              (x1 + 16 * math.cos(ang - 2.3), y1 + 16 * math.sin(ang - 2.3))]
        d.polygon(hd, fill=SKY + (int(255 * a),))
        ImageDraw.Draw(glow).line(pts, fill=SKY + (int(90 * a),), width=24)
    main.alpha_composite(lay)

def film_box(main, glow, P, a, col=SKY):
    """dashed rectangle: what a standard ankle film shows"""
    if a <= 0: return
    lay = aa_image(W, H); d = ImageDraw.Draw(lay)
    x0, y0 = P((100, 1010)); x1, y1 = P((440, 1370))
    def dash(p, q):
        n = int(math.hypot(q[0] - p[0], q[1] - p[1]) / 22)
        for i in range(0, n, 2):
            u0, u1 = i / n, (i + 1) / n
            d.line([(p[0] + (q[0] - p[0]) * u0, p[1] + (q[1] - p[1]) * u0), (p[0] + (q[0] - p[0]) * u1, p[1] + (q[1] - p[1]) * u1)],
                   fill=col + (int(240 * a),), width=5)
    dash((x0, y0), (x1, y0)); dash((x1, y0), (x1, y1)); dash((x1, y1), (x0, y1)); dash((x0, y1), (x0, y0))
    main.alpha_composite(lay)

def gauge(main, glow, y, a, t0, t, name, v, col, note, txt=None):
    q = eo(prog(t, t0, t0 + 0.4))
    if q <= 0: return
    y = y + 20 * (1 - q)
    put(main, card(880, 230), XC, y, a * q)
    im = fit(name, 'MontBlack', 42, WHITE, 600); put(main, im, 120 + im.width / 2, y - 55, a * q)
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
def s1(t, main, glow, fx):                                     # HOOK / cover
    a = win(t, 0, 3.4, 0.0, 0.4)
    if a <= 0: return
    put(main, pill("DON'T MISS  #11", 'MontXB', 34, NAVY, SKY + (255,), h=70), W / 2, 420, a * eo(prog(t, 0.0, 0.3)))
    q = eo(prog(t, 0.0, 0.25))
    put(main, fit('Ankle X-ray: no fibula fracture', 'MontXB', 46, ICE, 860), W / 2, 520, a * q)
    p = R.eback(prog(t, 0.05, 0.5))
    k1 = fit('JUST A SPRAIN?', 'MontBlack', 118, WHITE, 880)
    put(glow, k1, W / 2, 650, a * 0.3 * clamp(p), clamp(p, 0, 1.2)); put(main, k1, W / 2, 650, a * clamp(p), clamp(p, 0, 1.2))
    fx['flash'] += 0.2 * math.exp(-((t - 0.45) / 0.08) ** 2)
    p2 = R.eback(prog(t, 0.2, 0.65))
    put(main, fit('MAISONNEUVE FRACTURE', 'MontBlack', 60, SKY, 860, track=2), W / 2, 790, a * clamp(p2), clamp(p2, 0, 1.2))
    q = eo(prog(t, 0.6, 1.1))
    put(main, fit('palpate the proximal fibula', 'MontXB', 42, WHITE, 860), W / 2, 880 + 20 * (1 - q), a * q)
    hq = eo(prog(t, 0.0, 0.35)); cx, cy, s = 540, 1300, 0.56
    put(main, diagram(s), cx, cy + 20 * (1 - hq), a * hq)
    P = lambda q_: dp(q_, cx, cy + 20 * (1 - hq), s)
    fa = a * eo(prog(t, 0.3, 0.7))
    fibula_fracture(main, glow, P, fa)
    press(main, glow, P((172, 346)), t, fa, WARN, 10)
    film_box(main, glow, P, a * eo(prog(t, 0.5, 0.9)) * 0.8)

STEPS = [  # (start, head, sub, colour)
    (6.6, 'EXTERNAL ROTATION', 'a strong external-rotation force', None),
    (9.0, 'MEDIAL SIDE', 'deltoid tear or medial malleolus fracture', WARN),
    (11.8, 'SYNDESMOSIS', 'anterior + interosseous tibiofibular ligaments', WARN),
    (14.4, 'PROXIMAL FIBULA', 'fracture in the proximal quarter', WARN),
    (17.4, 'THE ANKLE FILM', 'the fibula fracture is outside it', None),
]
CX, CY, S = 520, 860, 0.68
def s2(t, main, glow, fx):                                     # centrepiece: the injury drawn on the leg
    a = win(t, 3.3, 21.0, 0.35, 0.45)
    if a <= 0: return
    q = eo(prog(t, 3.4, 3.9))
    put(main, tl('MAISONNEUVE FRACTURE', 'MontBlack', 58, WHITE, track=2), XC, 262, a * q, 1, 8 * (1 - q))
    label(main, 'Right leg  ·  AP view  ·  schematic', XC, 335, a * eo(prog(t, 3.6, 4.1)), SKY, 34, 'MontXB', 0)
    bp = eo(prog(t, 3.5, 4.4))
    cy = CY + 24 * (1 - bp)
    put(main, diagram(S), CX, cy, a * bp)
    P = lambda q_: dp(q_, CX, cy, S)
    la = a * eo(prog(t, 4.2, 4.7)) * (1 - eo(prog(t, 6.3, 6.6)))
    pointer(main, la, P((165, 266)), 190, 420, ['FIBULAR', 'HEAD'], ICE, 31)
    pointer(main, la, P((174, 760)), 190, 880, 'FIBULA', ICE, 31)
    pointer(main, la, P((310, 700)), 860, 700, 'TIBIA', ICE, 31)
    pointer(main, la, P((305, 1290)), 860, 1270, 'TALUS', ICE, 31)
    pointer(main, la, P((318, 172)), 860, 420, 'KNEE', ICE, 31)
    cur = None
    for i, st in enumerate(STEPS):
        t1 = STEPS[i + 1][0] if i < len(STEPS) - 1 else 21.0
        if st[0] <= t < t1: cur = i
    def act(i): return a * eo(prog(t, STEPS[i][0], STEPS[i][0] + 0.4)) * (1.0 if cur == i else 0.55)
    if t >= STEPS[0][0]:
        rotation(main, glow, P, act(0) if cur == 0 else a * 0.3, t - STEPS[0][0])
    if t >= STEPS[1][0]:
        medial(main, glow, P, act(1))
        if cur == 1:
            pointer(main, act(1), P((392, 1200)), 830, 1080, ['MEDIAL', 'MALLEOLUS'], WARN, 28, WARN)
            pointer(main, act(1), P((376, 1288)), 850, 1290, 'DELTOID', WARN, 30, WARN)
    if t >= STEPS[2][0]:
        syndesmosis(main, glow, P, act(2), t)
        if cur == 2:
            pointer(main, act(2), P((228, 1135)), 200, 1000, 'SYNDESMOSIS', WARN, 30, WARN)
    if t >= STEPS[3][0]:
        fa = act(3)
        fibula_fracture(main, glow, P, fa)
        if cur in (3, 4):
            press(main, glow, P((172, 346)), t, fa, WARN, 11)
            pointer(main, fa, P((134, 322)), 185, 560, ['PROXIMAL', 'QUARTER'], WARN, 30, WARN)
    if t >= STEPS[4][0]:
        fb = act(4)
        film_box(main, glow, P, fb)
        if cur == 4:
            label(main, 'ANKLE FILM', P((440, 1010))[0] + 130, P((440, 1010))[1] + 22, fb, SKY, 30, 'MontXB', 2)
    pa = a * eo(prog(t, 6.4, 6.8))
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
            x = XC - 2 * 90 + k * 90; yy = 1640
            colk = (SKY if on else (70, 95, 125)) + (int(255 * pa),)
            dd.ellipse((x - 14, yy - 14, x + 14, yy + 14), fill=colk)

def s3(t, main, glow, fx):                                     # evidence: 70 patients
    a = win(t, 20.8, 27.6, 0.4, 0.45)
    if a <= 0: return
    label(main, '70 MAISONNEUVE FRACTURES', XC, 262, a * eo(prog(t, 20.9, 21.4)), WHITE, 48, 'MontBlack', 2)
    label(main, 'X-rays in all  ·  CT in 59  ·  mean age 48', XC, 340, a * eo(prog(t, 21.1, 21.6)), SKY, 34, 'MontXB', 0)
    gauge(main, glow, 540, a, 21.5, t, 'Posterior malleolus fracture', 77, WARN, '54 of 70 patients', '77%')
    gauge(main, glow, 800, a, 22.3, t, 'Complete deltoid lesion', 51, WARN, '36 of 70', '51%')
    gauge(main, glow, 1060, a, 23.1, t, 'Medial malleolus fracture', 39, WARN, '27 of 70  ·  medial side intact in only 10%', '39%')
    gauge(main, glow, 1320, a, 23.9, t, 'Seen only on the lateral view', 24, SKY, 'fibula fracture: lateral X-ray of the lower leg', '24%')
    label(main, 'Kasper et al.  ·  Rozhl Chir 2020', XC, 1530, a * eo(prog(t, 24.6, 25.1)), SUB, 28, 'MontXB', 0)

TIPS = [('Palpate the fibula up to the knee', 'EXAMINE THE JOINT ABOVE AND BELOW', 'Wang et al. Medicine 2024'),
        ('X-ray the lower leg: AP + lateral', '24%: FRACTURE SEEN ONLY ON THE LATERAL', 'Kasper et al. Rozhl Chir 2020'),
        ('Get a CT of the ankle', 'POSTERIOR MALLEOLUS FRACTURE IN 74 OF 100', 'Tucek et al. Eur J Trauma Emerg Surg 2024')]
def s4(t, main, glow, fx):
    a = win(t, 27.4, 34.2, 0.4, 0.4)
    if a <= 0: return
    label(main, 'TIPS  &  TRICKS', XC, 300, a * eo(prog(t, 27.5, 28.0)), SKY, 56, 'MontBlack', 6)
    for i, (h_, sub, ref) in enumerate(TIPS):
        t0 = 28.0 + 1.6 * i; q = eo(prog(t, t0, t0 + 0.5))
        if q <= 0: continue
        y = 640 + i * 350 + 30 * (1 - q)
        put(main, card(880, 280), XC, y, a * q)
        nm = tl(f'0{i + 1}', 'MontBlack', 64, SKY); put(main, nm, 905 - nm.width / 2 + 20, y - 70, a * q)
        lab = fit(h_, 'MontBlack', 42, WHITE, 690); put(main, lab, 125 + lab.width / 2, y - 52, a * q)
        lab = fit(sub, 'MontXB', 30, ICE, 760, track=0); put(main, lab, 125 + lab.width / 2, y + 22, a * q)
        lab = fit(ref, 'MontXB', 28, SKY, 790, track=1); put(main, lab, 125 + lab.width / 2, y + 82, a * q)

def s5(t, main, glow, fx):                                     # treatment: fix the ankle, not the knee
    a = win(t, 34.0, 40.4, 0.4, 0.45)
    if a <= 0: return
    label(main, 'FIX THE ANKLE, NOT THE KNEE', XC, 262, a * eo(prog(t, 34.1, 34.6)), WHITE, 46, 'MontBlack', 2)
    label(main, 'the goal: distal fibula back in the fibular notch', XC, 340, a * eo(prog(t, 34.3, 34.8)), SKY, 32, 'MontXB', 0)
    rows = [(34.7, 'OPEN', 'reduction preferred', 'closed: malposition in up to 50%', GOOD),
            (35.6, 'NO', 'direct fixation needed', 'for the proximal fibula (grade B/C)', GOOD),
            (36.5, 'CT', 'stable, minimal displacement?', 'nonoperative: 17 patients, AOFAS 96.9', GOOD)]
    for i, (t0, num, l1, l2, col) in enumerate(rows):
        q = eo(prog(t, t0, t0 + 0.45))
        if q <= 0: continue
        y = 580 + i * 290 + 20 * (1 - q)
        put(main, card(880, 250, outline=col + (150,)), XC, y, a * q)
        pk = R.eback(prog(t, t0 + 0.1, t0 + 0.6))
        nb = fit(num, 'MontBlack', 80, col, 220); put(main, nb, 125 + nb.width / 2, y, a * q * clamp(pk), clamp(pk, 0, 1.2))
        x0 = 125 + max(nb.width, 150) + 30
        im = fit(l1, 'MontBlack', 42, WHITE, 900 - x0); put(main, im, x0 + im.width / 2, y - 34, a * q)
        im = fit(l2, 'MontXB', 30, SUB, 900 - x0); put(main, im, x0 + im.width / 2, y + 34, a * q)
    label(main, 'Bartonicek 2023  ·  Stufkens 2011  ·  Frühauf 2026', XC, 1460, a * eo(prog(t, 37.0, 37.5)), SUB, 28, 'MontXB', 0)

def s6(t, main, glow, fx):                                     # takeaway + references
    a = win(t, 40.2, 46.6, 0.4, 0.45)
    if a <= 0: return
    label(main, 'REMEMBER', XC, 360, a * eo(prog(t, 40.3, 40.8)), SKY, 48, 'MontBlack', 14)
    p = R.eback(prog(t, 40.5, 41.1))
    big = fit('CHECK THE KNEE', 'MontBlack', 104, WHITE, 880)
    put(glow, big, XC, 490, a * 0.35 * clamp(p), clamp(p, 0, 1.2)); put(main, big, XC, 490, a * clamp(p), clamp(p, 0, 1.2))
    label(main, 'no fibula fracture on the ankle film?', XC, 600, a * eo(prog(t, 40.9, 41.4)), WARN, 34, 'MontBlack', 0)
    label(main, 'palpate the proximal fibula  ·  leg X-ray  ·  CT', XC, 660, a * eo(prog(t, 41.2, 41.7)), SKY, 32, 'MontXB', 0)
    q = eo(prog(t, 41.6, 42.2))
    refs = ['Pankovich AM. J Bone Joint Surg Am 1976;58:337–42', 'Kasper S, et al. Rozhl Chir 2020;99:77–85',
            'Tucek M, et al. Eur J Trauma Emerg Surg 2024;50:1007–14', 'Bartonicek J, et al. Rozhl Chir 2023;102:48–59',
            'Stufkens SA, et al. J Foot Ankle Surg 2011;50:62–7', 'Frühauf J, et al. Eur J Trauma Emerg Surg 2026',
            'Wang C, et al. Medicine 2024;103:e38105']
    put(main, card(880, 580, fill=(24, 44, 70, 160), outline=SKY + (80,)), XC, 1030, a * q)
    for i, r_ in enumerate(refs):
        put(main, fit(r_, 'MontXB', 28, ICE, 820), XC, 820 + i * 70, a * q)
    label(main, 'Save it  ·  Share it with a colleague', XC, 1420, a * eo(prog(t, 42.2, 42.8)), WHITE, 38, 'MontXB', 1)

SCENES = [s1, s2, s3, s4, s5, s6]
if __name__ == '__main__':
    main_cli(TL, SCENES, hook_end=2.8, resume=3.4)
