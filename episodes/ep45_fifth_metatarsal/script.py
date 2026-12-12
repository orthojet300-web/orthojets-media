"""Orthojets EP45 - CLASSIFIED #11 - 5th metatarsal base fracture: wrap or screw? (Lawrence & Botte zones 1-3)
Sources (verified on PubMed abstracts / metadata, 2026-12-12; PubMed is the only verification source):
  Lawrence SJ, Botte MJ. Jones' fractures and related fractures of the proximal fifth metatarsal. Foot Ankle
    1993;14(6):358-65. PMID 8406253, doi 10.1177/107110079301400610.
    At least three fracture types in the proximal 5th metatarsal: the Jones' fracture, the proximal diaphyseal stress
    fracture and the tuberosity avulsion fracture. Diaphyseal stress fracture commonly confused with the Jones fracture.
    Most heal with immobilization; displaced intra-articular fractures, delayed unions and nonunions usually need surgery.
  Herterich V, Baumbach SF, Kaiser A, Bocker W, Polzer H. Fifth metatarsal fracture - a systematic review of the
    treatment of fractures of the base of the fifth metatarsal bone. Dtsch Arztebl Int 2021;118(35-36):587-594.
    PMID 34789369, doi 10.3238/arztebl.m2021.0231.
    About 30% of metatarsal fractures affect the base of the 5th metatarsal. Lawrence and Botte zones: zone I proximal
    to the 4th-5th intermetatarsal joint, zone II in the area of the joint, zone III distal to the joint.
    Zone I RCT: functional therapy returned to work sooner than immobilization (11 vs 28 days, p = 0.001).
  Buskova K, Bartonicek J, Rammelt S. Fractures of the base of the fifth metatarsal bone: a critical analysis review.
    JBJS Rev 2021;9(10). PMID 34673663, doi 10.2106/JBJS.RVW.21.00010.
    Lawrence and Botte = most accepted classification, 3 zones by healing potential. Zone 1 tuberosity avulsions
    generally heal well, nonoperative treatment. Zone 2: fractures that extend into the 4th-5th intermetatarsal joint;
    fixation may be considered if displaced, or undisplaced in athletes / high-demand patients. Zone 3: stress fractures
    of the proximal diaphysis, preferably operative, particularly with signs of delayed union.
  Wiener BD, Linder JF, Giattini JF. Treatment of fractures of the fifth metatarsal: a prospective study. Foot Ankle
    Int 1997;18(5):267-9. PMID 9167925, doi 10.1177/107110079701800504.
    60 patients with avulsion fractures of the 5th metatarsal base randomized: short leg cast vs soft (Jones) dressing.
    All healed radiographically by 65 days. Recuperation 33 days soft dressing vs 46 days cast; foot score 92 vs 86.
  Mologne TS, Lundeen JM, Clapper MF, O'Brien TJ. Early screw fixation versus casting in the treatment of acute Jones
    fractures. Am J Sports Med 2005;33(7):970-5. PMID 15888715, doi 10.1177/0363546504272262.
    RCT, 18 cast vs 19 screw. Failures: cast 8 of 18 (44%: 5 nonunions, 1 delayed union, 2 refractures) vs 1 of 19 screw.
    Median time to union 7.5 wk screw vs 14.5 wk cast; return to sport 8.0 vs 15.0 wk (P under 0.001).
  Roche AJ, Calder JD. Treatment and return to sport following a Jones fracture of the fifth metatarsal: a systematic
    review. Knee Surg Sports Traumatol Arthrosc 2013;21(6):1307-15. PMID 22956165, doi 10.1007/s00167-012-2138-8.
    26 studies (22 level 4, 1 RCT). Acute Jones: pooled union 76% non-operative vs 96% screw. Delayed union 44% vs 97%.
    Early return to play before radiological union not advised (re-fracture).
  Diagram: right foot, dorsoplantar view (big toe side on the viewer's left), lateral forefoot only: 3rd, 4th and 5th
  metatarsals, lateral cuneiform and cuboid. ~10.5 px per mm. Zone boundaries drawn perpendicular to the 5th MT axis
  at the proximal and distal ends of the 4th-5th intermetatarsal joint; zone 3 extends ~1.5 cm into the diaphysis.
  Schematic, labelled.
"""
import os, sys, math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageChops
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'kit'))
from ep_common import *

TL = Timeline(50.0, [(9.8, 1.4), (14.2, 0.8), (16.4, 0.8), (18.6, 1.2), (26.2, 1.4), (34.2, 1.4), (42.4, 1.6),
                     (48.8, 0.8)])
XC = 510
XRAY = (170, 210, 242)

def catmull(pts, n=10):
    P = pts + pts[:3]; out = []
    for i in range(len(pts)):
        p0, p1, p2, p3 = pts[i - 1], P[i], P[i + 1], P[i + 2]
        for k in range(n):
            t = k / n; t2, t3 = t * t, t ** 3
            out.append(tuple(0.5 * (2 * p1[j] + (-p0[j] + p2[j]) * t + (2 * p0[j] - 5 * p1[j] + 4 * p2[j] - p3[j]) * t2 +
                                    (-p0[j] + 3 * p1[j] - 3 * p2[j] + p3[j]) * t3) for j in range(2)))
    return out

# ------------------------------------------------------------------ right foot DP, lateral forefoot (canvas DW x DH)
DW, DH = 760, 1060
MT5 = [(468, 760), (466, 790), (510, 805), (552, 815), (600, 838), (628, 864), (646, 868), (656, 850), (646, 818), (614, 772),
       (588, 720), (568, 640), (546, 450), (514, 260), (500, 180), (478, 128), (440, 122), (414, 150), (418, 200),
       (444, 270), (480, 450), (498, 620), (482, 690)]
MT4 = [(335, 782), (450, 792), (456, 762), (452, 700), (425, 640), (402, 450), (378, 262), (382, 196), (364, 128),
       (328, 118), (302, 148), (306, 205), (322, 262), (346, 450), (356, 620), (338, 700)]
MT3 = [(212, 778), (318, 774), (324, 742), (304, 640), (286, 450), (262, 262), (262, 196), (246, 130), (212, 120),
       (186, 150), (192, 208), (206, 262), (232, 450), (240, 620), (222, 700)]
CUBOID = [(334, 800), (452, 806), (470, 812), (548, 830), (596, 860), (596, 940), (540, 1040), (380, 1040), (322, 960),
          (318, 860)]
LCUNEI = [(214, 792), (316, 790), (318, 880), (310, 1040), (220, 1040), (206, 900)]
AX0, AX1 = np.array([522.0, 820.0]), np.array([458.0, 125.0])          # 5th MT axis, base -> head
AU = (AX1 - AX0) / np.linalg.norm(AX1 - AX0); AN = np.array([-AU[1], AU[0]])
def sax(p): return float((np.array(p, float) - AX0) @ AU)
S12, S23 = sax((466, 790)), sax((476, 690))                           # 4-5 intermetatarsal joint: proximal / distal end
S3E = S23 + 157                                                        # ~1.5 cm into the diaphysis
TUB, JOINT = (628, 838), (462, 742)

def poly_mask(pts, w=DW, h=DH, SS=3):
    big = Image.new('L', (w * SS, h * SS)); d = ImageDraw.Draw(big)
    d.polygon([(x * SS, y * SS) for x, y in catmull(pts, 8)], fill=255)
    return big.resize((w, h), Image.LANCZOS)

def axial_band(s0, s1):
    yy, xx = np.mgrid[0:DH, 0:DW].astype(np.float32)
    s = (xx - AX0[0]) * AU[0] + (yy - AX0[1]) * AU[1]
    return np.clip(np.minimum(s - s0, s1 - s) / 1.5 + 0.5, 0, 1)

def line_on(mask, s, ang=0.0, w=9):
    """fracture line across the 5th MT at axial position s (ang tilts it, degrees), clipped to the bone"""
    c = AX0 + AU * s; d = AN * math.cos(math.radians(ang)) + AU * math.sin(math.radians(ang))
    big = Image.new('L', (DW * 2, DH * 2)); ImageDraw.Draw(big).line(
        [tuple((c - d * 260) * 2), tuple((c + d * 260) * 2)], fill=255, width=w * 2)
    ln = big.resize((DW, DH), Image.LANCZOS)
    return ImageChops.multiply(ln, mask.filter(ImageFilter.MaxFilter(3)))

def build_foot():
    m5 = poly_mask(MT5)
    others = [poly_mask(p) for p in (MT4, MT3, CUBOID, LCUNEI)]
    union = m5
    for m in others: union = ImageChops.lighter(union, m)
    st = union.filter(ImageFilter.MaxFilter(51)).filter(ImageFilter.GaussianBlur(26))
    lay = Image.new('RGBA', (DW, DH))
    lay.alpha_composite(volume(st.point(lambda v: min(255, int(v * 1.6))), (64, 98, 140), alpha=0.45, r=18, relief=0.6))
    for i, m in enumerate(others): lay.alpha_composite(bone_xray(m, XRAY, alpha=0.88, seed=5 + i))
    lay.alpha_composite(bone_xray(m5, XRAY, alpha=1.0, seed=61))
    yy = np.arange(DH)[:, None] * np.ones((1, DW))
    f = np.clip(yy / 110.0, 0, 1) * np.clip((DH - yy) / 170.0, 0, 1)
    lay.putalpha(Image.fromarray((np.asarray(lay.getchannel('A'), np.float32) * f).astype(np.uint8)))
    pad = 40
    big = Image.new('RGBA', (DW + 2 * pad, DH + 2 * pad)); big.alpha_composite(lay, (pad, pad))
    lay = drop_shadow(big, dx=10, dy=16, blur=14, opacity=0.55).crop((pad, pad, pad + DW, pad + DH))
    m5a = np.asarray(m5, np.float32) / 255
    bands = []
    for (s0, s1), col in zip([(-400, S12), (S12, S23), (S23, S3E)], [GOOD, SKY, WARN]):
        al = (m5a * axial_band(s0, s1) * 150).astype(np.uint8)
        b = Image.new('RGBA', (DW, DH), col + (0,)); b.putalpha(Image.fromarray(al)); bands.append(b)
    big = Image.new('L', (DW * 2, DH * 2)); ImageDraw.Draw(big).line([(548 * 2, 822 * 2), (636 * 2, 790 * 2)], fill=255, width=16)
    z1 = ImageChops.multiply(big.resize((DW, DH), Image.LANCZOS), m5)
    fr = [z1, line_on(m5, (S12 + S23) / 2, w=8), line_on(m5, S23 + 70, ang=6, w=8)]
    fracs = []
    for m in fr:
        l = Image.new('RGBA', (DW, DH), (20, 30, 48, 0)); l.putalpha(m); fracs.append(l)
    return lay, bands, fracs

FOOT, BANDS, FRACS = build_foot()

def wp(q, cx, cy, s): return cx - DW * s / 2 + q[0] * s, cy - DH * s / 2 + q[1] * s
def apt(sv, off, cx, cy, s):
    p = AX0 + AU * sv + AN * off
    return wp((p[0], p[1]), cx, cy, s)

_fc = {}
def foot(main, glow, cx, cy, s, a, bands=(0, 0, 0), fracs=(0, 0, 0)):
    if a <= 0: return
    key = (round(s, 3), tuple(round(b, 2) for b in bands), tuple(round(f, 2) for f in fracs))
    if key not in _fc:
        if len(_fc) > 60: _fc.clear()
        im = FOOT.copy()
        for b, L in zip(bands, BANDS):
            if b > 0:
                g = L.copy(); g.putalpha(g.getchannel('A').point(lambda v: int(v * b))); im.alpha_composite(g)
        for f, L in zip(fracs, FRACS):
            if f > 0:
                g = L.copy(); g.putalpha(g.getchannel('A').point(lambda v: int(v * f))); im.alpha_composite(g)
        _fc[key] = im.resize((int(DW * s), int(DH * s)), Image.LANCZOS) if abs(s - 1) > 1e-3 else im
    put(main, _fc[key], cx, cy, a)
    for b, col, (s0, s1) in zip(bands, (GOOD, SKY, WARN), [(-60, S12), (S12, S23), (S23, S3E)]):
        if b > 0.05:
            ImageDraw.Draw(glow).ellipse(_bbox(apt((s0 + s1) / 2, 30, cx, cy, s), 60 * s), fill=col + (int(40 * b * a),))

def _bbox(c, r): return (c[0] - r, c[1] - r, c[0] + r, c[1] + r)

# ------------------------------------------------------------------ drawing helpers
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

def zone_tag(main, a, p, txt, col, side=1):
    if a <= 0: return
    pl = pill(txt, 'MontBlack', 32, NAVY, col + (255,), padx=16, h=54)
    lay = aa_image(W, H); d = ImageDraw.Draw(lay)
    ex = p[0] + side * 120
    d.line([p, (ex, p[1])], fill=col + (int(230 * a),), width=4)
    main.alpha_composite(lay)
    put(main, pl, ex + side * pl.width / 2, p[1], a)

# ------------------------------------------------------------------ scenes
def s1(t, main, glow, fx):                                     # HOOK / cover
    a = win(t, 0, 3.4, 0.0, 0.4)
    if a <= 0: return
    put(main, pill('CLASSIFIED  #11', 'MontXB', 34, NAVY, SKY + (255,), h=70), W / 2, 400, a * eo(prog(t, 0.0, 0.3)))
    q = eo(prog(t, 0.0, 0.25))
    put(main, fit('5th metatarsal base fracture:', 'MontXB', 50, ICE, 880), W / 2, 492, a * q)
    p = R.eback(prog(t, 0.05, 0.5))
    k1 = fit('WRAP OR SCREW?', 'MontBlack', 124, WHITE, 880)
    put(glow, k1, W / 2, 620, a * 0.3 * clamp(p), clamp(p, 0, 1.2)); put(main, k1, W / 2, 620, a * clamp(p), clamp(p, 0, 1.2))
    fx['flash'] += 0.2 * math.exp(-((t - 0.45) / 0.08) ** 2)
    q2 = eo(prog(t, 0.5, 1.0))
    put(main, pill('THE ZONE DECIDES', 'MontBlack', 40, NAVY, GOOD + (255,), h=78), W / 2, 760 + 20 * (1 - q2), a * q2)
    hq = eo(prog(t, 0.0, 0.3))
    cx, cy, s = 430, 1230, 0.78
    bz = [eo(prog(t, 0.4 + 0.3 * i, 0.7 + 0.3 * i)) for i in range(3)]
    foot(main, glow, cx, cy + 20 * (1 - hq), s, a * hq, bands=bz)
    for i, (nm, col) in enumerate([('1', GOOD), ('2', SKY), ('3', WARN)]):
        sv = [(S12 - 40), (S12 + S23) / 2, (S23 + S3E) / 2][i]
        zone_tag(main, a * bz[i], apt(sv, 62, cx, cy, s), f'ZONE {nm}', col, 1)

def s2(t, main, glow, fx):                                     # anatomy: find the 4-5 joint
    a = win(t, 3.3, 11.2, 0.35, 0.4)
    if a <= 0: return
    p = eo(prog(t, 3.4, 3.9))
    put(main, fit('FIND THE 4–5 JOINT', 'MontBlack', 70, WHITE, 900, track=3), W / 2, 250, a * p, 1, 10 * (1 - p))
    label(main, 'right foot  ·  DP view  ·  big toe side left', W / 2, 325, a * eo(prog(t, 3.6, 4.1)), SKY, 32, 'MontXB', 0)
    cx, cy, s = 470, 880, 0.9
    q = eo(prog(t, 3.6, 4.3))
    jb = eo(prog(t, 6.4, 6.9))
    foot(main, glow, cx, cy + 20 * (1 - q), s, a * q, bands=(0, jb * 0.8, 0))
    P = lambda pt: wp(pt, cx, cy, s)
    pointer(main, a * eo(prog(t, 4.4, 4.9)), P((520, 400)), 820, 560, '5TH MT', SKY, 32)
    pointer(main, a * eo(prog(t, 4.7, 5.2)), P((385, 420)), 420, 450, '4TH MT', ICE, 30)
    pointer(main, a * eo(prog(t, 5.2, 5.7)), P((450, 930)), 170, 1340, 'CUBOID', ICE, 30)
    pointer(main, a * eo(prog(t, 5.7, 6.2)), P(TUB), 835, 1290, 'TUBEROSITY', ICE, 28)
    pointer(main, a * eo(prog(t, 6.4, 6.9)), P(JOINT), 165, 1110, '4–5 JOINT', SKY, 30)
    q = eo(prog(t, 7.6, 8.1))
    if q > 0:
        y = 1540 + 20 * (1 - q)
        put(main, card(880, 190, outline=SKY + (140,)), XC, y, a * q)
        label(main, '~30% OF METATARSAL FRACTURES', XC, y - 36, a * q, WHITE, 40, 'MontBlack', 0)
        label(main, 'are at the base of the 5th  ·  Herterich 2021', XC, y + 36, a * q, SUB, 30, 'MontXB', 0)

ZONES = [('ZONE 1', 'TUBEROSITY AVULSION', 'proximal to the 4–5 joint', GOOD),
         ('ZONE 2', 'JONES FRACTURE', 'into the 4–5 joint', SKY),
         ('ZONE 3', 'DIAPHYSEAL STRESS', 'distal to the 4–5 joint', WARN)]
def s3(t, main, glow, fx):                                     # Lawrence & Botte, zone by zone
    a = win(t, 11.0, 19.8, 0.35, 0.4)
    if a <= 0: return
    p = eo(prog(t, 11.1, 11.6))
    put(main, fit('3 ZONES', 'MontBlack', 74, WHITE, 900, track=3), W / 2, 250, a * p, 1, 10 * (1 - p))
    put(main, fit('Lawrence & Botte  ·  relative to the 4–5 joint', 'MontXB', 32, SKY, 860), W / 2, 325, a * eo(prog(t, 11.3, 11.8)))
    T = [11.8, 13.9, 16.1]
    k = 0 if t < T[1] else (1 if t < T[2] else 2)
    bz = [eo(prog(t, T[i], T[i] + 0.5)) * (1.0 if i == k else 0.35) for i in range(3)]
    fr = [eo(prog(t, T[i] + 0.3, T[i] + 0.7)) * (1.0 if i == k else 0.0) for i in range(3)]
    cx, cy, s = 420, 760, 0.8
    foot(main, glow, cx, cy, s, a * eo(prog(t, 11.2, 11.8)), bands=bz, fracs=fr)
    for i in range(3):
        sv = [(S12 - 40), (S12 + S23) / 2, (S23 + S3E) / 2][i]
        q = eo(prog(t, T[i] + 0.2, T[i] + 0.6)) * (1.0 if i == k else 0.7)
        zone_tag(main, a * q, apt(sv, 64, cx, cy, s), ZONES[i][0], ZONES[i][3], 1)
    for i, (z, nm, sub, col) in enumerate(ZONES):
        q = eo(prog(t, T[i] + 0.3, T[i] + 0.7))
        if q <= 0: continue
        act = 1.0 if i == k else 0.5
        y = 1330
        if i != k: continue
        put(main, card(880, 230, outline=col + (200,)), XC, y + 10 * (1 - q), a * q)
        label(main, z, XC, y - 70, a * q, col, 40, 'MontBlack', 3)
        put(main, fit(nm, 'MontBlack', 50, WHITE, 840), XC, y - 8, a * q * act)
        put(main, fit(sub, 'MontXB', 32, ICE, 840), XC, y + 60, a * q * act)
    q = eo(prog(t, 17.0, 17.5))
    if q > 0:
        y = 1590 + 20 * (1 - q)
        put(main, card(880, 170, outline=WARN + (160,)), XC, y, a * q)
        label(main, 'ZONE 3 IS OFTEN CONFUSED WITH JONES', XC, y - 30, a * q, WHITE, 36, 'MontBlack', 0)
        put(main, fit('different prognosis  ·  Lawrence & Botte 1993', 'MontXB', 30, SUB, 840), XC, y + 36, a * q)

def s4(t, main, glow, fx):                                     # zone 1: functional treatment
    a = win(t, 19.6, 28.4, 0.35, 0.4)
    if a <= 0: return
    label(main, 'ZONE 1  ·  AVULSION', W / 2, 255, a * eo(prog(t, 19.7, 20.2)), GOOD, 64, 'MontBlack', 2)
    put(main, fit('heals well  ·  soft dressing: faster recovery', 'MontXB', 32, ICE, 860), W / 2, 335, a * eo(prog(t, 19.9, 20.4)))
    q = eo(prog(t, 20.2, 20.8))
    foot(main, glow, 300, 650, 0.48, a * q, bands=(1, 0, 0), fracs=(1, 0, 0))
    q2 = eo(prog(t, 20.6, 21.1))
    if q2 > 0:
        put(main, card(420, 300, outline=GOOD + (170,)), 730, 640, a * q2)
        label(main, 'RCT  ·  60 PATIENTS', 730, 540, a * q2, GOOD, 32, 'MontBlack', 1)
        label(main, 'soft (Jones)', 730, 610, a * q2, WHITE, 38, 'MontBlack', 0)
        label(main, 'dressing', 730, 660, a * q2, WHITE, 38, 'MontBlack', 0)
        label(main, 'vs short leg cast', 730, 725, a * q2, ICE, 30, 'MontXB', 0)
    q = eo(prog(t, 22.4, 22.9))
    if q > 0:
        yc = 1110 + 20 * (1 - q)
        put(main, card(880, 340, outline=GOOD + (140,)), XC, yc + 20, a * q)
        label(main, 'all healed on X-ray by 65 days', XC, yc + 145, a * q * eo(prog(t, 23.4, 23.9)), SUB, 30, 'MontXB', 0)
        label(main, 'DAYS TO RECOVER', XC, yc - 105, a * q, WHITE, 40, 'MontBlack', 1)
        for j, (nm, v, col) in enumerate([('SOFT', 33, GOOD), ('CAST', 46, WARN)]):
            g = eio(prog(t, 22.6 + 0.3 * j, 23.3 + 0.3 * j)); yy = yc - 20 + j * 90
            label(main, nm, 195, yy, a * q, ICE, 30, 'MontBlack', 0)
            bar(main, glow, 290, yy - 26, 290 + 440 * v / 46 * g, yy + 26, col, a * q)
            if g > 0.05: label(main, f'{round(v * g)}', 830, yy, a * q, col, 46, 'MontBlack', 0)
    q = eo(prog(t, 24.6, 25.1))
    if q > 0:
        yc = 1450 + 20 * (1 - q)
        put(main, card(880, 190, outline=SKY + (140,)), XC, yc, a * q)
        label(main, '2ND RCT  ·  FUNCTIONAL VS IMMOBILISED', XC, yc - 38, a * q, WHITE, 34, 'MontBlack', 0)
        label(main, 'back to work 11 vs 28 days', XC, yc + 34, a * q, GOOD, 38, 'MontBlack', 0)
    label(main, 'Wiener et al. Foot Ankle Int 1997  ·  Herterich et al. 2021', XC, 1610, a * eo(prog(t, 20.6, 21.0)), SUB, 30, 'MontXB', 0)

def s5(t, main, glow, fx):                                     # zone 2: Jones RCT
    a = win(t, 28.2, 36.6, 0.35, 0.4)
    if a <= 0: return
    label(main, 'ZONE 2  ·  ACUTE JONES', W / 2, 255, a * eo(prog(t, 28.3, 28.8)), SKY, 60, 'MontBlack', 2)
    label(main, 'RCT  ·  37 patients  ·  cast vs early screw', W / 2, 335, a * eo(prog(t, 28.5, 29.0)), ICE, 32, 'MontXB', 0)
    q = eo(prog(t, 28.6, 29.2))
    if q > 0:
        yc = 610 + 20 * (1 - q)
        put(main, card(880, 360, outline=SKY + (140,)), XC, yc, a * q)
        label(main, 'TREATMENT FAILURE', XC, yc - 125, a * q, WHITE, 42, 'MontBlack', 1)
        for j, (nm, v, n_, col) in enumerate([('CAST', 44, '8 / 18', WARN), ('SCREW', 5, '1 / 19', GOOD)]):
            g = eio(prog(t, 29.0 + 0.3 * j, 29.7 + 0.3 * j)); yy = yc - 30 + j * 100
            label(main, nm, 200, yy, a * q, ICE, 30, 'MontBlack', 0)
            bar(main, glow, 300, yy - 28, 300 + 380 * v / 44 * g, yy + 28, col, a * q)
            if g > 0.05:
                label(main, f'{round(v * g)}%', 760, yy, a * q, col, 44, 'MontBlack', 0)
                label(main, n_, 885, yy, a * q * g, SUB, 28, 'MontXB', 0)
        put(main, fit('cast failures: 5 nonunions, 1 delayed union, 2 refractures', 'MontXB', 30, SUB, 840), XC, yc + 140, a * q)
    blocks = [('UNION', 31.0, 7.5, 14.5), ('RETURN TO SPORT', 31.8, 8.0, 15.0)]
    for b, (ttl, t0, vs, vc) in enumerate(blocks):
        q = eo(prog(t, t0, t0 + 0.5))
        if q <= 0: continue
        x = 290 + b * 440; y = 1130 + 20 * (1 - q)
        put(main, card(410, 330, outline=SKY + (150,)), x, y, a * q)
        put(main, fit(ttl, 'MontBlack', 34, WHITE, 380), x, y - 120, a * q)
        label(main, 'median weeks', x, y - 76, a * q, SUB, 28, 'MontXB', 0)
        label(main, f'{vs:g}', x - 85, y + 10, a * q, GOOD, 74, 'MontBlack', 0)
        label(main, f'{vc:g}', x + 85, y + 10, a * q, WARN, 74, 'MontBlack', 0)
        label(main, 'SCREW', x - 85, y + 95, a * q, GOOD, 28, 'MontBlack', 1)
        label(main, 'CAST', x + 85, y + 95, a * q, WARN, 28, 'MontBlack', 1)
    pk = R.eback(prog(t, 33.0, 33.5))
    if pk > 0:
        big = fit('SCREW: HALF THE TIME', 'MontBlack', 64, WHITE, 900)
        put(glow, big, XC, 1420, a * 0.3 * clamp(pk), clamp(pk, 0, 1.2)); put(main, big, XC, 1420, a * clamp(pk), clamp(pk, 0, 1.2))
        label(main, 'P under 0.001  ·  small trial, active patients', XC, 1495, a * eo(prog(t, 33.3, 33.8)), ICE, 30, 'MontXB', 0)
    label(main, 'Mologne et al. Am J Sports Med 2005', XC, 1610, a * eo(prog(t, 29.2, 29.6)), SUB, 30, 'MontXB', 0)

TIPS = [('Zone 3 = stress fracture', 'PREFERABLY FIXED (ESP. DELAYED UNION)', 'Buskova et al.  ·  JBJS Rev 2021'),
        ('Acute Jones, no surgery', 'POOLED UNION 76% VS 96% WITH A SCREW', 'Roche & Calder 2013  ·  mostly level 4'),
        ('Athlete? Wait for union', 'NO RETURN TO PLAY BEFORE X-RAY UNION', 'refracture risk  ·  Roche & Calder 2013')]
def s6(t, main, glow, fx):
    a = win(t, 36.4, 43.0, 0.4, 0.4)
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
    a = win(t, 42.8, 50.0, 0.4, 0.45)
    if a <= 0: return
    label(main, 'REMEMBER', XC, 330, a * eo(prog(t, 42.9, 43.4)), SKY, 48, 'MontBlack', 14)
    p = R.eback(prog(t, 43.1, 43.7))
    big = fit('FIND THE 4–5 JOINT', 'MontBlack', 100, WHITE, 880)
    put(glow, big, XC, 460, a * 0.35 * clamp(p), clamp(p, 0, 1.2)); put(main, big, XC, 460, a * clamp(p), clamp(p, 0, 1.2))
    label(main, 'zone 1: soft dressing, early function', XC, 565, a * eo(prog(t, 43.5, 44.0)), GOOD, 42, 'MontBlack', 0)
    label(main, 'athlete or displaced Jones,', XC, 630, a * eo(prog(t, 43.8, 44.3)), WARN, 38, 'MontBlack', 0)
    label(main, 'zone 3: think screw', XC, 685, a * eo(prog(t, 43.8, 44.3)), WARN, 38, 'MontBlack', 0)
    q = eo(prog(t, 44.2, 44.8))
    refs = ['Lawrence SJ, Botte MJ. Foot Ankle 1993;14(6):358–65', 'Wiener BD, et al. Foot Ankle Int 1997;18(5):267–9',
            'Mologne TS, et al. Am J Sports Med 2005;33(7):970–5', 'Roche AJ, Calder JD. KSSTA 2013;21(6):1307–15',
            'Herterich V, et al. Dtsch Arztebl Int 2021;118:587–94', 'Buskova K, et al. JBJS Rev 2021;9(10)']
    put(main, card(880, 500, fill=(24, 44, 70, 160), outline=SKY + (80,)), XC, 1030, a * q)
    for i, r_ in enumerate(refs):
        put(main, fit(r_, 'MontXB', 31, ICE, 830), XC, 830 + i * 80, a * q)
    label(main, 'Save it  ·  Share it with a colleague', XC, 1390, a * eo(prog(t, 44.8, 45.4)), WHITE, 38, 'MontXB', 1)

SCENES = [s1, s2, s3, s4, s5, s6, s7]
if __name__ == '__main__':
    main_cli(TL, SCENES, hook_end=2.8, resume=3.4)
