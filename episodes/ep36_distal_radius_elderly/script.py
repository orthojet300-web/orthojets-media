"""Orthojets EP36 - CLASSIFIED #9 - Distal radius fracture in older patients: fix or cast?
Sources (verified on PubMed abstracts / metadata, 2026-11-30; PubMed is the only verification source):
  Arora R, Lutz M, Deml C, Krappinger D, Haug L, Gabl M. A prospective randomized trial comparing nonoperative
    treatment with volar locking plate fixation for displaced and unstable distal radial fractures in patients sixty-five
    years of age and older. J Bone Joint Surg Am 2011;93(23):2146-53. PMID 22159849, doi 10.2106/JBJS.J.01597.
    73 patients 65 or older, displaced and unstable distal radial fracture: ORIF with volar locking plate (n = 36) vs
    closed reduction and cast (n = 37). No significant difference in range of motion or pain during the entire follow-up.
    Operative group: lower DASH and PRWE (better function) in the EARLY postoperative period, no significant difference
    at 6 and 12 months. Grip strength significantly better at all times in the operative group. Dorsal radial tilt,
    radial inclination and radial shortening significantly better with the plate. Complications significantly higher in
    the operative group (13 vs 5, p < 0.05). "Achieving anatomical reconstruction did not convey any improvement in terms
    of the range of motion or the ability to perform daily living activities."
  CROSSFIRE Study Group; Lawson A, Naylor JM, Buchbinder R, et al. Surgical Plating vs Closed Reduction for Fractures in
    the Distal Radius in Older Patients: A Randomized Clinical Trial. JAMA Surg 2021;156(3):229-237. PMID 33439250,
    doi 10.1001/jamasurg.2020.5672. Patients 60 or older, displaced distal radius fracture, 19 centres (Australia and New
    Zealand); 166 randomised (81 volar locking plate, 85 closed reduction + cast). PRWE at 12 months 19.8 (VLP) vs 21.5
    (CR), mean difference 1.7 points (95% CI -5.4 to 8.8): no clinically important difference. Total complications
    8% VLP vs 14% CR, RR 0.53 (0.21-1.33), not significant. Patient-reported treatment success (very successful or
    successful) 89% VLP vs 70% CR, P = .005.
  CROSSFIRE Study Group; Lawson A, et al. Plating vs Closed Reduction for Fractures in the Distal Radius in Older
    Patients: A Secondary Analysis of a Randomized Clinical Trial. JAMA Surg 2022;157(7):563-571. PMID 35476128,
    doi 10.1001/jamasurg.2022.0809. 24 months: PRWE 13.6 (VLP) vs 15.8 (CR), mean difference 2.1, P = .50: no clinically
    important difference.
  Dario P (Perugia D), Matteo G, Carolina C, et al. Is it really necessary to restore radial anatomic parameters after
    distal radius fractures? Injury 2014;45 Suppl 6:S21-6. PMID 25457314, doi 10.1016/j.injury.2014.10.018.
    Normal ranges used: radial inclination 21-25 deg, radial height 10-13 mm, volar tilt 7-15 deg.
  Diagram: RIGHT wrist. PA view: radial styloid on the viewer's left, ulna on the right; radial inclination = angle
  between the line from the radial styloid tip to the ulnar corner of the radius and the line perpendicular to the shaft
  axis; radial height = distance between the perpendiculars through those two points. Lateral view: volar on the
  viewer's left, distal up; volar tilt = angle between the line joining the dorsal and volar rims and the perpendicular
  to the shaft; normally the articular surface faces volarly (dorsal rim more distal). Fracture: extra-articular
  metaphyseal fracture with the distal fragment tilted dorsally (articular surface now faces dorsally), hinged on the
  volar cortex, dorsal impaction - the typical displaced fragility fracture. Not to scale beyond 1 mm ~ 7.5 px.
"""
import os, sys, math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageChops
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'kit'))
from ep_common import *

TL = Timeline(50.0, [(9.6, 1.4), (15.2, 1.0), (19.6, 1.2), (25.4, 1.4), (32.4, 1.6), (36.0, 1.0), (42.6, 1.6),
                     (49.0, 0.8)])
XC = 515
XRAY = (170, 210, 242)
SS = 2

def catmull(pts, n=10, closed=True):
    P = pts + pts[:3] if closed else [pts[0]] + pts + [pts[-1], pts[-1]]
    rng_ = range(len(pts)) if closed else range(len(pts) - 1)
    out = []
    for i in rng_:
        if closed: p0, p1, p2, p3 = pts[i - 1], P[i], P[i + 1], P[i + 2]
        else: p0, p1, p2, p3 = P[i], P[i + 1], P[i + 2], P[i + 3]
        for k in range(n):
            t = k / n; t2, t3 = t * t, t ** 3
            out.append(tuple(0.5 * (2 * p1[j] + (-p0[j] + p2[j]) * t + (2 * p0[j] - 5 * p1[j] + 4 * p2[j] - p3[j]) * t2 +
                                    (-p0[j] + 3 * p1[j] - 3 * p2[j] + p3[j]) * t3) for j in range(2)))
    if not closed: out.append(pts[-1])
    return out

# ------------------------------------------------------------------ PA view of the right wrist (canvas PW x PH)
PW, PH = 680, 900
STY = (150, 330)                      # radial styloid tip
UC = (380, 423)                       # ulnar corner of the radius (lunate facet / sigmoid notch); 22 deg below STY
RAD_PA = [STY, (196, 346), (250, 366), (300, 384), (346, 402), UC, (392, 452), (386, 496), (368, 556), (360, 640),
          (358, 900), (242, 900), (240, 640), (226, 560), (196, 472), (166, 396), (148, 352)]
ULNA_PA = [(402, 446), (420, 428), (458, 422), (494, 426), (514, 412), (526, 386), (540, 404), (540, 448), (528, 500),
           (508, 566), (500, 900), (430, 900), (428, 610), (414, 530), (402, 486)]
SCAPH = [(160, 318), (176, 284), (206, 250), (244, 236), (270, 252), (280, 290), (262, 330), (226, 352), (186, 344)]
LUN = [(296, 330), (306, 290), (340, 270), (380, 280), (396, 318), (382, 368), (346, 386), (308, 372)]
TRIQ = [(406, 360), (418, 320), (452, 300), (488, 314), (494, 352), (466, 384), (428, 388)]

# ------------------------------------------------------------------ lateral view (canvas LW x LH), volar on the left
LW, LH = 640, 900
VR = (214, 400)                       # volar rim
DR = (398, 364)                       # dorsal rim: 11 deg more distal (normal volar tilt)
RAD_LAT = [VR, (240, 416), (292, 424), (344, 414), (378, 394), DR, (414, 386), (420, 430), (410, 480), (392, 540),
           (372, 620), (362, 720), (360, 900), (250, 900), (246, 720), (238, 620), (222, 540), (208, 470), (204, 430)]
FY = 478                              # metaphyseal fracture level (~2.5 cm proximal to the joint)
LUN_LAT = [(236, 380), (250, 346), (290, 318), (340, 316), (376, 336), (380, 366), (344, 392), (292, 398), (256, 394)]
CAP_LAT = [(268, 316), (264, 270), (276, 200), (310, 170), (346, 186), (356, 250), (344, 312), (306, 324)]
HINGE = (209, FY)                     # volar cortex hinge
TILT = 31.0                           # rotate the fragment 31 deg: +11 deg volar -> -20 deg (dorsal tilt)

def rot(p, c, deg):
    a = math.radians(deg); x, y = p[0] - c[0], p[1] - c[1]
    return (c[0] + x * math.cos(a) - y * math.sin(a), c[1] + x * math.sin(a) + y * math.cos(a))
def broken_pt(p): return rot(p, HINGE, TILT)            # +deg = clockwise on screen (y down): dorsal side sinks
VR_B, DR_B = broken_pt(VR), broken_pt(DR)

def mask(pts, w, h, smooth=True):
    big = Image.new('L', (w * SS, h * SS)); d = ImageDraw.Draw(big)
    pp = catmull(pts, 8) if smooth else pts
    d.polygon([(x * SS, y * SS) for x, y in pp], fill=255)
    return big.resize((w, h), Image.LANCZOS)

def fade(m, w, h, top=40):
    yy = np.arange(h, dtype=np.float32)[:, None] * np.ones((1, w), np.float32)
    f = np.clip((h - 10 - yy) / 200.0, 0, 1) * np.clip((yy - 10) / top, 0, 1)
    return Image.fromarray((np.asarray(m, np.float32) * f).astype(np.uint8))

def assemble(bone_masks, carpal_masks, w, h):
    union = bone_masks[0]
    for m in bone_masks[1:] + carpal_masks: union = ImageChops.lighter(union, m)
    soft_m = union.filter(ImageFilter.MaxFilter(41)).filter(ImageFilter.GaussianBlur(18))
    soft_m = fade(soft_m.point(lambda v: 255 if v > 90 else int(v * 255 / 90)), w, h, 120)
    lay = Image.new('RGBA', (w, h))
    lay.alpha_composite(volume(soft_m, (64, 98, 140), alpha=0.5, r=18, relief=0.6))
    for i, m in enumerate(carpal_masks): lay.alpha_composite(bone_xray(m, XRAY, alpha=0.5, seed=40 + i))
    for i, m in enumerate(bone_masks): lay.alpha_composite(bone_xray(m, XRAY, alpha=0.96, seed=3 + i))
    pad = 40
    big = Image.new('RGBA', (w + 2 * pad, h + 2 * pad)); big.alpha_composite(lay, (pad, pad))
    big = drop_shadow(big, dx=10, dy=16, blur=14, opacity=0.55)
    return big.crop((pad, pad, pad + w, pad + h))

def build_pa():
    bones = [fade(mask(RAD_PA, PW, PH), PW, PH), fade(mask(ULNA_PA, PW, PH), PW, PH)]
    carp = [mask(p, PW, PH) for p in (SCAPH, LUN, TRIQ)]
    return assemble(bones, carp, PW, PH)

def build_lat(broken):
    lun = [broken_pt(p) for p in LUN_LAT] if broken else LUN_LAT
    cap = [broken_pt(p) for p in CAP_LAT] if broken else CAP_LAT
    full = mask(RAD_LAT, LW, LH)
    if not broken:
        bones = [fade(full, LW, LH)]
    else:
        yy = np.arange(LH)[:, None] * np.ones((1, LW))
        f = np.asarray(full, np.float32)
        dist = Image.fromarray((f * (yy < FY)).astype(np.uint8))
        xx = np.ones((LH, 1)) * np.arange(LW)[None, :]
        base = FY + math.tan(math.radians(TILT)) * (xx - HINGE[0])     # rotated fragment base (oblique)
        shaft = Image.fromarray((f * (yy >= base + 3)).astype(np.uint8))
        dist = dist.rotate(-TILT, resample=Image.BICUBIC, center=HINGE)
        bones = [fade(shaft, LW, LH), dist]
    carp = [mask(lun, LW, LH), mask(cap, LW, LH)]
    return assemble(bones, carp, LW, LH)

PA = build_pa(); LAT_N = build_lat(False); LAT_B = build_lat(True)

_dc = {}
def scaled(key, im, s):
    k = (key, round(s, 3))
    if k not in _dc:
        _dc[k] = im.resize((int(im.width * s), int(im.height * s)), Image.LANCZOS) if abs(s - 1) > 1e-3 else im
        if len(_dc) > 40: _dc.clear()
    return _dc[k]
def dp(q, cx, cy, s, w, h): return cx - w * s / 2 + q[0] * s, cy - h * s / 2 + q[1] * s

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

def seg(main, glow, p0, p1, col, a, w=5, dash=False, grow=1.0):
    if a <= 0: return
    p1 = (p0[0] + (p1[0] - p0[0]) * grow, p0[1] + (p1[1] - p0[1]) * grow)
    lay = aa_image(W, H); d = ImageDraw.Draw(lay)
    if dash:
        L = math.hypot(p1[0] - p0[0], p1[1] - p0[1]); n = max(1, int(L / 26))
        for i in range(n):
            u0, u1 = i / n, (i + 0.55) / n
            d.line([(p0[0] + (p1[0] - p0[0]) * u0, p0[1] + (p1[1] - p0[1]) * u0),
                    (p0[0] + (p1[0] - p0[0]) * u1, p0[1] + (p1[1] - p0[1]) * u1)], fill=col + (int(235 * a),), width=w)
    else:
        d.line([p0, p1], fill=col + (int(245 * a),), width=w)
        ImageDraw.Draw(glow).line([p0, p1], fill=col + (int(110 * a),), width=w * 3)
    main.alpha_composite(lay)

def angle_arc(main, c, r, a0, a1, col, a):
    if a <= 0: return
    lay = aa_image(W, H); d = ImageDraw.Draw(lay)
    lo, hi = min(a0, a1), max(a0, a1)
    d.arc((c[0] - r, c[1] - r, c[0] + r, c[1] + r), lo, hi, fill=col + (int(255 * a),), width=6)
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

def lat_view(main, glow, t, cx, cy, s, a, broken, show_tilt=True, t_line=0.0):
    im = LAT_B if broken else LAT_N
    put(main, scaled('lb' if broken else 'ln', im, s), cx, cy, a)
    P = lambda q: dp(q, cx, cy, s, LW, LH)
    if broken and a > 0:
        b0, b1 = P(HINGE), P(broken_pt((404, FY)))
        seg(main, glow, b0, b1, WARN, a * eo(prog(t, t_line + 0.3, t_line + 0.9)) * (0.75 + 0.25 * math.sin(t * 6)), 5)
    if not show_tilt: return
    v, d_ = (VR_B, DR_B) if broken else (VR, DR)
    col = WARN if broken else GOOD
    q = eo(prog(t, t_line, t_line + 0.6))
    pv, pd = P(v), P(d_)
    ext = 0.25
    e0 = (pv[0] - (pd[0] - pv[0]) * ext, pv[1] - (pd[1] - pv[1]) * ext)
    e1 = (pd[0] + (pd[0] - pv[0]) * ext, pd[1] + (pd[1] - pv[1]) * ext)
    seg(main, glow, e0, e1, col, a * q, 6, grow=q)
    # perpendicular to the shaft through the volar rim (shaft axis vertical in both views; the fragment rotates)
    seg(main, glow, (pv[0] - 40 * s, pv[1]), (pv[0] + 260 * s, pv[1]), ICE, a * q * 0.9, 4, dash=True)

# ------------------------------------------------------------------ scenes
def s1(t, main, glow, fx):                                     # HOOK / cover
    a = win(t, 0, 3.4, 0.0, 0.4)
    if a <= 0: return
    put(main, pill('CLASSIFIED  #9', 'MontXB', 34, NAVY, SKY + (255,), h=70), W / 2, 410, a * eo(prog(t, 0.0, 0.3)))
    q = eo(prog(t, 0.0, 0.25))
    put(main, fit('Displaced wrist fracture,', 'MontXB', 46, ICE, 900), W / 2, 500, a * q)
    put(main, fit('older patient:', 'MontXB', 46, ICE, 900), W / 2, 560, a * q)
    p = R.eback(prog(t, 0.05, 0.5))
    k1 = fit('FIX OR CAST?', 'MontBlack', 132, WHITE, 880)
    put(glow, k1, W / 2, 700, a * 0.3 * clamp(p), clamp(p, 0, 1.2)); put(main, k1, W / 2, 700, a * clamp(p), clamp(p, 0, 1.2))
    fx['flash'] += 0.2 * math.exp(-((t - 0.45) / 0.08) ** 2)
    q2 = eo(prog(t, 0.5, 1.0))
    put(main, pill('SIMILAR FUNCTION AT 12 MONTHS', 'MontBlack', 34, NAVY, GOOD + (255,), h=72), W / 2, 840 + 20 * (1 - q2), a * q2)
    hq = eo(prog(t, 0.0, 0.3)); s = 0.82
    lat_view(main, glow, t, 540, 1290, s, a * hq, True, True, 0.3)
    lab_a = a * eo(prog(t, 0.8, 1.2))
    label(main, 'DORSAL TILT', 800, 1130, lab_a, WARN, 34, 'MontBlack', 2)

def s2(t, main, glow, fx):                                     # PA view: radial inclination + radial height
    a = win(t, 3.3, 11.0, 0.35, 0.4)
    if a <= 0: return
    p = eo(prog(t, 3.4, 3.9))
    put(main, fit('READ THE PA FILM', 'MontBlack', 66, WHITE, 900, track=3), W / 2, 250, a * p, 1, 10 * (1 - p))
    label(main, 'right wrist  ·  two lines, two numbers', W / 2, 325, a * eo(prog(t, 3.6, 4.1)), SKY, 34, 'MontXB', 0)
    cx, cy, s = 500, 960, 1.0
    put(main, PA, cx, cy + 20 * (1 - eo(prog(t, 3.6, 4.3))), a * eo(prog(t, 3.6, 4.3)))
    P = lambda q: dp(q, cx, cy, s, PW, PH)
    pointer(main, a * eo(prog(t, 4.3, 4.8)), P(STY), 250, 560, 'RADIAL STYLOID', ICE, 30)
    pointer(main, a * eo(prog(t, 4.6, 5.1)), P((300, 760)), 190, 1330, 'RADIUS', ICE, 30)
    pointer(main, a * eo(prog(t, 4.9, 5.4)), P((465, 700)), 880, 1260, 'ULNA', ICE, 30)
    # radial inclination
    q = eo(prog(t, 5.6, 6.3))
    ps, pu = P(STY), P(UC)
    seg(main, glow, (pu[0] + 40, pu[1]), (ps[0] - 50, pu[1]), ICE, a * q, 4, dash=True, grow=q)   # perpendicular to shaft
    seg(main, glow, pu, ps, SKY, a * q, 6, grow=q)                                                 # styloid -> ulnar corner
    qa = eo(prog(t, 6.3, 6.8))
    ang = math.degrees(math.atan2(ps[1] - pu[1], ps[0] - pu[0])) % 360
    angle_arc(main, pu, 150, 180, ang, SKY, a * qa)
    label(main, 'RADIAL INCLINATION', 740, 640, a * qa, SKY, 32, 'MontBlack', 1)
    put(main, tl('21–25°', 'MontBlack', 64, WHITE), 740, 705, a * qa)
    # radial height
    q = eo(prog(t, 7.6, 8.2))
    if q > 0:
        x = ps[0] - 50
        seg(main, glow, (ps[0] - 70, ps[1]), (ps[0] + 60, ps[1]), ICE, a * q, 4, dash=True)
        d = ImageDraw.Draw(main)
        d.line([(x, ps[1] + 6), (x, pu[1] - 6)], fill=GOOD + (int(255 * a * q),), width=6)
        d.polygon([(x, ps[1]), (x - 12, ps[1] + 20), (x + 12, ps[1] + 20)], fill=GOOD + (int(255 * a * q),))
        d.polygon([(x, pu[1]), (x - 12, pu[1] - 20), (x + 12, pu[1] - 20)], fill=GOOD + (int(255 * a * q),))
        label(main, 'RADIAL HEIGHT', 215, 1050, a * q, GOOD, 32, 'MontBlack', 1)
        put(main, tl('10–13 mm', 'MontBlack', 56, WHITE), 215, 1110, a * q)
    label(main, 'normal ranges  ·  Perugia et al. Injury 2014', XC, 1600, a * eo(prog(t, 8.4, 8.9)), SUB, 30, 'MontXB', 0)

def s3(t, main, glow, fx):                                     # lateral: volar tilt, then the fracture tilts dorsally
    a = win(t, 10.8, 19.8, 0.35, 0.4)
    if a <= 0: return
    p = eo(prog(t, 10.9, 11.4))
    put(main, fit('NOW THE LATERAL', 'MontBlack', 66, WHITE, 900, track=3), W / 2, 250, a * p, 1, 10 * (1 - p))
    label(main, 'volar on the left  ·  distal up', W / 2, 325, a * eo(prog(t, 11.1, 11.6)), SKY, 34, 'MontXB', 0)
    cx, cy, s = 470, 980, 1.0
    broken = t >= 15.4
    lat_view(main, glow, t, cx, cy, s, a * eo(prog(t, 11.1, 11.7)), broken, True, 15.6 if broken else 12.0)
    P = lambda q: dp(q, cx, cy, s, LW, LH)
    pointer(main, a * eo(prog(t, 11.8, 12.3)) * (0 if broken else 1), P((308, 358)), 780, 520, 'LUNATE', ICE, 30)
    if not broken:
        q = eo(prog(t, 12.6, 13.1))
        label(main, 'VOLAR TILT', 770, 1180, a * q, GOOD, 36, 'MontBlack', 1)
        put(main, tl('7–15°', 'MontBlack', 72, WHITE), 770, 1255, a * q)
        label(main, 'surface faces volarly', 770, 1320, a * q, ICE, 30, 'MontXB', 0)
        pointer(main, a * eo(prog(t, 13.2, 13.6)), P(VR), 200, 600, 'VOLAR RIM', ICE, 30)
        pointer(main, a * eo(prog(t, 13.4, 13.8)), P(DR), 800, 640, 'DORSAL RIM', ICE, 30)
    else:
        q = eo(prog(t, 15.5, 16.0))
        fx['flash'] += 0.15 * math.exp(-((t - 15.45) / 0.08) ** 2)
        label(main, 'DISPLACED:', 770, 1150, a * q, WARN, 40, 'MontBlack', 1)
        label(main, 'DORSAL TILT', 770, 1210, a * q, WARN, 40, 'MontBlack', 1)
        label(main, 'surface faces dorsally', 770, 1275, a * q, ICE, 30, 'MontXB', 0)
        pointer(main, a * eo(prog(t, 16.2, 16.6)), P((212, FY)), 230, 1330, 'VOLAR HINGE', ICE, 30)
        q2 = eo(prog(t, 17.0, 17.5))
        if q2 > 0:
            y = 1530 + 20 * (1 - q2)
            put(main, card(880, 170, outline=SKY + (140,)), XC, y, a * q2)
            label(main, 'A PLATE RESTORES THE LINES', XC, y - 30, a * q2, WHITE, 40, 'MontBlack', 1)
            label(main, 'but does it restore the wrist?', XC, y + 34, a * q2, SUB, 32, 'MontXB', 0)

def s4(t, main, glow, fx):                                     # Arora 2011
    a = win(t, 19.6, 28.6, 0.35, 0.4)
    if a <= 0: return
    label(main, 'RCT 1  ·  AGE 65+', W / 2, 255, a * eo(prog(t, 19.7, 20.2)), WHITE, 66, 'MontBlack', 2)
    label(main, '73 patients  ·  displaced, unstable  ·  plate vs cast', W / 2, 335, a * eo(prog(t, 19.9, 20.4)), SKY, 32, 'MontXB', 0)
    q = eo(prog(t, 20.4, 20.9))
    if q > 0:
        yc = 560 + 20 * (1 - q)
        put(main, card(880, 300, outline=GOOD + (160,)), XC, yc, a * q)
        label(main, 'AT 12 MONTHS', XC, yc - 100, a * q, WHITE, 40, 'MontBlack', 2)
        for i, w_ in enumerate(['PRWE', 'DASH', 'PAIN', 'MOTION']):
            qq = eo(prog(t, 20.8 + 0.25 * i, 21.2 + 0.25 * i)); x = 230 + (i % 2) * 400; yy = yc - 35 + (i // 2) * 62
            check(ImageDraw.Draw(main), x, yy, 34, GOOD, a * qq, 6)
            lab_ = tl(w_, 'MontBlack', 34, ICE); put(main, lab_, x + 40 + lab_.width / 2, yy, a * qq)
        label(main, 'no significant difference', XC, yc + 105, a * eo(prog(t, 22.0, 22.4)), GOOD, 36, 'MontBlack', 0)
    q = eo(prog(t, 22.6, 23.1))
    if q > 0:
        yc = 900 + 20 * (1 - q)
        put(main, card(880, 200, outline=SKY + (140,)), XC, yc, a * q)
        label(main, 'PLATE: BETTER X-RAY AND GRIP', XC, yc - 45, a * q, WHITE, 38, 'MontBlack', 1)
        label(main, 'earlier PRWE / DASH gain, gone by 6 months', XC, yc + 30, a * q, SUB, 30, 'MontXB', 0)
    q = eo(prog(t, 23.6, 24.1))
    if q > 0:
        yc = 1240 + 20 * (1 - q)
        put(main, card(880, 330, outline=WARN + (160,)), XC, yc, a * q)
        label(main, 'COMPLICATIONS', XC, yc - 100, a * q, WHITE, 40, 'MontBlack', 2)
        for j, (nm, v, col) in enumerate([('PLATE', 13, WARN), ('CAST', 5, GOOD)]):
            g = eio(prog(t, 24.0 + 0.4 * j, 24.7 + 0.4 * j)); yy = yc - 20 + j * 90
            label(main, nm, 190, yy, a * q, ICE, 32, 'MontBlack', 0)
            bar(main, glow, 290, yy - 26, 290 + 470 * v / 13 * g, yy + 26, col, a * q)
            if g > 0.05: label(main, f'{round(v * g)}', 840, yy, a * q, col, 48, 'MontBlack', 0)
        label(main, 'significantly more with the plate (p under 0.05)', XC, yc + 128, a * q * eo(prog(t, 24.9, 25.2)), SUB, 28, 'MontXB', 0)
    label(main, 'Arora et al.  ·  J Bone Joint Surg Am 2011', XC, 1610, a * eo(prog(t, 20.6, 21.0)), SUB, 30, 'MontXB', 0)

def s5(t, main, glow, fx):                                     # CROSSFIRE 2021 / 2022
    a = win(t, 28.4, 37.0, 0.35, 0.4)
    if a <= 0: return
    label(main, 'RCT 2  ·  CROSSFIRE', W / 2, 255, a * eo(prog(t, 28.5, 29.0)), WHITE, 66, 'MontBlack', 2)
    label(main, '166 randomised  ·  age 60+  ·  19 centres', W / 2, 335, a * eo(prog(t, 28.7, 29.2)), SKY, 32, 'MontXB', 0)
    q = eo(prog(t, 29.2, 29.7))
    if q > 0:
        yc = 610 + 20 * (1 - q)
        put(main, card(880, 360, outline=SKY + (140,)), XC, yc, a * q)
        label(main, 'PRWE AT 12 MONTHS', XC, yc - 130, a * q, WHITE, 40, 'MontBlack', 1)
        label(main, 'lower = better wrist', XC, yc - 80, a * q, SUB, 28, 'MontXB', 0)
        for j, (nm, v, col) in enumerate([('PLATE', 19.8, SKY), ('CAST', 21.5, ICE)]):
            g = eio(prog(t, 29.3 + 0.3 * j, 30.0 + 0.3 * j)); yy = yc + 5 + j * 95
            label(main, nm, 190, yy, a * q, ICE, 32, 'MontBlack', 0)
            bar(main, glow, 290, yy - 26, 290 + 440 * v / 21.5 * g, yy + 26, col, a * q)
            if g > 0.05: label(main, f'{v * g:.1f}', 830, yy, a * q, col, 46, 'MontBlack', 0)
    pk = R.eback(prog(t, 31.2, 31.7))
    if pk > 0:
        big = tl('1.7-POINT GAP', 'MontBlack', 96, WHITE)
        put(glow, big, XC, 935, a * 0.3 * clamp(pk), clamp(pk, 0, 1.2)); put(main, big, XC, 935, a * clamp(pk), clamp(pk, 0, 1.2))
        label(main, '95% CI −5.4 to 8.8  ·  not clinically important', XC, 1025, a * eo(prog(t, 31.5, 32.0)), ICE, 30, 'MontXB', 0)
    q = eo(prog(t, 32.6, 33.1))
    if q > 0:
        yc = 1210 + 20 * (1 - q)
        put(main, card(880, 170, outline=GOOD + (150,)), XC, yc, a * q)
        label(main, '24 MONTHS: STILL NO DIFFERENCE', XC, yc - 30, a * q, WHITE, 38, 'MontBlack', 1)
        label(main, 'PRWE 13.6 vs 15.8  ·  P = .50', XC, yc + 34, a * q, SUB, 30, 'MontXB', 0)
    q = eo(prog(t, 33.6, 34.1))
    if q > 0:
        yc = 1425 + 20 * (1 - q)
        put(main, card(880, 170, outline=SKY + (150,)), XC, yc, a * q)
        label(main, 'BUT PATIENTS RATED THE PLATE', XC, yc - 30, a * q, WHITE, 38, 'MontBlack', 1)
        label(main, '12-month success 89% vs 70%  ·  P = .005', XC, yc + 34, a * q, SKY, 32, 'MontBlack', 0)
    label(main, 'Lawson et al.  ·  JAMA Surg 2021 and 2022', XC, 1610, a * eo(prog(t, 29.4, 29.8)), SUB, 30, 'MontXB', 0)

TIPS = [('Measure 3 things on 2 views', 'INCLINATION · HEIGHT · VOLAR TILT', 'normal 21–25°  ·  10–13 mm  ·  7–15°'),
        ('Casting is a valid option', 'SIMILAR 12-MONTH FUNCTION IN BOTH RCTs', 'Arora 2011 (65+)  ·  CROSSFIRE 2021 (60+)'),
        ('A plate buys faster recovery', 'GRIP · ALIGNMENT · EARLY PRWE / DASH', 'complications: more in Arora, not in CROSSFIRE')]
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
        lab = fit(sub, 'MontXB', 30, ICE, 790, track=1); put(main, lab, 125 + lab.width / 2, y + 20, a * q)
        lab = fit(ref, 'MontXB', 30, SKY, 790, track=1); put(main, lab, 125 + lab.width / 2, y + 82, a * q)

def s7(t, main, glow, fx):                                     # takeaway + references
    a = win(t, 43.2, 50.0, 0.4, 0.45)
    if a <= 0: return
    label(main, 'REMEMBER', XC, 330, a * eo(prog(t, 43.3, 43.8)), SKY, 48, 'MontBlack', 14)
    p = R.eback(prog(t, 43.5, 44.1))
    big = fit('BETTER X-RAY', 'MontBlack', 112, WHITE, 880)
    put(glow, big, XC, 460, a * 0.35 * clamp(p), clamp(p, 0, 1.2)); put(main, big, XC, 460, a * clamp(p), clamp(p, 0, 1.2))
    label(main, 'is not better 1-year function at 60+', XC, 570, a * eo(prog(t, 43.9, 44.4)), GOOD, 40, 'MontBlack', 0)
    label(main, 'cast or plate: similar PRWE at 12 months', XC, 640, a * eo(prog(t, 44.2, 44.7)), ICE, 32, 'MontXB', 0)
    q = eo(prog(t, 44.6, 45.2))
    refs = ['Arora R, et al. J Bone Joint Surg Am 2011;93(23):2146–53', 'Lawson A, et al. JAMA Surg 2021;156(3):229–37',
            'Lawson A, et al. JAMA Surg 2022;157(7):563–71', 'Perugia D, et al. Injury 2014;45 Suppl 6:S21–6']
    put(main, card(880, 330, fill=(24, 44, 70, 160), outline=SKY + (80,)), XC, 910, a * q)
    for i, r_ in enumerate(refs):
        put(main, fit(r_, 'MontXB', 30, ICE, 820), XC, (814, 878, 942, 1006)[i], a * q)
    label(main, 'Save it  ·  Share it with a colleague', XC, 1240, a * eo(prog(t, 45.2, 45.8)), WHITE, 38, 'MontXB', 1)

SCENES = [s1, s2, s3, s4, s5, s6, s7]
if __name__ == '__main__':
    main_cli(TL, SCENES, hook_end=2.8, resume=3.4)
