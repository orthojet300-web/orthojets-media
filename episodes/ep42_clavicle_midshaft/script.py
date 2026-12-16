"""Orthojets EP42 - CLASSIFIED #12 - Displaced midshaft clavicle fracture: fix or sling? (Edinburgh 2A / 2B)
Sources (verified on PubMed abstracts / metadata, 2026-12-16; PubMed is the only verification source):
  Robinson CM, Goudie EB, Murray IR, et al. Open reduction and plate fixation versus nonoperative treatment for displaced
    midshaft clavicular fractures: a multicenter, randomized, controlled trial. J Bone Joint Surg Am 2013;95(17):1576-84.
    PMID 24005198, doi 10.2106/JBJS.L.00307.
    200 patients aged 16-60 randomized. Nonunion 1 (plate) vs 16 (nonoperative), RR 0.07, p = 0.007. One year DASH 3.4 vs
    6.1 (p = 0.04), Constant 92.0 vs 87.8 (p = 0.01). Nonunions excluded: no significant difference in Constant or DASH at
    any time point. Plate costs more, implant-related complications. Results do not support routine primary plating.
  Robinson CM. Fractures of the clavicle in the adult. Epidemiology and classification. J Bone Joint Surg Br
    1998;80(3):476-84. PMID 9619941, doi 10.1302/0301-620x.80b3.8079.
    1000 consecutive fractures, Edinburgh. Undisplaced diaphyseal (type 2A) usually benign prognosis. Displaced
    diaphyseal (type 2B): higher incidence of complications of union; the extent of comminution in type 2B was a risk
    factor for delayed union and nonunion.
  Murray IR, Foster CJ, Eros A, Robinson CM. Risk factors for nonunion after nonoperative treatment of displaced midshaft
    fractures of the clavicle. J Bone Joint Surg Am 2013;95(13):1153-8. PMID 23824382, doi 10.2106/JBJS.K.01275.
    941 fractures followed to union or nonunion; 125 (13.3%) nonunion in patients 18+. Multivariate: smoking OR 3.76,
    comminution OR 1.75, displacement OR 1.17. Operate on all: 7.5 procedures to prevent one nonunion; only those with a
    predicted probability of 40% or more: 1.7.
  Ahrens PM, Garlick NI, Barber J, Tims EM; Clavicle Trial Collaborative Group. The Clavicle Trial. J Bone Joint Surg Am
    2017;99(16):1345-1354. PMID 28816894, doi 10.2106/JBJS.16.01112.
    301 adults, ORIF vs nonoperative. Nonunion at 9 months 0.8% vs 11% (p under 0.001); DASH, Constant and satisfaction
    better with ORIF at 6 weeks and 3 months.
  Ban I, Kristensen MT, Barfod KW, et al. Bone Joint J 2021;103-B(4):762-768. PMID 33789482,
    doi 10.1302/0301-620X.103B4.BJJ-2020-1636.R1. 120 adults RCT. DASH better at 6 weeks with surgery, no difference at 12
    months. Secondary surgery 26% in both groups (nonunion in the nonoperative group, mostly implant irritation after surgery).
  Hill JM, McGuire MH, Crosby LA. J Bone Joint Surg Br 1997;79(4):537-9. PMID 9250733, doi 10.1302/0301-620x.79b4.7529.
    52 completely displaced middle-third fractures: initial shortening of 20 mm or more associated with nonunion.
  Malik SS, Tahir M, Jordan RW, et al. J Shoulder Elbow Surg 2019;28(8):1626-1638. PMID 30929954,
    doi 10.1016/j.jse.2018.12.017. Systematic review, 16 studies, nonoperative: no significant association between
    shortening and nonunion or shoulder scores.
  Hillen RJ, Burger BJ, Poll RG, de Gast A, Robinson CM. Malunion after midshaft clavicle fractures in adults. Acta Orthop
    2010;81(3):273-9. PMID 20367423, PMC2876826, doi 10.3109/17453674.2010.480939 (full text read).
    69-82% of clavicle fractures are midshaft; about 73% of midshaft fractures are displaced. Sternocleidomastoid pulls the
    medial fragment up and back; pectoralis major, deltoid and gravity pull the lateral fragment down and forward;
    shortening from the medial pull. Figure-of-eight bandage: less comfortable, no advantage over a simple sling.
  Ropars M, Thomazeau H, Huten D. Clavicle fractures. Orthop Traumatol Surg Res 2017;103(1S):S53-S59. PMID 28043849,
    doi 10.1016/j.otsr.2016.11.007. Regular surgical indications: shoulder impaction, floating shoulder, open fracture or
    fracture with neurovascular complications.
  Diagram: right shoulder girdle, AP view (patient's right = viewer's left: humerus on the left, manubrium on the right).
  ~4.4 px per mm. Medial fragment pivots up at the SC joint; the lateral fragment moves with the scapula and arm (down and
  medially, overlap ~18 mm). Schematic, labelled.
"""
import os, sys, math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageChops
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'kit'))
from ep_common import *

TL = Timeline(50.0, [(9.8, 1.6), (13.7, 0.8), (15.9, 0.8), (18.6, 1.2), (27.6, 1.6), (35.8, 1.5), (42.2, 1.4),
                     (48.8, 0.8)])
XC = 510
XRAY = (170, 210, 242)
METAL = (214, 224, 236)

def catmull(pts, n=10, closed=True):
    P = pts + pts[:3] if closed else [pts[0]] + pts + [pts[-1], pts[-1]]
    out = []
    for i in (range(len(pts)) if closed else range(len(pts) - 1)):
        if closed: p0, p1, p2, p3 = pts[i - 1], P[i], P[i + 1], P[i + 2]
        else: p0, p1, p2, p3 = P[i], P[i + 1], P[i + 2], P[i + 3]
        for k in range(n):
            t = k / n; t2, t3 = t * t, t ** 3
            out.append(tuple(0.5 * (2 * p1[j] + (-p0[j] + p2[j]) * t + (2 * p0[j] - 5 * p1[j] + 4 * p2[j] - p3[j]) * t2 +
                                    (-p0[j] + 3 * p1[j] - 3 * p2[j] + p3[j]) * t3) for j in range(2)))
    if not closed: out.append(pts[-1])
    return out

# ------------------------------------------------------------------ right shoulder girdle, AP (canvas DW x DH)
DW, DH = 1000, 800
# clavicle: centre line (lateral -> medial) with the local width
CLAV = [(228, 258, 40), (250, 258, 54), (330, 254, 54), (430, 262, 50), (545, 290, 50), (660, 326, 54), (755, 358, 66),
        (812, 378, 86), (838, 388, 84)]
def clav_outline():
    P = np.array([(x, y) for x, y, w in CLAV], float); T = np.gradient(P, axis=0)
    T /= np.linalg.norm(T, axis=1)[:, None]; N = np.stack([-T[:, 1], T[:, 0]], 1); w = np.array([c[2] for c in CLAV])[:, None] / 2
    return [tuple(p) for p in P + N * w] + [tuple(p) for p in (P - N * w)[::-1]]
def clav_c(x):
    xs = [c[0] for c in CLAV]; return float(np.interp(x, xs, [c[1] for c in CLAV]))
FXL = [(574, 200), (566, 262), (548, 272), (556, 290), (534, 300), (520, 380)]        # oblique, slightly jagged fracture line
MANUB = [(868, 372), (900, 352), (950, 368), (1010, 376), (1010, 620), (930, 610), (905, 540), (884, 470), (864, 420)]
ACROM = [(112, 250), (150, 234), (205, 234), (218, 250), (216, 282), (180, 292), (128, 288), (108, 272)]
HUM = [(206, 322), (252, 336), (284, 376), (292, 424), (278, 468), (248, 498), (222, 528), (208, 590), (204, 680), (202, 840),
       (128, 840), (128, 680), (122, 590), (104, 520), (84, 460), (76, 404), (86, 362), (112, 346), (138, 352), (160, 340)]
SPINE = [(196, 262), (262, 300), (340, 344), (440, 392), (540, 424), (630, 438)]
GLEN = [(304, 340), (332, 332), (356, 372), (372, 420), (366, 470), (350, 520), (322, 528), (302, 512), (310, 470), (314, 420), (308, 372)]
CORAC = [(392, 372), (350, 352), (306, 352), (280, 370), (286, 392), (326, 396), (366, 412), (404, 410)]
SCAP = [(344, 380), (420, 352), (520, 340), (596, 322), (622, 342), (640, 470), (646, 640), (610, 840), (520, 840), (450, 690),
        (398, 590), (350, 520), (362, 450)]
RIB1 = [(880, 452), (800, 440), (716, 400), (680, 340), (706, 280), (790, 236), (900, 214), (1030, 206)]
RIB2 = [(890, 560), (790, 566), (680, 520), (612, 430), (606, 340), (660, 262), (780, 196), (900, 160), (1030, 146)]

def poly_mask(pts, smooth=True, w=DW, h=DH, SS=2):
    big = Image.new('L', (w * SS, h * SS)); d = ImageDraw.Draw(big)
    d.polygon([(x * SS, y * SS) for x, y in (catmull(pts, 8) if smooth else pts)], fill=255)
    return big.resize((w, h), Image.LANCZOS)

def stroke_mask(pts, wd, w=DW, h=DH, SS=2):
    big = Image.new('L', (w * SS, h * SS)); d = ImageDraw.Draw(big)
    q = [(x * SS, y * SS) for x, y in catmull(pts, 14, closed=False)]
    for x, y in q: d.ellipse((x - wd * SS / 2, y - wd * SS / 2, x + wd * SS / 2, y + wd * SS / 2), fill=255)
    d.line(q, fill=255, width=int(wd * SS), joint='curve')
    return big.resize((w, h), Image.LANCZOS)

PIV = (838, 388)                                                        # SC joint: pivot of the medial fragment
SHIFT, ROT = (78, 62), 8.5                                              # lateral fragment + arm (px); medial fragment (deg)

def edge_fade(im, left=60, right=70, top=40, bottom=190):
    yy, xx = np.mgrid[0:DH, 0:DW].astype(np.float32)
    f = np.clip(xx / left, 0, 1) * np.clip((DW - xx) / right, 0, 1) * np.clip(yy / top, 0, 1) * np.clip((DH - yy) / bottom, 0, 1)
    im = im.copy(); im.putalpha(Image.fromarray((np.asarray(im.getchannel('A'), np.float32) * f).astype(np.uint8))); return im

def build():
    cl = poly_mask(clav_outline())
    lat = poly_mask([(-20, 100), (574, 100)] + FXL + [(520, 600), (-20, 600)], smooth=False)
    ml, mm = ImageChops.multiply(cl, lat), ImageChops.multiply(cl, ImageChops.invert(lat))
    stat = Image.new('RGBA', (DW, DH))
    ribs = ImageChops.lighter(stroke_mask(RIB1, 34), stroke_mask(RIB2, 34))
    stat.alpha_composite(bone_xray(ribs, XRAY, alpha=0.22, seed=11))
    stat.alpha_composite(bone_xray(poly_mask(MANUB), XRAY, alpha=0.80, seed=12))
    mob = Image.new('RGBA', (DW, DH))
    mob.alpha_composite(bone_xray(poly_mask(SCAP), XRAY, alpha=0.34, seed=13))
    mob.alpha_composite(bone_xray(stroke_mask(SPINE, 26), XRAY, alpha=0.34, seed=19))
    mob.alpha_composite(bone_xray(poly_mask(GLEN), XRAY, alpha=0.55, seed=14))
    mob.alpha_composite(bone_xray(poly_mask(CORAC), XRAY, alpha=0.62, seed=15))
    mob.alpha_composite(bone_xray(poly_mask(HUM), XRAY, alpha=0.86, seed=16))
    mob.alpha_composite(bone_xray(poly_mask(ACROM), XRAY, alpha=0.86, seed=17))
    whole = bone_xray(cl, XRAY, alpha=1.0, seed=18)
    L, M = bone_xray(ml, XRAY, alpha=1.0, seed=18), bone_xray(mm, XRAY, alpha=1.0, seed=18)
    ln = Image.new('L', (DW * 2, DH * 2)); ImageDraw.Draw(ln).line([(x * 2, y * 2) for x, y in FXL], fill=255, width=13, joint='curve')
    ln = ImageChops.multiply(ln.resize((DW, DH), Image.LANCZOS), cl.filter(ImageFilter.MaxFilter(3)))
    line = Image.new('RGBA', (DW, DH), (22, 34, 54, 0)); line.putalpha(ln)
    return stat, mob, whole, L, M, line, ml, mm

STAT, MOB, WHOLE, CL_L, CL_M, FLINE, ML, MM = build()

# comminution: three cortical fragments lying between the displaced ends (final-position coordinates)
FRAG = [[(530, 252), (572, 238), (604, 262), (580, 286), (544, 280)], [(586, 298), (636, 290), (648, 316), (606, 330)],
        [(520, 296), (556, 300), (562, 326), (530, 334)]]
FRAGL = []
for i_, f_ in enumerate(FRAG):
    m_ = poly_mask(f_, smooth=False); o_ = Image.new('RGBA', (DW, DH), (14, 26, 46, 0)); o_.putalpha(m_.filter(ImageFilter.MaxFilter(9)))
    o_.alpha_composite(bone_xray(m_, (200, 226, 248), alpha=1.0, seed=30 + i_)); FRAGL.append(o_)

# superior plate on the reduced clavicle (precontoured, 8 holes)
def build_plate():
    xs = np.linspace(352, 742, 40)
    def top(x): return clav_c(x) - float(np.interp(x, [c[0] for c in CLAV], [c[2] for c in CLAV])) / 2
    out = Image.new('RGBA', (DW, DH))
    scr = Image.new('L', (DW * 2, DH * 2)); ds = ImageDraw.Draw(scr)
    hx = [372, 422, 472, 520, 580, 628, 676, 724]
    for x in hx:
        if x in (520, 580): continue
        y = top(x); sl = (top(x + 10) - top(x - 10)) / 20; n = np.array([-sl, 1.0]); n /= np.linalg.norm(n)
        ln = float(np.interp(x, [c[0] for c in CLAV], [c[2] for c in CLAV])) + 10
        a = np.array([x, y]); b = a + n * ln
        ds.line([tuple(a * 2), tuple(b * 2)], fill=255, width=14)
        u = np.array([n[1], -n[0]])
        for k in range(1, int(ln / 7)):
            c = a + n * k * 7; ds.line([tuple((c - u * 6) * 2), tuple((c + u * 6) * 2)], fill=255, width=5)
    out.alpha_composite(volume(scr.resize((DW, DH), Image.LANCZOS), (150, 168, 190), 0.95, r=3))
    pm = stroke_mask([(float(x), top(x) - 7) for x in xs[::3]], 17)
    out.alpha_composite(volume(pm, METAL, 1.0, r=5, relief=0.9))
    d = ImageDraw.Draw(out)
    hd = Image.new('L', (DW * 2, DH * 2)); dh = ImageDraw.Draw(hd)
    for x in hx:
        if x in (520, 580): continue
        y = top(x) - 16; dh.ellipse(((x - 9) * 2, (y - 5) * 2, (x + 9) * 2, (y + 5) * 2), fill=255)
    out.alpha_composite(volume(hd.resize((DW, DH), Image.LANCZOS), (190, 204, 222), 1.0, r=3))
    return out
PLATE = build_plate()

def moved(im, d): 
    o = Image.new('RGBA', im.size); o.paste(im, (int(round(SHIFT[0] * d)), int(round(SHIFT[1] * d)))); return o
def lat_pt(p, d): return p[0] + SHIFT[0] * d, p[1] + SHIFT[1] * d
def med_pt(p, d):
    a = math.radians(ROT * d); x, y = p[0] - PIV[0], p[1] - PIV[1]
    return PIV[0] + x * math.cos(a) - y * math.sin(a), PIV[1] + x * math.sin(a) + y * math.cos(a)

_gc = {}
def girdle_img(d, line, frag, hl, plate, box, s):
    key = (round(d, 2), round(line, 1), round(frag, 1), round(hl, 1), round(plate, 1), box, round(s, 3))
    if key in _gc: return _gc[key]
    if len(_gc) > 40: _gc.clear()
    d = round(d, 2)
    out = STAT.copy(); out.alpha_composite(moved(MOB, d))
    bone = Image.new('RGBA', (DW, DH))
    if d < 0.005 and line <= 0: bone.alpha_composite(WHOLE)
    else:
        M = CL_M.rotate(-ROT * d, Image.BICUBIC, center=PIV); L = moved(CL_L, d)
        if d < 0.005: bone.alpha_composite(WHOLE)
        else: bone.alpha_composite(M); bone.alpha_composite(L)
        if d < 0.3 and line > 0:
            f = FLINE.copy(); f.putalpha(f.getchannel('A').point(lambda v: int(v * line * (1 - d / 0.3)))); bone.alpha_composite(f)
    if frag > 0:
        for i, F in enumerate(FRAGL):
            g = F.copy(); g.putalpha(g.getchannel('A').point(lambda v: int(v * frag))); bone.alpha_composite(g)
    if hl > 0:
        t = Image.new('RGBA', (DW, DH), SKY + (0,)); t.putalpha(bone.getchannel('A').point(lambda v: int(v * 0.34 * hl))); bone.alpha_composite(t)
    if plate > 0:
        g = PLATE.copy(); g.putalpha(g.getchannel('A').point(lambda v: int(v * plate))); bone.alpha_composite(g)
    out.alpha_composite(drop_shadow(bone, dx=8, dy=14, blur=12, opacity=0.6))
    if box:
        out = out.crop(box); w, h = out.size
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32); e = 34.0
        f = np.clip(np.minimum(np.minimum(xx, w - xx), np.minimum(yy, h - yy)) / e, 0, 1)
        out.putalpha(Image.fromarray((np.asarray(out.getchannel('A'), np.float32) * f).astype(np.uint8)))
    else: out = edge_fade(out)
    _gc[key] = out.resize((int(out.width * s), int(out.height * s)), Image.LANCZOS)
    return _gc[key]

def girdle(main, cx, cy, s, a, d=0.0, line=0.0, frag=0.0, hl=0.0, plate=0.0, box=None):
    if a > 0: put(main, girdle_img(d, line, frag, hl, plate, box, s), cx, cy, a)
def wp(q, cx, cy, s): return cx - DW * s / 2 + q[0] * s, cy - DH * s / 2 + q[1] * s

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

def force(main, glow, a, p0, p1, col, w=12):
    """thick force arrow from p0 to p1"""
    if a <= 0: return
    p0, p1 = np.array(p0, float), np.array(p1, float); u = (p1 - p0) / np.linalg.norm(p1 - p0); n = np.array([-u[1], u[0]])
    lay = aa_image(W, H); d = ImageDraw.Draw(lay); c = col + (int(245 * a),); hb = p1 - u * 34
    d.line([tuple(p0), tuple(hb)], fill=c, width=w)
    d.polygon([tuple(p1), tuple(hb + n * 23), tuple(hb - n * 23)], fill=c)
    main.alpha_composite(drop_shadow(lay, 5, 8, 6, 0.5))

def title(main, txt, sub, a, t, t0, col=WHITE, size=72):
    p = eo(prog(t, t0, t0 + 0.5))
    put(main, fit(txt, 'MontBlack', size, col, 850, track=2), XC, 250, a * p, 1, 10 * (1 - p))
    put(main, fit(sub, 'MontXB', 33, SKY, 850), XC, 328, a * eo(prog(t, t0 + 0.2, t0 + 0.7)))

# ------------------------------------------------------------------ scenes
def s1(t, main, glow, fx):                                     # HOOK / cover
    a = win(t, 0, 3.4, 0.0, 0.4)
    if a <= 0: return
    put(main, pill('CLASSIFIED  #12', 'MontXB', 34, NAVY, SKY + (255,), h=70), XC, 400, a * eo(prog(t, 0.0, 0.3)))
    q = eo(prog(t, 0.0, 0.25))
    put(main, fit('Displaced midshaft clavicle:', 'MontXB', 52, ICE, 860), XC, 495, a * q)
    p = R.eback(prog(t, 0.05, 0.5))
    k1 = fit('FIX OR SLING?', 'MontBlack', 130, WHITE, 890)
    put(glow, k1, XC, 625, a * 0.3 * clamp(p), clamp(p, 0, 1.2)); put(main, k1, XC, 625, a * clamp(p), clamp(p, 0, 1.2))
    fx['flash'] += 0.2 * math.exp(-((t - 0.45) / 0.08) ** 2)
    q2 = eo(prog(t, 0.5, 1.0))
    put(main, pill('NONUNIONS: NON-OP 16, PLATE 1', 'MontBlack', 36, NAVY, WARN + (255,), h=80), XC, 768 + 20 * (1 - q2), a * q2)
    girdle(main, XC, 1190, 0.88, a * eo(prog(t, 0.0, 0.3)), d=eio(prog(t, 0.35, 1.2)), line=1.0, hl=0.8)

def s2(t, main, glow, fx):                                     # deforming forces
    a = win(t, 3.3, 11.2, 0.35, 0.4)
    if a <= 0: return
    title(main, 'WHY IT SHORTENS', 'right shoulder  ·  AP view  ·  deforming forces', a, t, 3.4)
    cx, cy, s = XC, 860, 0.88
    d = eio(prog(t, 5.0, 6.4))
    girdle(main, cx, cy, s, a * eo(prog(t, 3.6, 4.3)), d=d, line=eo(prog(t, 4.4, 4.8)), hl=0.5)
    P = lambda q: wp(q, cx, cy, s)
    b = 1 - eo(prog(t, 4.9, 5.3))
    pointer(main, a * b * eo(prog(t, 3.9, 4.3)), P((430, 262)), 330, 560, 'CLAVICLE', ICE, 32)
    q = eo(prog(t, 5.2, 5.7))
    m0 = P(med_pt((640, 300), d))
    force(main, glow, a * q, (m0[0], m0[1] - 14), (m0[0] - 4, m0[1] - 150), SKY)
    put(main, fit('STERNOCLEIDOMASTOID', 'MontBlack', 34, SKY, 470), 700, 500, a * q)
    label(main, 'medial fragment: up + back', 700, 545, a * q, ICE, 30, 'MontXB', 0)
    q = eo(prog(t, 6.2, 6.7))
    l0 = P(lat_pt((330, 290), d))
    force(main, glow, a * q, (l0[0], l0[1] + 20), (l0[0], l0[1] + 125), WARN)
    put(main, card(640, 150, fill=(20, 36, 58, 235), outline=WARN + (170,)), 610, 1170, a * q)
    put(main, fit('ARM WEIGHT, DELTOID, PEC MAJOR', 'MontBlack', 34, WARN, 600), 610, 1146, a * q)
    label(main, 'lateral fragment: down + forward', 610, 1196, a * q, ICE, 30, 'MontXB', 0)
    q = eo(prog(t, 7.4, 7.9))
    if q > 0:                                                   # overlap = shortening
        x0, x1 = P(med_pt((536, 290), 1))[0], P(lat_pt((560, 290), 1))[0]; y = P((0, 420))[1]
        lay = aa_image(W, H); dd = ImageDraw.Draw(lay); c = WHITE + (int(240 * a * q),)
        for x in (x0, x1): dd.line([(x, y - 70), (x, y + 18)], fill=c, width=4)
        dd.line([(x0, y), (x1, y)], fill=c, width=6)
        main.alpha_composite(lay)
        pl = pill('SHORTENING', 'MontBlack', 30, NAVY, (255, 255, 255, 255), padx=18, h=54)
        put(main, pl, (x0 + x1) / 2 + 90, y + 58, a * q)
    q = eo(prog(t, 8.3, 8.8))
    if q > 0:
        y = 1440 + 20 * (1 - q)
        put(main, card(880, 210, outline=SKY + (140,)), XC, y, a * q)
        label(main, '69–82% ARE MIDSHAFT', XC, y - 45, a * q, WHITE, 46, 'MontBlack', 0)
        label(main, 'and about 73% of those are displaced', XC, y + 30, a * q, ICE, 34, 'MontXB', 0)
    label(main, 'Hillen et al. Acta Orthop 2010 (review)', XC, 1600, a * eo(prog(t, 5.4, 5.9)), SUB, 30, 'MontXB', 0)

TYPES = [('TYPE 2A', 'UNDISPLACED', 'usually a benign prognosis: sling', GOOD),
         ('TYPE 2B', 'DISPLACED', 'more union complications: fix or sling?', SKY),
         ('TYPE 2B, MULTIPLE FRAGMENTS', 'COMMINUTED', 'risk factor for delayed union + nonunion', WARN)]
def s3(t, main, glow, fx):                                     # Edinburgh classification, type by type
    a = win(t, 11.0, 19.8, 0.35, 0.4)
    if a <= 0: return
    title(main, 'EDINBURGH TYPE 2', 'shaft fractures  ·  displacement, then comminution', a, t, 11.1)
    T = [11.7, 13.8, 16.0]
    k = 0 if t < T[1] else (1 if t < T[2] else 2)
    d = eio(prog(t, T[1], T[1] + 0.8)); fr = eo(prog(t, T[2] + 0.1, T[2] + 0.6))
    girdle(main, XC, 760, 0.88, a * eo(prog(t, 11.2, 11.8)), d=d, line=eo(prog(t, 11.8, 12.2)), frag=fr, hl=0.35)
    z, nm, sub, col = TYPES[k]
    q = eo(prog(t, T[k] + 0.2, T[k] + 0.6))
    y = 1270
    put(main, card(880, 270, outline=col + (210,)), XC, y + 10 * (1 - q), a * q)
    put(main, fit(z, 'MontBlack', 44, col, 840, track=2), XC, y - 80, a * q)
    put(main, fit(nm, 'MontBlack', 58, WHITE, 840), XC, y - 8, a * q)
    put(main, fit(sub, 'MontXB', 34, ICE, 840), XC, y + 74, a * q)
    for i in range(3):                                          # progress chips
        on = i == k; c = TYPES[i][3]
        put(main, pill(['2A', '2B', 'COMMINUTED'][i], 'MontBlack', 30, NAVY if on else ICE, c + (255,) if on else (44, 70, 102, 255), padx=40, h=62),
            XC + (-300, -115, 170)[i], 1465, a * eo(prog(t, 11.6, 12.0)))
    label(main, '1,000 consecutive fractures  ·  Robinson, JBJS Br 1998', XC, 1600, a * eo(prog(t, 11.6, 12.1)), SUB, 30, 'MontXB', 0)

BOX = (300, 120, 860, 520)
def s4(t, main, glow, fx):                                     # the RCTs
    a = win(t, 19.6, 28.4, 0.35, 0.4)
    if a <= 0: return
    title(main, 'NON-OP VS PLATE', 'RCT  ·  200 patients  ·  age 16–60  ·  displaced', a, t, 19.7)
    for j, (x, nm, n_, col) in enumerate([(285, 'NON-OP', 16, WARN), (735, 'PLATE', 1, GOOD)]):
        q = eo(prog(t, 20.2 + 0.3 * j, 20.7 + 0.3 * j)); y = 600 + 20 * (1 - q)
        put(main, card(430, 470, outline=col + (180,)), x, y, a * q)
        girdle(main, x, y - 70, 0.72, a * q, d=0.0 if j else 1.0, line=0.7, plate=1.0 if j else 0.0, box=BOX, hl=0.0)
        label(main, nm, x, y - 195, a * q, col, 40, 'MontBlack', 2)
        g = eio(prog(t, 20.9 + 0.2 * j, 21.6 + 0.2 * j))
        label(main, f'{max(1, round(n_ * g)) if g > 0 else 0}', x, y + 125, a * q, col, 104, 'MontBlack', 0)
        label(main, 'nonunions' if n_ > 1 else 'nonunion', x, y + 200, a * q, ICE, 32, 'MontXB', 0)
    q = eo(prog(t, 22.2, 22.7))
    if q > 0:
        y = 955 + 20 * (1 - q)
        put(main, card(880, 190, outline=SKY + (140,)), XC, y, a * q)
        label(main, 'DASH AT 1 YEAR:  6.1  VS  3.4', XC, y - 34, a * q, WHITE, 46, 'MontBlack', 0)
        label(main, 'non-op vs plate  ·  lower is better  ·  p = 0.04', XC, y + 38, a * q, ICE, 32, 'MontXB', 0)
    q = eo(prog(t, 23.7, 24.2))
    if q > 0:
        y = 1180 + 20 * (1 - q)
        put(main, card(880, 210, fill=(28, 70, 66, 190), outline=GOOD + (200,)), XC, y, a * q)
        label(main, 'TAKE OUT THE NONUNIONS:', XC, y - 44, a * q, GOOD, 42, 'MontBlack', 0)
        label(main, 'no significant difference in function', XC, y + 32, a * q, WHITE, 38, 'MontBlack', 0)
    q = eo(prog(t, 25.2, 25.7))
    if q > 0:
        y = 1400 + 20 * (1 - q)
        put(main, card(880, 180, outline=SKY + (140,)), XC, y, a * q)
        put(main, fit('CLAVICLE TRIAL (301): NONUNION 11% VS 0.8%', 'MontBlack', 36, WHITE, 850), XC, y - 34, a * q)
        label(main, 'at 9 months; better early scores with a plate', XC, y + 34, a * q, ICE, 31, 'MontXB', 0)
    put(main, fit('Robinson et al. JBJS Am 2013  ·  Ahrens et al. JBJS Am 2017', 'MontXB', 30, SUB, 870), XC, 1600, a * eo(prog(t, 20.6, 21.0)))

def s5(t, main, glow, fx):                                     # who will not unite
    a = win(t, 28.2, 36.6, 0.35, 0.4)
    if a <= 0: return
    title(main, 'WHO WON’T UNITE?', '941 displaced, non-op  ·  age 18+: 13.3% nonunion', a, t, 28.3)
    q = eo(prog(t, 28.6, 29.1))
    girdle(main, XC, 495, 0.86, a * q, d=1.0, line=1, frag=1.0, hl=0.4, box=(270, 150, 880, 480))
    q = eo(prog(t, 29.0, 29.5))
    if q > 0:
        yc = 855 + 20 * (1 - q)
        put(main, card(880, 400, outline=SKY + (140,)), XC, yc, a * q)
        label(main, 'ODDS RATIO FOR NONUNION', XC, yc - 145, a * q, WHITE, 38, 'MontBlack', 1)
        for j, (nm, v, col) in enumerate([('SMOKING', 3.76, WARN), ('COMMINUTION', 1.75, SKY), ('DISPLACEMENT', 1.17, SKY)]):
            g = eio(prog(t, 29.4 + 0.35 * j, 30.1 + 0.35 * j)); yy = yc - 55 + j * 95
            nl = tl(nm, 'MontBlack', 30, ICE); put(main, nl, 100 + nl.width / 2 - 15, yy, a * q)
            if j < 2: bar(main, glow, 400, yy - 27, 400 + 400 * v / 3.76 * g, yy + 27, col, a * q)
            else: put(main, fit('also significant', 'MontXB', 30, SUB, 400), 600, yy, a * q * g)
            if g > 0.6: label(main, f'{v:.2f}', 875, yy, a * q, col, 42, 'MontBlack', 0)
    q = eo(prog(t, 31.6, 32.1))
    if q > 0: put(main, fit('ESTIMATED PLATES TO PREVENT 1 NONUNION', 'MontBlack', 36, WHITE, 880), XC, 1118, a * q)
    for j, (x, hd_, v, sub, col, n_) in enumerate([(285, 'FIX EVERYONE', '7.5', 'all displaced', WARN, 7.5),
                                                   (735, 'FIX SELECTED', '1.7', 'predicted risk 40%+', GOOD, 1.7)]):
        q = eo(prog(t, 31.9 + 1.0 * j, 32.4 + 1.0 * j))
        if q <= 0: continue
        y = 1330 + 20 * (1 - q)
        put(main, card(430, 340, outline=col + (190,)), x, y, a * q)
        label(main, hd_, x, y - 125, a * q, col, 38, 'MontBlack', 0)
        label(main, v, x, y - 35, a * q, WHITE, 104, 'MontBlack', 0)
        lay = aa_image(W, H); dd = ImageDraw.Draw(lay)
        m = math.ceil(n_); x0 = x - (m - 1) * 23
        for i in range(m):                                      # one mini plate per operation
            f = min(1, n_ - i); X = x0 + i * 46
            dd.rounded_rectangle((X - 16, y + 46, X + 16, y + 84), 8, outline=col + (int(230 * a * q),), width=3)
            dd.rectangle((X - 12, y + 80 - 30 * f, X + 12, y + 80), fill=col + (int(230 * a * q),))
        main.alpha_composite(lay)
        label(main, sub, x, y + 130, a * q, ICE, 30, 'MontXB', 0)
    label(main, 'Murray et al. J Bone Joint Surg Am 2013', XC, 1600, a * eo(prog(t, 29.2, 29.6)), SUB, 30, 'MontXB', 0)

TIPS = [('20 mm shortening: debated', ['Linked to nonunion in 1 series (n = 52),', 'no significant link in a 16-study review;', 'some still fix over 1.5 cm if young + active'], 'Hill 1997  ·  Malik 2019  ·  Ropars 2017'),
        ('Simple sling, no figure-of-8', ['Figure-of-8 bandage: less comfortable,', 'no advantage over a simple sling'], 'Hillen 2010 (review)'),
        ('Warn: second surgery 26%', ['Both arms of 1 RCT (120 adults): mostly', 'nonunion (non-op), implant irritation (plate)'], 'Ban 2021')]
def s6(t, main, glow, fx):
    a = win(t, 36.4, 43.0, 0.4, 0.4)
    if a <= 0: return
    label(main, 'TIPS  &  TRICKS', XC, 290, a * eo(prog(t, 36.5, 37.0)), SKY, 56, 'MontBlack', 6)
    for i, (h_, sub, ref) in enumerate(TIPS):
        t0 = 37.0 + 1.6 * i; q = eo(prog(t, t0, t0 + 0.5))
        if q <= 0: continue
        y = 560 + i * 365 + 30 * (1 - q)
        put(main, card(880, 325), XC, y, a * q)
        nm = tl(f'0{i + 1}', 'MontBlack', 60, SKY); put(main, nm, 940 - nm.width / 2, y - 95, a * q)
        lab = fit(h_, 'MontBlack', 44, WHITE, 690); put(main, lab, 90 + lab.width / 2, y - 92, a * q)
        for j, l_ in enumerate(sub):
            lab = fit(l_, 'MontXB', 34, ICE, 830); put(main, lab, 90 + lab.width / 2, y - (34 if len(sub) > 2 else 16) + 46 * j, a * q)
        lab = fit(ref, 'MontXB', 30, SKY, 790, track=1); put(main, lab, 90 + lab.width / 2, y + 110, a * q)

def s7(t, main, glow, fx):                                     # takeaway + references
    a = win(t, 42.8, 50.0, 0.4, 0.45)
    if a <= 0: return
    label(main, 'REMEMBER', XC, 300, a * eo(prog(t, 42.9, 43.4)), SKY, 48, 'MontBlack', 14)
    p = R.eback(prog(t, 43.1, 43.7))
    big = fit('DON’T PLATE THEM ALL', 'MontBlack', 100, WHITE, 880)
    put(glow, big, XC, 415, a * 0.35 * clamp(p), clamp(p, 0, 1.2)); put(main, big, XC, 415, a * clamp(p), clamp(p, 0, 1.2))
    put(main, fit('sling: a valid option, most unite', 'MontBlack', 42, GOOD, 860), XC, 515, a * eo(prog(t, 43.5, 44.0)))
    put(main, fit('smoker, comminuted: discuss a plate', 'MontBlack', 42, SKY, 860), XC, 585, a * eo(prog(t, 43.8, 44.3)))
    put(main, fit('open, neurovascular, floating shoulder: surgery', 'MontBlack', 38, WARN, 870), XC, 655, a * eo(prog(t, 44.1, 44.6)))
    q = eo(prog(t, 44.4, 45.0))
    refs = ['Robinson CM, et al. JBJS Am 2013;95:1576–84', 'Robinson CM. JBJS Br 1998;80:476–84',
            'Murray IR, et al. JBJS Am 2013;95:1153–8', 'Ahrens PM, et al. JBJS Am 2017;99:1345–54',
            'Ban I, et al. Bone Joint J 2021;103-B:762–8', 'Malik SS, et al. J Shoulder Elbow Surg 2019;28:1626–38',
            'Hill JM, et al. JBJS Br 1997;79:537–9', 'Hillen RJ, et al. Acta Orthop 2010;81:273–9',
            'Ropars M, et al. Orthop Traumatol Surg Res 2017;103']
    put(main, card(880, 650, fill=(24, 44, 70, 160), outline=SKY + (80,)), XC, 1070, a * q)
    for i, r_ in enumerate(refs):
        put(main, fit(r_, 'MontXB', 30, ICE, 815), XC, 798 + i * 68, a * q)
    label(main, 'Save it  ·  Share it with a colleague', XC, 1480, a * eo(prog(t, 45.0, 45.6)), WHITE, 38, 'MontXB', 1)

SCENES = [s1, s2, s3, s4, s5, s6, s7]
if __name__ == '__main__':
    main_cli(TL, SCENES, hook_end=2.8, resume=3.4)
