"""Orthojets EP50 - CLASSIFIED #14 - Displaced olecranon fracture, age 75+: fix or sling? Mayo types I-III
Sources (verified on PubMed abstracts / metadata, 2026-12-26; PubMed is the only verification source):
  Duckworth AD, Clement ND, McEachan JE, White TO, Court-Brown CM, McQueen MM. Prospective randomised trial of
    non-operative versus operative management of olecranon fractures in the elderly. Bone Joint J 2017;99-B(7):964-72.
    PMID 28663405, doi 10.1302/0301-620X.99B7.BJJ-2016-1112.R2. Age 75 or over, acute isolated displaced fractures.
    19 randomised: non-op 8, operative 11 (tension-band wiring 9, plate 2). Stopped early: complications 9 of 11 (81.8%)
    in the operative group, considered unacceptable. DASH at 1 year 23 non-op vs 22 operative (p = 0.763); no difference
    at any time; no difference in Broberg-Morrey or Mayo Elbow Score. Non-inferiority cannot be proved (stopped early).
  Joshi MA, Le M, Campbell R, et al. Surgery for Olecranon Fractures in the Elderly (SOFIE): results of the SOFIE
    randomized controlled trial. J Bone Joint Surg Am 2025;107(5):452-8. PMID 39787259, doi 10.2106/JBJS.24.00655.
    24 hospitals, Australia + New Zealand; age 75 or over, acute (within 14 days), displaced, closed, isolated.
    Operative = tension band wiring or plate; non-op = a sling for comfort and early movement as tolerated.
    60 randomised: 27 operative (mean age 83), 33 non-op (mean age 82). DASH at 12 months 12.3 operative vs 18.9 non-op,
    mean difference -6.6 (95% CI -14.9 to 1.8), p = 0.12 (not significant). Active elbow extension significantly better
    after surgery at 12 months; no other secondary outcome differed at 12 months. Conclusion: supports non-op treatment
    as a reasonable option for displaced STABLE olecranon fractures in elderly patients. Level I.
  Duckworth AD, Clement ND, Aitken SA, Court-Brown CM, McQueen MM. The epidemiology of fractures of the proximal ulna.
    Injury 2012;43(3):343-6. PMID 22077988, doi 10.1016/j.injury.2011.10.017. 78 proximal ulna fractures in 1 year;
    64 olecranon fractures, Mayo 2A most frequent (n = 47); simple fall from standing height 67% (n = 52).
  Lubberts B, Janssen S, Mellema J, Ring D. J Shoulder Elbow Surg 2016;25(5):831-6. PMID 26711473,
    doi 10.1016/j.jse.2015.10.002: Mayo I undisplaced, Mayo II displaced and stable, Mayo III displaced and unstable.
  Wiersma JP, et al. J Shoulder Elbow Surg 2026;35(9):e891-e900. PMID 41833786, doi 10.1016/j.jse.2026.02.024:
    Mayo type 1 nondisplaced stable, type 2 displaced stable, type 3 displaced unstable; A noncomminuted, B comminuted.
  Powell AJ, Farhan-Alanie OM, Bryceland JK, Nunn T. The treatment of olecranon fractures in adults. Musculoskelet Surg
    2017;101(1):1-9. PMID 28050809, doi 10.1007/s12306-016-0449-5 (review): 10% of all upper limb fractures involve the
    olecranon; most are simple two-part injuries, managed with tension band wire constructs; non-displaced can be treated
    conservatively; displaced complex injuries need locking plate fixation; non-op in the elderly comorbid patient
    remains controversial.
  Diagram: right elbow, true lateral at 90 deg flexion (anterior = viewer's left, posterior = right; humerus up, forearm
  pointing anteriorly). Trochlea circle r 100 px; greater sigmoid notch concentric (r 108). Olecranon wraps the trochlea
  posteriorly, coronoid anteriorly; radial head anterior at the joint centre level, radius above the ulna. Triceps
  inserts on the olecranon and pulls the proximal fragment proximally. Schematic, labelled.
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
MUSC = (128, 150, 186)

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

# ------------------------------------------------------------------ right elbow, lateral at 90 deg (canvas DW x DH)
DW, DH = 1000, 900
C = (540, 470)                                                         # trochlea / capitellum centre
RT, RN = 100, 109                                                      # trochlea radius, sigmoid notch radius
def pol(ang, r, c=C): return (c[0] + r * math.cos(math.radians(ang)), c[1] + r * math.sin(math.radians(ang)))

HUM = [(470, -40), (640, -40), (646, 120), (650, 250), (654, 330), (640, 410), (pol(-20, RT)), pol(10, RT), pol(40, RT),
       pol(80, RT), pol(120, RT), pol(160, RT), pol(190, RT), (430, 420), (440, 330), (458, 200), (464, 80)]
FOSSA = [(560, 330), (620, 316), (650, 360), (640, 410), (596, 420), (560, 392)]
NOTCH = [pol(a, RN) for a in range(210, -8, -12)] + [pol(-5, RN)]
ULNA = ([(pol(-5, RN)[0] + 18, pol(-5, RN)[1] - 16), (700, 438), (734, 468), (750, 530), (744, 600), (716, 654), (660, 692),
         (520, 714), (320, 728), (100, 740), (-40, 744), (-40, 652), (120, 640), (290, 612), (360, 578), (392, 520),
         (410, 456), (pol(210, RN)[0] - 10, pol(210, RN)[1] - 14)] + NOTCH)
RADIUS = [(436, 404), pol(195, RN + 8), pol(170, RN + 8), (432, 536), (380, 540), (340, 528), (300, 522), (100, 520),
          (-40, 518), (-40, 420), (100, 424), (300, 432), (340, 426), (380, 402)]
TRICEPS = [(660, 450), (700, 432), (738, 456), (722, 330), (712, 200), (700, -40), (612, -40), (628, 120), (646, 260), (650, 380)]

def poly_mask(pts, smooth=True, w=DW, h=DH, SS=2):
    big = Image.new('L', (w * SS, h * SS)); d = ImageDraw.Draw(big)
    d.polygon([(x * SS, y * SS) for x, y in (catmull(pts, 8) if smooth else pts)], fill=255)
    return big.resize((w, h), Image.LANCZOS)

def disc_mask(c, r, w=DW, h=DH, SS=2):
    big = Image.new('L', (w * SS, h * SS)); ImageDraw.Draw(big).ellipse(((c[0] - r) * SS, (c[1] - r) * SS, (c[0] + r) * SS, (c[1] + r) * SS), fill=255)
    return big.resize((w, h), Image.LANCZOS)

def edge_fade(im, left=60, right=50, top=60, bottom=60):
    yy, xx = np.mgrid[0:im.height, 0:im.width].astype(np.float32); w, h = im.width, im.height
    f = np.clip(xx / left, 0, 1) * np.clip((w - xx) / right, 0, 1) * np.clip(yy / top, 0, 1) * np.clip((h - yy) / bottom, 0, 1)
    im = im.copy(); im.putalpha(Image.fromarray((np.asarray(im.getchannel('A'), np.float32) * f).astype(np.uint8))); return im

def build():
    hm = np.asarray(poly_mask(HUM), np.float32)
    fo = np.asarray(poly_mask(FOSSA).filter(ImageFilter.GaussianBlur(20)), np.float32)
    hum = Image.fromarray(np.clip(hm - 0.22 * fo, 0, 255).astype(np.uint8))
    humx = bone_xray(hum, XRAY, alpha=0.95, seed=21)
    # capitellum: a slightly brighter disc inside the trochlea outline (lateral view: the two overlap)
    cap = bone_xray(disc_mask((C[0] - 10, C[1] + 4), 78), XRAY, alpha=0.35, seed=22)
    humx.alpha_composite(cap)
    radx = bone_xray(poly_mask(RADIUS), XRAY, alpha=0.80, seed=23)
    ulm = poly_mask(ULNA)
    ulx = bone_xray(ulm, XRAY, alpha=0.95, seed=24)
    tri = volume(poly_mask(TRICEPS), MUSC, alpha=0.42, r=14, relief=0.8)
    return humx, radx, ulm, ulx, tri

HUMX, RADX, ULM, ULX, TRIX = build()

# fragments: proximal (olecranon), optional comminuted wedge, distal ulna. Region polygons cut the ulna mask.
FX0, FX1 = pol(33, RN - 4), pol(46, 250)                               # fracture line: olecranon notch -> posterior cortex
PROX = [FX0, FX1, (920, 760), (920, 200), (600, 200), (560, 420)]
LINE_W = 9

def _crack(polys):
    crack = Image.new('L', (DW * 2, DH * 2)); d = ImageDraw.Draw(crack)
    for pl in polys: d.line([(x * 2, y * 2) for x, y in pl], fill=255, width=LINE_W)
    return crack.resize((DW, DH), Image.LANCZOS)

def piece(m):
    pc = ULX.copy(); pc.putalpha(ImageChops.multiply(ULX.getchannel('A'), m))
    bb = m.getbbox() or (0, 0, 1, 1)
    return pc, ((bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2)

_pr = poly_mask(PROX, smooth=False)
CR = _crack([[FX0, FX1]])
PROXP, PROXC = piece(ImageChops.subtract(ImageChops.multiply(ULM, _pr), CR))
DISTP, _ = piece(ImageChops.subtract(ImageChops.multiply(ULM, ImageChops.invert(_pr)), CR))
# comminuted wedge (type B): an articular piece just distal to the fracture
WEDGE = [pol(33, RN - 4), pol(42, 168), pol(60, 160), pol(62, RN - 4)]
_wm = poly_mask(WEDGE, smooth=False); CRW = _crack([WEDGE + [WEDGE[0]]])
WEDGEP, WEDGEC = piece(ImageChops.subtract(ImageChops.multiply(ULM, ImageChops.subtract(_wm, _pr)), CRW))
DISTB, _ = piece(ImageChops.subtract(ImageChops.subtract(ImageChops.multiply(ULM, ImageChops.invert(_pr)), CR),
                                     ImageChops.lighter(_wm, CRW)))

def build_wire():
    """tension band: 2 K-wires along the ulna + a figure-of-eight wire on the posterior cortex"""
    out = Image.new('RGBA', (DW, DH)); m = Image.new('L', (DW * 2, DH * 2)); d = ImageDraw.Draw(m); S = 2
    for o in (-10, 8):
        a, b = (744, 512 + o), (262, 698 + o)
        d.line([(a[0] * S, a[1] * S), (b[0] * S, b[1] * S)], fill=255, width=15)
    p1, p2, q1, q2 = (748, 500), (748, 534), (566, 712), (618, 704)
    d.line([(p1[0] * S, p1[1] * S), (q2[0] * S, q2[1] * S)], fill=255, width=11)
    d.line([(p2[0] * S, p2[1] * S), (q1[0] * S, q1[1] * S)], fill=255, width=11)
    d.line([(q1[0] * S, q1[1] * S), (q2[0] * S, q2[1] * S)], fill=255, width=11)
    mm = m.resize((DW, DH), Image.LANCZOS)
    sh = Image.new('RGBA', (DW, DH), (10, 20, 36, 0)); sh.putalpha(mm.filter(ImageFilter.MaxFilter(5)).point(lambda v: int(v * 0.85)))
    out.alpha_composite(sh)
    out.alpha_composite(volume(mm, METAL, 1.0, r=3, relief=0.9))
    return out
WIRE = build_wire()

TYPES = {  # (prox dx, dy, rot) , (forearm dx, dy), comminuted
    0: ((0, 0, 0), (0, 0), False),
    1: ((0, 0, 0), (0, 0), False),
    2: ((18, -54, -12), (0, 0), False),
    3: ((18, -54, -12), (-78, 12), False),
    4: ((18, -54, -12), (0, 0), True),
}
def _sh(im, dx, dy, rot=0, c=None):
    p = im.rotate(-rot, Image.BICUBIC, center=c) if rot else im
    o = Image.new('RGBA', (DW, DH)); o.alpha_composite(p, (int(round(dx)), int(round(dy)))); return o

TFX = None
_gc = {}
def elbow_img(kind, d, hl, extra, box, s):
    key = (kind, round(d, 2), round(hl, 1), extra, box, round(s, 3))
    if key in _gc: return _gc[key]
    if len(_gc) > 40: _gc.clear()
    (pdx, pdy, prot), (fdx, fdy), comm = TYPES[kind]
    out = Image.new('RGBA', (DW, DH))
    out.alpha_composite(HUMX)
    fd = (fdx * d, fdy * d)
    out.alpha_composite(_sh(RADX, *fd))
    if kind == 0:
        out.alpha_composite(ULX); prox = None
    else:
        dd = 0.0 if extra == 'wire' else d
        out.alpha_composite(_sh(DISTB if comm else DISTP, *fd))
        if comm: out.alpha_composite(_sh(WEDGEP, 8 * dd + fd[0], -6 * dd + fd[1], 0))
        prox = _sh(PROXP, pdx * dd, pdy * dd, prot * dd, PROXC)
        if hl > 0:
            t = Image.new('RGBA', (DW, DH), SKY + (0,))
            t.putalpha(Image.fromarray((np.asarray(prox.getchannel('A'), np.float32) * 0.42 * hl).astype(np.uint8)))
            prox.alpha_composite(t)
        out.alpha_composite(prox)
        if extra == 'wire': out.alpha_composite(WIRE)
    tri = TRIX if kind == 0 or extra == 'wire' else _sh(TRIX, pdx * d * 0.6, pdy * d * 0.9)
    if extra != 'notri': out.alpha_composite(tri)
    out = drop_shadow(out, dx=8, dy=14, blur=12, opacity=0.6)
    if box:
        out = out.crop(box); w, h = out.size
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32); e = 40.0
        f = np.clip(np.minimum(np.minimum(xx, w - xx), np.minimum(yy, h - yy)) / e, 0, 1)
        out.putalpha(Image.fromarray((np.asarray(out.getchannel('A'), np.float32) * f).astype(np.uint8)))
    else: out = edge_fade(out)
    _gc[key] = out.resize((int(out.width * s), int(out.height * s)), Image.LANCZOS)
    return _gc[key]

def elbow(main, cx, cy, s, a, kind=0, d=0.0, hl=0.0, extra=None, box=None):
    if a > 0: put(main, elbow_img(kind, d, hl, extra, box, s), cx, cy, a)
def wp(q, cx, cy, s, box=None):
    bx, by, bw, bh = (box[0], box[1], box[2] - box[0], box[3] - box[1]) if box else (0, 0, DW, DH)
    return cx - bw * s / 2 + (q[0] - bx) * s, cy - bh * s / 2 + (q[1] - by) * s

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

def title(main, txt, sub, a, t, t0, col=WHITE, size=72):
    p = eo(prog(t, t0, t0 + 0.5))
    put(main, fit(txt, 'MontBlack', size, col, 850, track=2), XC, 250, a * p, 1, 10 * (1 - p))
    put(main, fit(sub, 'MontXB', 33, SKY, 850), XC, 328, a * eo(prog(t, t0 + 0.2, t0 + 0.7)))

def up_arrow(main, a, x, y0, y1, col):
    if a <= 0: return
    lay = aa_image(W, H); d = ImageDraw.Draw(lay); c = col + (int(240 * a),)
    d.line([(x, y0), (x, y1 + 20)], fill=c, width=7)
    d.polygon([(x, y1), (x - 16, y1 + 26), (x + 16, y1 + 26)], fill=c)
    main.alpha_composite(lay)

HBOX = (250, 170, 830, 800)                                            # close-up on the ulnohumeral joint

# ------------------------------------------------------------------ scenes
def s1(t, main, glow, fx):                                     # HOOK / cover
    a = win(t, 0, 3.4, 0.0, 0.4)
    if a <= 0: return
    put(main, pill('CLASSIFIED  #14', 'MontXB', 34, NAVY, SKY + (255,), h=70), XC, 400, a * eo(prog(t, 0.0, 0.3)))
    q = eo(prog(t, 0.0, 0.25))
    put(main, fit('Olecranon fracture, age 75+:', 'MontXB', 54, ICE, 860), XC, 495, a * q)
    p = R.eback(prog(t, 0.05, 0.5))
    k1 = fit('FIX OR SLING?', 'MontBlack', 130, WHITE, 890)
    put(glow, k1, XC, 625, a * 0.3 * clamp(p), clamp(p, 0, 1.2)); put(main, k1, XC, 625, a * clamp(p), clamp(p, 0, 1.2))
    fx['flash'] += 0.2 * math.exp(-((t - 0.45) / 0.08) ** 2)
    q2 = eo(prog(t, 0.5, 1.0))
    put(main, pill('2 RCTs: NO DASH DIFFERENCE AT 1 YR', 'MontBlack', 28, NAVY, GOOD + (255,), padx=24, h=76), XC, 768 + 20 * (1 - q2), a * q2)
    elbow(main, XC, 1240, 0.92, a * eo(prog(t, 0.0, 0.3)), kind=2, d=eio(prog(t, 0.3, 1.1)), hl=0.9, box=(230, 150, 860, 790))

def s2(t, main, glow, fx):                                     # anatomy
    a = win(t, 3.3, 11.2, 0.35, 0.4)
    if a <= 0: return
    title(main, 'THE OLECRANON', 'right elbow  ·  lateral view at 90°', a, t, 3.4)
    cx, cy, s = XC, 830, 0.88
    elbow(main, cx, cy, s, a * eo(prog(t, 3.6, 4.3)), kind=0)
    P = lambda q: wp(q, cx, cy, s)
    pointer(main, a * eo(prog(t, 4.2, 4.6)), P((560, 440)), 250, 470, 'TROCHLEA', ICE, 30)
    pointer(main, a * eo(prog(t, 4.6, 5.0)), P((712, 470)), 830, 690, 'OLECRANON', SKY, 32)
    pointer(main, a * eo(prog(t, 5.0, 5.4)), P((660, 200)), 870, 470, 'TRICEPS', ICE, 30)
    pointer(main, a * eo(prog(t, 5.4, 5.8)), P((440, 425)), 240, 640, 'CORONOID', ICE, 30)
    pointer(main, a * eo(prog(t, 5.8, 6.2)), P((404, 466)), 240, 1150, 'RADIAL HEAD', ICE, 30)
    q = eo(prog(t, 7.0, 7.5))
    if q > 0:
        y = 1360 + 20 * (1 - q)
        put(main, card(880, 250, outline=SKY + (140,)), XC, y, a * q)
        label(main, 'MAYO 2A: THE COMMONEST', XC, y - 70, a * q, WHITE, 50, 'MontBlack', 0)
        label(main, '47 of 64 olecranon fractures (1 year)', XC, y + 2, a * q, ICE, 36, 'MontXB', 0)
        label(main, 'proximal ulna: 67% from a simple fall', XC, y + 62, a * q * eo(prog(t, 7.6, 8.1)), SKY, 34, 'MontXB', 0)
    label(main, 'Duckworth et al. Injury 2012', XC, 1600, a * eo(prog(t, 7.4, 7.9)), SUB, 30, 'MontXB', 0)

TYPESC = [('MAYO I', 'UNDISPLACED, STABLE', 'fragments in place, joint congruent', GOOD),
          ('MAYO II', 'DISPLACED, STABLE', 'ulna stays on the trochlea', SKY),
          ('MAYO III', 'DISPLACED, UNSTABLE', 'forearm subluxed or dislocated', WARN)]
def s3(t, main, glow, fx):                                     # Mayo, type by type
    a = win(t, 11.0, 19.8, 0.35, 0.4)
    if a <= 0: return
    title(main, 'MAYO TYPES', 'displaced?  ·  then: is the joint stable?', a, t, 11.1)
    T = [11.7, 13.8, 16.0]
    k = 0 if t < T[1] else (1 if t < T[2] else 2)
    d = eio(prog(t, T[k] + 0.1, T[k] + 0.8)) if k else 0.0
    cy, s = 720, 0.9
    elbow(main, XC, cy, s, a * eo(prog(t, 11.2, 11.8)), kind=k + 1, d=d, hl=0.6, box=HBOX)
    if k == 1:                                                  # triceps pull
        q = eo(prog(t, T[1] + 0.8, T[1] + 1.2))
        x, y = wp((770, 330), XC, cy, s, HBOX)
        up_arrow(main, a * q, x, y + 60, y - 90, SKY)
        put(main, fit('TRICEPS PULL', 'MontBlack', 28, SKY, 220), x + 125, y - 40, a * q)
    if k == 2:                                                  # incongruent joint
        q = eo(prog(t, T[2] + 0.8, T[2] + 1.2))
        if q > 0:
            x, y = wp((C[0] - 40, C[1] + 70), XC, cy, s, HBOX)
            lay = aa_image(W, H); dd = ImageDraw.Draw(lay)
            dd.ellipse((x - 120, y - 120, x + 120, y + 120), outline=WARN + (int(230 * a * q),), width=6)
            main.alpha_composite(lay)
    z, nm, sub, col = TYPESC[k]
    q = eo(prog(t, T[k] + 0.2, T[k] + 0.6))
    y = 1270
    put(main, card(880, 270, outline=col + (210,)), XC, y + 10 * (1 - q), a * q)
    put(main, fit(z, 'MontBlack', 44, col, 840, track=2), XC, y - 80, a * q)
    put(main, fit(nm, 'MontBlack', 54, WHITE, 840), XC, y - 8, a * q)
    put(main, fit(sub, 'MontXB', 36, ICE, 840), XC, y + 74, a * q)
    for i in range(3):                                          # progress chips
        on = i == k; c = TYPESC[i][3]
        put(main, pill(['I', 'II', 'III'][i], 'MontBlack', 32, NAVY if on else ICE, c + (255,) if on else (44, 70, 102, 255), padx=46, h=62),
            XC + (i - 1) * 190, 1465, a * eo(prog(t, 11.6, 12.0)))
    label(main, '+ A = not comminuted  ·  B = comminuted', XC, 1540, a * eo(prog(t, 12.2, 12.7)), ICE, 32, 'MontXB', 0)
    label(main, 'Lubberts et al. JSES 2016  ·  Wiersma et al. JSES 2026', XC, 1610, a * eo(prog(t, 11.6, 12.1)), SUB, 30, 'MontXB', 0)

def s4(t, main, glow, fx):                                     # RCT 1: Duckworth 2017
    a = win(t, 19.6, 28.4, 0.35, 0.4)
    if a <= 0: return
    title(main, 'RCT 1: AGE 75+, DISPLACED', '19 patients  ·  surgery (TBW or plate) vs non-op', a, t, 19.7)
    for j, (x, nm, ex, col) in enumerate([(285, 'SURGERY', 'wire', WARN), (735, 'NON-OP', None, GOOD)]):
        q = eo(prog(t, 20.0 + 0.4 * j, 20.5 + 0.4 * j)); y = 640 + 20 * (1 - q)
        if q <= 0: continue
        put(main, card(430, 520, outline=col + (180,)), x, y, a * q)
        label(main, nm, x, y - 215, a * q, col, 40, 'MontBlack', 2)
        elbow(main, x, y - 20, 0.5, a * q, kind=2, d=1.0, hl=0.0, extra=ex, box=(300, 170, 860, 760))
        g = eio(prog(t, 21.2 + 0.3 * j, 21.9 + 0.3 * j))
        v = (22, 23)[j]
        label(main, f'DASH {round(v * g)}', x, y + 205, a * q, WHITE, 50, 'MontBlack', 0)
    label(main, 'at 1 year  ·  p = 0.763', XC, 960, a * eo(prog(t, 22.2, 22.7)), ICE, 36, 'MontXB', 0)
    q = eo(prog(t, 23.4, 23.9))
    if q > 0:
        y = 1230 + 20 * (1 - q)
        put(main, card(880, 340, outline=WARN + (170,)), XC, y, a * q)
        label(main, 'STOPPED EARLY', XC, y - 115, a * q, WARN, 44, 'MontBlack', 3)
        g = eio(prog(t, 23.8, 24.6))
        label(main, f'{round(9 * g)} of 11', XC, y - 10, a * q, WHITE, 100, 'MontBlack', 0)
        label(main, 'complication rate in the operated group (81.8%)', XC, y + 92, a * q, ICE, 33, 'MontXB', 0)
    label(main, 'non-inferiority not proven: trial stopped early', XC, 1480, a * eo(prog(t, 25.0, 25.5)), SUB, 31, 'MontXB', 0)
    put(main, fit('Duckworth et al. Bone Joint J 2017', 'MontXB', 30, SUB, 870), XC, 1600, a * eo(prog(t, 20.6, 21.0)))

def s5(t, main, glow, fx):                                     # RCT 2: SOFIE 2025
    a = win(t, 28.2, 36.6, 0.35, 0.4)
    if a <= 0: return
    title(main, 'RCT 2: SOFIE', '60 patients  ·  24 hospitals  ·  mean age 82–83', a, t, 28.3)
    q = eo(prog(t, 28.7, 29.2))
    if q > 0:
        y = 610 + 20 * (1 - q)
        put(main, card(880, 360, outline=SKY + (150,)), XC, y, a * q)
        label(main, 'DASH AT 12 MONTHS  (lower = better)', XC, y - 125, a * q, SKY, 34, 'MontBlack', 1)
        for j, (nm, v, col) in enumerate([('SURGERY', 12.3, SKY), ('NON-OP', 18.9, (150, 172, 200))]):
            g = eio(prog(t, 29.3 + 0.3 * j, 30.0 + 0.3 * j)); yy = y - 30 + j * 100
            nl = tl(nm, 'MontBlack', 32, ICE); put(main, nl, 100 + nl.width / 2 - 15, yy, a * q)
            bar(main, glow, 320, yy - 30, 320 + 430 * v / 18.9 * g, yy + 30, col, a * q)
            if g > 0.6: label(main, f'{v}', 830, yy, a * q, col, 44, 'MontBlack', 0)
        label(main, 'difference −6.6 (95% CI −14.9 to 1.8)  ·  p = 0.12', XC, y + 135, a * q * eo(prog(t, 30.6, 31.1)), WHITE, 31, 'MontXB', 0)
    q = eo(prog(t, 31.6, 32.1))
    if q > 0:
        y = 1010 + 20 * (1 - q)
        put(main, card(880, 200, outline=GOOD + (170,)), XC, y, a * q)
        label(main, 'NOT SIGNIFICANT', XC, y - 40, a * q, GOOD, 50, 'MontBlack', 2)
        label(main, 'non-op: a sling for comfort + early movement', XC, y + 40, a * q, ICE, 33, 'MontXB', 0)
    q = eo(prog(t, 32.8, 33.3))
    if q > 0:
        y = 1260 + 20 * (1 - q)
        put(main, card(880, 200, outline=SKY + (140,)), XC, y, a * q)
        label(main, 'SURGERY: BETTER EXTENSION', XC, y - 40, a * q, WHITE, 48, 'MontBlack', 0)
        label(main, 'active elbow extension at 12 months', XC, y + 40, a * q, ICE, 33, 'MontXB', 0)
    label(main, 'evidence for displaced, STABLE fractures', XC, 1470, a * eo(prog(t, 33.8, 34.3)), SKY, 34, 'MontBlack', 0)
    put(main, fit('Joshi et al. JBJS Am 2025 (SOFIE)', 'MontXB', 30, SUB, 870), XC, 1600, a * eo(prog(t, 29.2, 29.6)))

TIPS = [('Non-op = sling + move early', ['A sling for comfort, early movement', 'as tolerated (the SOFIE protocol)'], 'Joshi et al. JBJS Am 2025'),
        ('If you fix: match the implant', ['Simple 2-part: tension band wiring', 'Displaced + comminuted: locking plate'], 'Powell et al. Musculoskelet Surg 2017'),
        ('Extension is the trade-off', ['Surgery gave better active extension:', 'discuss it with the active patient'], 'Joshi et al. JBJS Am 2025')]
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
            lab = fit(l_, 'MontXB', 34, ICE, 830); put(main, lab, 90 + lab.width / 2, y - 16 + 46 * j, a * q)
        lab = fit(ref, 'MontXB', 30, SKY, 790, track=1); put(main, lab, 90 + lab.width / 2, y + 110, a * q)

def s7(t, main, glow, fx):                                     # takeaway + references
    a = win(t, 42.8, 50.0, 0.4, 0.45)
    if a <= 0: return
    label(main, 'REMEMBER', XC, 300, a * eo(prog(t, 42.9, 43.4)), SKY, 48, 'MontBlack', 14)
    p = R.eback(prog(t, 43.1, 43.7))
    for j, txt in enumerate(['75+, DISPLACED, STABLE:', 'A SLING IS REASONABLE']):
        big = fit(txt, 'MontBlack', 96, WHITE, 880)
        put(glow, big, XC, 400 + 100 * j, a * 0.35 * clamp(p), clamp(p, 0, 1.2)); put(main, big, XC, 400 + 100 * j, a * clamp(p), clamp(p, 0, 1.2))
    put(main, fit('2 RCTs: no DASH difference at 1 year', 'MontBlack', 42, GOOD, 860), XC, 600, a * eo(prog(t, 43.5, 44.0)))
    put(main, fit('Surgery: better active extension (SOFIE)', 'MontBlack', 40, WHITE, 870), XC, 664, a * eo(prog(t, 43.8, 44.3)))
    put(main, fit('Surgery: complications in 9 of 11 (2017 RCT)', 'MontBlack', 40, WARN, 870), XC, 728, a * eo(prog(t, 43.9, 44.4)))
    put(main, fit('Classify first: Mayo I, II or III', 'MontBlack', 42, SKY, 860), XC, 796, a * eo(prog(t, 44.1, 44.6)))
    q = eo(prog(t, 44.4, 45.0))
    refs = ['Duckworth AD, et al. Bone Joint J 2017;99-B:964–72', 'Joshi MA, et al. JBJS Am 2025;107:452–8',
            'Duckworth AD, et al. Injury 2012;43:343–6', 'Lubberts B, et al. JSES 2016;25:831–6',
            'Wiersma JP, et al. JSES 2026;35:e891–e900', 'Powell AJ, et al. Musculoskelet Surg 2017;101:1–9']
    put(main, card(880, 480, fill=(24, 44, 70, 160), outline=SKY + (80,)), XC, 1120, a * q)
    for i, r_ in enumerate(refs):
        put(main, fit(r_, 'MontXB', 30, ICE, 815), XC, 936 + i * 70, a * q)
    label(main, 'Save it  ·  Share it with a colleague', XC, 1460, a * eo(prog(t, 45.0, 45.6)), WHITE, 38, 'MontXB', 1)

SCENES = [s1, s2, s3, s4, s5, s6, s7]
if __name__ == '__main__':
    main_cli(TL, SCENES, hook_end=2.8, resume=3.4)
