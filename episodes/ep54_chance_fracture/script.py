"""Orthojets EP54 - DON'T MISS #14 - Seatbelt sign after a crash: just a bruise? Chance fracture and the bowel
Sources (verified on PubMed abstracts / metadata, 2026-12-23; PubMed is the only verification source):
  Anderson PA, Henley MB, Rivara FP, Maier RV. Flexion distraction and chance injuries to the thoracolumbar spine.
    J Orthop Trauma 1991;5(2):153-60. PMID 1861190, doi 10.1097/00005131-199105020-00006.
    20 Chance-type thoracolumbar flexion-distraction fractures (Harborview, Seattle), retrospective. 13 (65%) had associated
    life-threatening intra-abdominal trauma; 12 of these had bowel wall injury. 90% of the children had combined abdominal
    and spinal injury. Recommend: patients treated for bowel injury need thoracolumbar radiographs; patients with
    Chance-type fractures should undergo DPL or abdominal CT. Careful exam of all with seat-belt abrasion/bruising.
  Chance GQ. Note on a type of flexion fracture of the spine. Br J Radiol 1948;21(249):452. PMID 18878306,
    doi 10.1259/0007-1285-21-249-452 (eponym only).
  Todkar M. Unusual mechanism of Chance fracture in an adult. Acta Orthop Belg 2005. PMID 16305094 (no DOI in PubMed).
    Flexion-distraction: head-on collision with a lap belt; axis of flexion at the point of contact of the belt with the
    abdominal wall (Smith and Kaufer); horizontal separation of the anterior, middle and posterior columns; called a Chance
    fracture when it involves primarily bone rather than ligaments.
  Wotherspoon S et al. Abdominal injury and the seat-belt sign. Emerg Med (Fremantle) 2001. PMID 11476415,
    doi 10.1046/j.1442-2026.2001.00180.x. Adult hospital, retrospective, 99 MVA victims with abdominal wall/intra-abdominal
    injury: seat-belt sign in 60/99; intestinal injury 9/60 with the sign vs 0/39 without (P = 0.01).
  Delaplain PT et al. Excluding hollow viscus injury for abdominal seat belt sign using CT. JAMA Surg 2022.
    PMID 35830194, doi 10.1001/jamasurg.2022.2770. Prospective, 9 level I trauma centres, 754 adults with abdominal SBS:
    HVI 9.2% (n = 69); only 1 patient with HVI (0.1%) had a negative CT (none of 8 findings: abdominal wall soft tissue
    contusion, free fluid, bowel wall thickening, mesenteric stranding, mesenteric hematoma, bowel dilation, pneumatosis,
    pneumoperitoneum). Free fluid: strongest association, OR 42.68 (95% CI 20.48-88.94).
  Shreffler J et al. J Emerg Med 2020. PMID 32826121, doi 10.1016/j.jemermed.2020.06.057. 425 MVC patients with ASBS:
    36.1% IAI on CT, 13.6% laparotomy; initial CT 100% sensitive.
  Diagram: lateral thoracolumbar spine, anterior to the LEFT, 3 vertebrae; lap belt anterior to the abdominal wall at the
  level of the middle vertebra = flexion axis. Upper segment rotates about the belt, opening a horizontal fracture through
  spinous process, lamina/articular pillar, pedicle and body (all 3 columns). Schematic, labelled.
"""
import os, sys, math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageChops
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'kit'))
from ep_common import *

TL = Timeline(54.0, [(9.8, 1.2), (17.8, 1.2), (25.8, 1.2), (33.0, 1.0), (40.4, 1.0), (47.4, 1.0)])
XC = 510
XRAY = (170, 210, 242)
FW, FH = 900, 1060
CYS = [330, 560, 790]               # vertebral body centres (local)
BX0, BX1 = 330, 585                 # body anterior / posterior walls
YF = CYS[1] - 15                    # fracture level
PIV = (62, 560)                     # lap belt = axis of flexion
MAXANG = 10.0
GUT = (214, 150, 160)

def catmull(pts, n=8):
    P = pts + pts[:3]; out = []
    for i in range(len(pts)):
        p0, p1, p2, p3 = pts[i - 1], P[i], P[i + 1], P[i + 2]
        for k in range(n):
            t = k / n; t2, t3 = t * t, t ** 3
            out.append(tuple(0.5 * (2 * p1[j] + (-p0[j] + p2[j]) * t + (2 * p0[j] - 5 * p1[j] + 4 * p2[j] - p3[j]) * t2 +
                                    (-p0[j] + 3 * p1[j] - 3 * p2[j] + p3[j]) * t3) for j in range(2)))
    return out

def poly_mask(polys, smooth=True, SS=3):
    big = Image.new('L', (FW * SS, FH * SS)); d = ImageDraw.Draw(big)
    for pts in polys:
        pp = catmull(pts) if smooth else pts
        d.polygon([(x * SS, y * SS) for x, y in pp], fill=255)
    return big.resize((FW, FH), Image.LANCZOS)

def vert_polys(c):
    x0, x1 = BX0, BX1
    body = [(x0 + 12, c - 85), (x1 - 8, c - 86), (x1, c - 76), (x1 + 2, c + 76), (x1 - 8, c + 86), (x0 + 12, c + 85),
            (x0 + 2, c + 66), (x0 + 9, c), (x0 + 2, c - 66)]
    ped = [(x1 - 12, c - 70), (x1 + 78, c - 62), (x1 + 80, c + 12), (x1 - 12, c + 20)]
    arch = [(x1 + 58, c - 122), (x1 + 100, c - 100), (x1 + 118, c - 40), (x1 + 132, c + 40), (x1 + 118, c + 108),
            (x1 + 82, c + 112), (x1 + 72, c + 44), (x1 + 60, c - 20), (x1 + 52, c - 84)]
    spin = [(x1 + 105, c - 60), (x1 + 250, c - 50), (x1 + 284, c - 12), (x1 + 270, c + 36), (x1 + 118, c + 42)]
    return [body], [ped, arch, spin]

def build():
    up = Image.new('L', (FW, FH)); ImageDraw.Draw(up).rectangle((0, 0, FW, YF), fill=255)
    up = up.filter(ImageFilter.GaussianBlur(1))
    cut = Image.new('L', (FW, FH)); ImageDraw.Draw(cut).line([(0, YF), (FW, YF)], fill=255, width=6)
    cut = ImageChops.invert(cut.filter(ImageFilter.GaussianBlur(1.2)))
    bones = []
    for c in CYS:
        b, p = vert_polys(c)
        bones.append((poly_mask(b, smooth=False), ImageChops.lighter(poly_mask(p[:1], smooth=False), poly_mask(p[1:]))))
    # discs
    dm = Image.new('L', (FW, FH)); dd = ImageDraw.Draw(dm)
    for c0, c1 in zip(CYS[:-1], CYS[1:]):
        dd.rounded_rectangle((BX0 + 14, c0 + 84, BX1 - 6, c1 - 84), 18, fill=255)
    dm = dm.filter(ImageFilter.GaussianBlur(1.5))
    lower = Image.new('RGBA', (FW, FH)); upper = Image.new('RGBA', (FW, FH))
    for i, (bm, pm) in enumerate(bones):
        for j, m in enumerate((bm, pm)):
            if i == 1:
                m = ImageChops.multiply(m, cut)
                mu = ImageChops.multiply(m, up); ml = ImageChops.multiply(m, ImageChops.invert(up))
                upper.alpha_composite(bone_xray(mu, XRAY, alpha=0.95, seed=20 + j))
                lower.alpha_composite(bone_xray(ml, XRAY, alpha=0.95, seed=30 + j))
            else:
                (upper if i == 0 else lower).alpha_composite(bone_xray(m, XRAY, alpha=0.93, seed=3 * i + j))
    d0 = ImageChops.multiply(dm, up); d1 = ImageChops.multiply(dm, ImageChops.invert(up))
    upper.alpha_composite(volume(d0, (92, 128, 170), alpha=0.85, r=8))
    lower.alpha_composite(volume(d1, (92, 128, 170), alpha=0.85, r=8))
    # soft tissue: abdomen in front (left), paraspinal behind
    st = Image.new('L', (FW, FH)); sd = ImageDraw.Draw(st)
    sd.polygon(catmull([(110, 150), (300, 140), (880, 150), (895, 980), (300, 990), (96, 960), (70, 760), (58, 560), (74, 360)]), fill=255)
    soft = volume(st.filter(ImageFilter.GaussianBlur(14)), (58, 92, 134), alpha=0.42, r=22, relief=0.5)
    gm = Image.new('L', (FW * 2, FH * 2)); gd = ImageDraw.Draw(gm)
    for (x, y, rx, ry) in [(150, 440, 52, 40), (236, 410, 56, 42), (175, 530, 60, 44), (262, 515, 52, 40), (160, 625, 58, 42),
                           (250, 620, 56, 44), (205, 705, 60, 40), (290, 700, 40, 36)]:
        gd.ellipse(((x - rx) * 2, (y - ry) * 2, (x + rx) * 2, (y + ry) * 2), fill=255)
    gm = gm.resize((FW, FH), Image.LANCZOS)
    gut = volume(gm, GUT, alpha=0.78, r=10, relief=0.8)
    ring = gm.filter(ImageFilter.MaxFilter(5)); ring = ImageChops.subtract(ring, gm.filter(ImageFilter.MinFilter(5)))
    gut.alpha_composite(volume(ring, (150, 92, 104), alpha=0.6, r=2))
    bm = Image.new('L', (FW * 2, FH * 2)); ImageDraw.Draw(bm).rounded_rectangle((26 * 2, 522 * 2, 74 * 2, 598 * 2), 16, fill=255)
    belt = volume(bm.resize((FW, FH), Image.LANCZOS), (200, 206, 216), alpha=1.0, r=5, relief=0.9)
    return soft, gut, belt, lower, upper
SOFT, GUT_L, BELT, LOWER, UPPER = build()

def rot(q, ang):
    th = math.radians(ang); dx, dy = q[0] - PIV[0], q[1] - PIV[1]
    return (PIV[0] + dx * math.cos(th) + dy * math.sin(th), PIV[1] - dx * math.sin(th) + dy * math.cos(th))

_c = {}
def spine_img(f, gl, s):
    key = (round(f, 3), round(gl, 2), round(s, 3))
    if key in _c: return _c[key]
    ang = MAXANG * f
    im = SOFT.copy()
    g = GUT_L.copy()
    if gl > 0:
        hl = Image.new('RGBA', (FW, FH), WARN + (0,)); hl.putalpha(g.getchannel('A').point(lambda v: int(v * 0.7 * gl)))
        g.alpha_composite(hl)
    im.alpha_composite(g)
    im.alpha_composite(LOWER)
    im.alpha_composite(UPPER.rotate(ang, resample=Image.BICUBIC, center=PIV))
    im.alpha_composite(BELT)
    big = Image.new('RGBA', (FW + 80, FH + 80)); big.alpha_composite(im, (40, 40))
    im = drop_shadow(big, dx=10, dy=16, blur=14, opacity=0.55).crop((40, 40, 40 + FW, 40 + FH))
    if abs(s - 1) > 1e-3: im = im.resize((int(FW * s), int(FH * s)), Image.LANCZOS)
    if len(_c) > 60: _c.clear()
    _c[key] = im
    return im

class Sp:
    def __init__(self, cx, cy, s, f):
        self.cx, self.cy, self.s, self.ang = cx, cy, s, MAXANG * f
    def P(self, q):
        return self.cx - FW * self.s / 2 + q[0] * self.s, self.cy - FH * self.s / 2 + q[1] * self.s
    def U(self, q):
        return self.P(rot(q, self.ang))

def spine(main, cx, cy, s, a, f=0.0, gl=0.0):
    if a > 0: put(main, spine_img(f, gl, s), cx, cy, a)
    return Sp(cx, cy, s, f)

# ---------------------------------------------------------------- helpers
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

def seg(main, glow, p0, p1, col, a, w=5, grow=1.0):
    if a <= 0: return
    p1 = (p0[0] + (p1[0] - p0[0]) * grow, p0[1] + (p1[1] - p0[1]) * grow)
    lay = aa_image(W, H); ImageDraw.Draw(lay).line([p0, p1], fill=col + (int(245 * a),), width=w)
    ImageDraw.Draw(glow).line([p0, p1], fill=col + (int(110 * a),), width=w * 3)
    main.alpha_composite(lay)

def frac_glow(main, glow, sp, a, grow=1.0):
    """coral line along the open fracture (on the lower fragment edge), anterior to posterior"""
    if a <= 0: return
    seg(main, glow, sp.P((BX0 + 4, YF + 3)), sp.P((BX1 + 284, YF + 3)), WARN, a, 4, grow)

def arc_arrow(main, glow, p0, p1, bend, col, a, w=6):
    if a <= 0: return
    mx, my = (p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]; L = math.hypot(dx, dy); nx, ny = -dy / L, dx / L
    c = (mx + nx * bend, my + ny * bend)
    pts = [((1 - u) ** 2 * p0[0] + 2 * (1 - u) * u * c[0] + u * u * p1[0], (1 - u) ** 2 * p0[1] + 2 * (1 - u) * u * c[1] + u * u * p1[1])
           for u in np.linspace(0, 1, 40)]
    lay = aa_image(W, H); d = ImageDraw.Draw(lay)
    d.line(pts[:-3], fill=col + (int(240 * a),), width=w, joint='curve')
    ImageDraw.Draw(glow).line(pts, fill=col + (int(90 * a),), width=w * 3)
    ex, ey = pts[-1]; px, py = pts[-5]; ux, uy = ex - px, ey - py; ll = math.hypot(ux, uy); ux, uy = ux / ll, uy / ll
    d.polygon([(ex, ey), (ex - ux * 26 - uy * 15, ey - uy * 26 + ux * 15), (ex - ux * 26 + uy * 15, ey - uy * 26 - ux * 15)],
              fill=col + (int(255 * a),))
    main.alpha_composite(lay)

def fixed_pill(text, size, fg, bg, w, h):
    t = tl(text, 'MontBlack', size, fg, track=4)
    im = Image.new('RGBA', (w * 3, h * 3)); ImageDraw.Draw(im).rounded_rectangle((0, 0, w * 3 - 1, h * 3 - 1), h * 3 / 2, fill=bg + (255,))
    im = im.resize((w, h), Image.LANCZOS); im.alpha_composite(t, (int(w / 2 - t.width / 2), int(h / 2 - t.height / 2)))
    return im

# ---------------------------------------------------------------- torso (front view) with a lap-belt sign
def build_torso():
    S = 2; w, h = 420, 600
    m = Image.new('L', (w * S, h * S)); d = ImageDraw.Draw(m)
    pts = [(165, 8), (255, 8), (262, 60), (380, 92), (408, 170), (370, 320), (392, 470), (400, 590), (20, 590), (28, 470),
           (50, 320), (12, 170), (40, 92), (158, 60)]
    d.polygon([(x * S, y * S) for x, y in catmull(pts)], fill=255)
    m = m.resize((w, h), Image.LANCZOS)
    body = volume(m, (96, 132, 176), alpha=0.9, r=20, relief=0.6)
    b = Image.new('L', (w * S, h * S)); bd = ImageDraw.Draw(b)
    bd.line([(40 * S, 430 * S), (130 * S, 452 * S), (290 * S, 452 * S), (380 * S, 430 * S)], fill=255, width=44 * S, joint='curve')
    bd.line([(330 * S, 40 * S), (90 * S, 440 * S)], fill=255, width=34 * S)
    b = ImageChops.multiply(b.resize((w, h), Image.LANCZOS).filter(ImageFilter.GaussianBlur(4)), m)
    bruise = Image.new('RGBA', (w, h), (178, 70, 96, 0)); bruise.putalpha(b.point(lambda v: int(v * 0.8)))
    body.alpha_composite(bruise)
    big = Image.new('RGBA', (w + 60, h + 60)); big.alpha_composite(body, (30, 30))
    return drop_shadow(big, dx=8, dy=14, blur=12, opacity=0.5)
TORSO = build_torso()

# ---------------------------------------------------------------- scenes
def s1(t, main, glow, fx):                                     # HOOK / cover
    a = win(t, 0, 3.4, 0.0, 0.4)
    if a <= 0: return
    put(main, pill("DON'T MISS  #14", 'MontXB', 34, NAVY, SKY + (255,), h=70), W / 2, 400, a * eo(prog(t, 0.0, 0.3)))
    q = eo(prog(t, 0.0, 0.25))
    put(main, fit('Seatbelt sign after a crash:', 'MontXB', 46, ICE, 880), W / 2, 488, a * q)
    p = R.eback(prog(t, 0.05, 0.5))
    k1 = fit('JUST A', 'MontBlack', 118, WHITE, 880)
    k2 = fit('BRUISE?', 'MontBlack', 128, SKY, 880)
    for k, y in ((k1, 598), (k2, 722)):
        put(glow, k, W / 2, y, a * 0.3 * clamp(p), clamp(p, 0, 1.2)); put(main, k, W / 2, y, a * clamp(p), clamp(p, 0, 1.2))
    fx['flash'] += 0.2 * math.exp(-((t - 0.45) / 0.08) ** 2)
    q2 = eo(prog(t, 0.5, 1.0))
    put(main, pill('65% OF CHANCE FRACTURES', 'MontBlack', 34, NAVY, WARN + (255,), h=74), W / 2, 850 + 20 * (1 - q2), a * q2)
    label(main, 'had life-threatening abdominal injury', W / 2, 928 + 20 * (1 - q2), a * q2, ICE, 32, 'MontXB', 0)
    hq = eo(prog(t, 0.0, 0.3))
    f = eio(prog(t, 0.3, 1.3))
    sp = spine(main, 540, 1300, 0.58, a * hq, f, f)
    frac_glow(main, glow, sp, a * hq * f)
    label(main, 'CHANCE FRACTURE', W / 2, 1650, a * eo(prog(t, 0.6, 1.0)), SKY, 44, 'MontBlack', 3)

def s2(t, main, glow, fx):                                     # mechanism
    a = win(t, 3.3, 12.2, 0.35, 0.4)
    if a <= 0: return
    p = eo(prog(t, 3.4, 3.9))
    put(main, fit('FLEXION OVER THE LAP BELT', 'MontBlack', 66, WHITE, 880, track=2), XC, 250, a * p, 1, 10 * (1 - p))
    label(main, 'lateral spine  ·  anterior on the left', XC, 325, a * eo(prog(t, 3.6, 4.1)), SKY, 30, 'MontXB', 0)
    q0 = eo(prog(t, 3.6, 4.3))
    f = eio(prog(t, 5.6, 7.0))
    gl = eo(prog(t, 9.0, 9.5)) * (0.75 + 0.25 * math.sin(t * 6))
    sp = spine(main, 500, 930 + 20 * (1 - q0), 0.8, a * q0, f, gl)
    qb = eo(prog(t, 4.4, 4.9))
    if qb > 0:
        tip = sp.P((50, 600)); lay = aa_image(W, H); dl = ImageDraw.Draw(lay)
        dl.line([tip, (tip[0], 1360)], fill=ICE + (int(210 * a * qb),), width=3)
        dl.ellipse((tip[0] - 6, tip[1] - 6, tip[0] + 6, tip[1] + 6), fill=ICE + (int(255 * a * qb),)); main.alpha_composite(lay)
        lab = tl('LAP BELT', 'MontXB', 32, ICE, track=2); put(main, lab, 70 + lab.width / 2, 1395, a * qb)
    q = eo(prog(t, 4.9, 5.4))
    if q > 0:
        b = sp.P(PIV)
        ImageDraw.Draw(main).ellipse((b[0] - 16, b[1] - 16, b[0] + 16, b[1] + 16), outline=SKY + (int(255 * a * q),), width=5)
        lab = tl('= AXIS OF FLEXION', 'MontBlack', 32, SKY, track=1); put(main, lab, 70 + lab.width / 2, 1447, a * q)
    if f > 0.05:
        frac_glow(main, glow, sp, a * eo(prog(t, 6.4, 6.9)), eio(prog(t, 6.4, 7.2)))
    for i, (num, qx, t0) in enumerate([('1', BX1 + 200, 7.3), ('2', BX1 - 30, 7.7), ('3', BX0 + 60, 8.1)]):
        q = eo(prog(t, t0, t0 + 0.4))
        if q > 0:
            x, y = sp.P((qx, YF)); put(main, fixed_pill(num, 30, NAVY, WARN, 56, 56), x, y + 2, a * q, 0.6 + 0.4 * q)
    pointer(main, a * eo(prog(t, 9.0, 9.4)), sp.P((150, 440)), 160, 720, 'BOWEL', WARN, 32)
    q = eo(prog(t, 9.6, 10.1))
    if q > 0:
        y = 1620 + 16 * (1 - q)
        put(main, card(900, 150, outline=WARN + (150,)), XC, y, a * q)
        label(main, 'HORIZONTAL SPLIT OF ALL 3 COLUMNS', XC, y - 28, a * q, WHITE, 38, 'MontBlack', 0)
        put(main, fit('1 posterior  ·  2 middle  ·  3 anterior  ·  Todkar 2005', 'MontXB', 30, SUB, 860), XC, y + 32, a * q)

def s3(t, main, glow, fx):                                     # Anderson 1991
    a = win(t, 12.0, 20.0, 0.35, 0.4)
    if a <= 0: return
    p = eo(prog(t, 12.1, 12.6))
    put(main, fit('20 CHANCE FRACTURES', 'MontBlack', 74, WHITE, 870, track=2), XC, 250, a * p, 1, 10 * (1 - p))
    label(main, 'Anderson et al., J Orthop Trauma 1991', XC, 325, a * eo(prog(t, 12.3, 12.8)), SKY, 30, 'MontXB', 0)
    q = eo(prog(t, 12.6, 13.1))
    if q > 0:
        lay = aa_image(W, H); d = ImageDraw.Draw(lay)
        for i in range(20):
            r_, c_ = divmod(i, 5)
            x = 250 + c_ * 145; y = 470 + r_ * 130
            gi = eo(prog(t, 12.6 + 0.04 * i, 12.9 + 0.04 * i))
            bad = i < 13 and t > 13.9
            col = WARN if bad else (96, 126, 166)
            rr = 46 * gi * (1.08 if bad else 1)
            d.ellipse((x - rr, y - rr, x + rr, y + rr), fill=col + (int(230 * a * q),))
            if bad and i < 12 and t > 15.6:
                rk = 22 * eo(prog(t, 15.6 + 0.03 * i, 15.9 + 0.03 * i))
                d.ellipse((x - rk, y - rk, x + rk, y + rk), fill=(250, 232, 225, int(240 * a)))
        main.alpha_composite(lay)
    pk = R.eback(prog(t, 14.0, 14.5))
    if pk > 0:
        big = fit('13 OF 20: 65%', 'MontBlack', 104, WARN, 900)
        put(glow, big, XC, 1060, a * 0.3 * clamp(pk), clamp(pk, 0, 1.2)); put(main, big, XC, 1060, a * clamp(pk), clamp(pk, 0, 1.2))
        label(main, 'life-threatening abdominal injury', XC, 1145, a * eo(prog(t, 14.3, 14.7)), ICE, 36, 'MontXB', 0)
    q = eo(prog(t, 15.6, 16.1))
    if q > 0:
        y = 1380 + 20 * (1 - q)
        put(main, card(900, 260, outline=WARN + (150,)), XC, y, a * q)
        lay = aa_image(W, H); d = ImageDraw.Draw(lay)
        d.ellipse((120, y - 86, 160, y - 46), fill=WARN + (int(230 * a * q),)); d.ellipse((130, y - 76, 150, y - 56), fill=(250, 232, 225, int(240 * a * q)))
        main.alpha_composite(lay)
        lab = fit('12 OF THE 13: BOWEL WALL INJURY', 'MontBlack', 38, WHITE, 740); put(main, lab, 180 + lab.width / 2, y - 66, a * q)
        label(main, 'children: 90% had spine + abdominal', XC, y + 10, a * eo(prog(t, 16.4, 16.9)), SUB, 32, 'MontXB', 0)
        label(main, 'injury together', XC, y + 60, a * eo(prog(t, 16.4, 16.9)), SUB, 32, 'MontXB', 0)

def s4(t, main, glow, fx):                                     # the seatbelt sign
    a = win(t, 19.8, 27.4, 0.35, 0.4)
    if a <= 0: return
    p = eo(prog(t, 19.9, 20.4))
    put(main, fit('THE SEATBELT SIGN', 'MontBlack', 76, WHITE, 870, track=3), XC, 250, a * p, 1, 10 * (1 - p))
    label(main, 'bruise or abrasion where the belt sat', XC, 325, a * eo(prog(t, 20.1, 20.6)), SKY, 30, 'MontXB', 0)
    q0 = eo(prog(t, 20.0, 20.6))
    put(main, TORSO, 280, 760 + 20 * (1 - q0), a * q0, 0.86)
    pointer(main, a * eo(prog(t, 20.8, 21.2)), (330, 885), 300, 1150, 'LAP BELT SIGN', WARN, 30)
    for i, (h1, num, l2, col, t0) in enumerate([('WITH THE SIGN', '9 of 60', 'bowel injury', WARN, 21.4),
                                               ('WITHOUT', '0 of 39', 'bowel injury', GOOD, 22.4)]):
        q = eo(prog(t, t0, t0 + 0.5))
        if q <= 0: continue
        y = 600 + i * 330 + 20 * (1 - q); cx = 740
        put(main, card(400, 290, outline=col + (170,)), cx, y, a * q)
        label(main, h1, cx, y - 92, a * q, col, 36, 'MontBlack', 1)
        pk = R.eback(prog(t, t0 + 0.2, t0 + 0.7))
        put(main, fit(num, 'MontBlack', 84, WHITE, 360), cx, y, a * clamp(pk), clamp(pk, 0, 1.2))
        label(main, l2, cx, y + 88, a * q, ICE, 30, 'MontXB', 0)
    q = eo(prog(t, 23.0, 23.4))
    put(main, fit('Wotherspoon 2001  ·  99 adults  ·  p = 0.01', 'MontXB', 30, SUB, 880), XC, 1240, a * q)
    q = eo(prog(t, 23.8, 24.3))
    if q > 0:
        y = 1480 + 20 * (1 - q)
        put(main, card(900, 300, outline=SKY + (150,)), XC, y, a * q)
        label(main, '754 ADULTS WITH A BELT SIGN', XC, y - 98, a * q, WHITE, 40, 'MontBlack', 0)
        pk = R.eback(prog(t, 24.2, 24.7))
        put(main, fit('9.2% HOLLOW VISCUS INJURY', 'MontBlack', 50, WARN, 860), XC, y - 18, a * clamp(pk), clamp(pk, 0, 1.2))
        put(main, fit('69 patients  ·  9 level I centres  ·  JAMA Surg 2022', 'MontXB', 30, SUB, 860), XC, y + 62, a * q)

CT = ['abdominal wall contusion', 'free fluid', 'bowel wall thickening', 'mesenteric stranding', 'mesenteric haematoma',
      'bowel dilation', 'pneumatosis', 'pneumoperitoneum']
def s5(t, main, glow, fx):                                     # CT signs
    a = win(t, 27.2, 34.6, 0.35, 0.4)
    if a <= 0: return
    p = eo(prog(t, 27.3, 27.8))
    put(main, fit('CT: 8 FINDINGS TO LOOK FOR', 'MontBlack', 62, WHITE, 870, track=2), XC, 250, a * p, 1, 10 * (1 - p))
    label(main, 'any one = positive  ·  Delaplain 2022', XC, 325, a * eo(prog(t, 27.5, 28.0)), SKY, 30, 'MontXB', 0)
    hot = eo(prog(t, 30.0, 30.4))
    for i, s_ in enumerate(CT):
        t0 = 27.8 + 0.22 * i; q = eo(prog(t, t0, t0 + 0.4))
        if q <= 0: continue
        x = XC; y = 430 + i * 92 + 14 * (1 - q)
        isff = (i == 1)
        col = WARN if (isff and hot > 0) else SKY
        put(main, card(880, 80, outline=col + (160 if not isff else int(160 + 90 * hot),), r=26), x, y, a * q)
        nm = tl(str(i + 1), 'MontBlack', 38, col); put(main, nm, 130, y, a * q)
        lab = fit(s_, 'MontXB', 32, WHITE, 720); put(main, lab, 180 + lab.width / 2, y, a * q)
    if hot > 0:
        pk = R.eback(prog(t, 30.1, 30.6))
        big = fit('FREE FLUID: OR 42.7', 'MontBlack', 78, WARN, 900)
        put(glow, big, XC, 1190, a * 0.3 * clamp(pk), clamp(pk, 0, 1.2)); put(main, big, XC, 1190, a * clamp(pk), clamp(pk, 0, 1.2))
        label(main, 'strongest link with hollow viscus injury', XC, 1268, a * hot, ICE, 32, 'MontXB', 0)
    q = eo(prog(t, 31.2, 31.7))
    if q > 0:
        y = 1500 + 20 * (1 - q)
        put(main, card(900, 260, outline=GOOD + (170,)), XC, y, a * q)
        put(main, fit('HOLLOW VISCUS INJURY + NEGATIVE CT', 'MontBlack', 38, WHITE, 860), XC, y - 78, a * q)
        put(main, fit('1 of 754 (0.1%)', 'MontBlack', 60, GOOD, 860), XC, y, a * q)
        put(main, fit('Shreffler 2020, 425 patients: initial CT 100% sensitive', 'MontXB', 28, SUB, 860), XC, y + 78, a * q)

def s6(t, main, glow, fx):                                     # look both ways
    a = win(t, 34.4, 41.6, 0.35, 0.4)
    if a <= 0: return
    p = eo(prog(t, 34.5, 35.0))
    put(main, fit('LOOK BOTH WAYS', 'MontBlack', 80, WHITE, 860, track=4), XC, 250, a * p, 1, 10 * (1 - p))
    label(main, 'Anderson 1991 recommendation', XC, 325, a * eo(prog(t, 34.7, 35.2)), SKY, 30, 'MontXB', 0)
    q0 = eo(prog(t, 34.6, 35.2))
    gl = eo(prog(t, 35.6, 36.0))
    sp = spine(main, 520, 840, 0.68, a * q0, 1.0, gl)
    frac_glow(main, glow, sp, a * q0)
    fA = sp.P((BX0 + 40, YF + 60)); gA = sp.P((170, 790))
    arc_arrow(main, glow, fA, gA, -70, WARN, a * eo(prog(t, 35.6, 36.1)), 7)
    gB = sp.P((150, 360)); fB = sp.U((BX0 + 30, CYS[0] - 20))
    arc_arrow(main, glow, gB, fB, -70, SKY, a * eo(prog(t, 37.6, 38.1)), 7)
    for i, (h_, sub, col, t0) in enumerate([('CHANCE FRACTURE: CT THE ABDOMEN', 'or DPL in 1991  ·  look for the bowel', WARN, 36.0),
                                           ('BELT BOWEL INJURY: IMAGE THE SPINE', 'thoracolumbar films  ·  look for the Chance', SKY, 38.0)]):
        q = eo(prog(t, t0, t0 + 0.5))
        if q <= 0: continue
        y = 1360 + i * 170 + 16 * (1 - q)
        put(main, card(900, 150, outline=col + (170,)), XC, y, a * q)
        put(main, fit(h_, 'MontBlack', 38, WHITE, 860), XC, y - 28, a * q)
        put(main, fit(sub, 'MontXB', 29, col, 860), XC, y + 32, a * q)

TIPS = [('Chance fracture found?', 'CT THE ABDOMEN: LOOK FOR THE BOWEL', '65% abdominal injury  ·  Anderson 1991'),
        ('Belt bowel injury found?', 'IMAGE THE THORACOLUMBAR SPINE', 'the injury goes both ways  ·  Anderson 1991'),
        ('Free fluid with a belt sign?', 'THINK BOWEL: OR 42.7', 'strongest CT sign  ·  Delaplain 2022')]
def s7(t, main, glow, fx):
    a = win(t, 41.4, 48.2, 0.4, 0.4)
    if a <= 0: return
    label(main, 'TIPS  &  TRICKS', XC, 300, a * eo(prog(t, 41.5, 42.0)), SKY, 56, 'MontBlack', 6)
    for i, (h_, sub, ref) in enumerate(TIPS):
        t0 = 42.0 + 1.6 * i; q = eo(prog(t, t0, t0 + 0.5))
        if q <= 0: continue
        y = 580 + i * 340 + 30 * (1 - q)
        put(main, card(880, 290), XC, y, a * q)
        nm = tl(f'0{i + 1}', 'MontBlack', 64, SKY); put(main, nm, 905 - nm.width / 2 + 20, y - 76, a * q)
        lab = fit(h_, 'MontBlack', 42, WHITE, 690); put(main, lab, 125 + lab.width / 2, y - 56, a * q)
        lab = fit(sub, 'MontXB', 30, ICE, 770, track=1); put(main, lab, 125 + lab.width / 2, y + 20, a * q)
        lab = fit(ref, 'MontXB', 30, SKY, 770, track=1); put(main, lab, 125 + lab.width / 2, y + 82, a * q)

def s8(t, main, glow, fx):                                     # takeaway + references
    a = win(t, 48.0, 54.0, 0.4, 0.45)
    if a <= 0: return
    label(main, 'REMEMBER', XC, 300, a * eo(prog(t, 48.1, 48.6)), SKY, 48, 'MontBlack', 14)
    p = R.eback(prog(t, 48.3, 48.9))
    big = fit('SPINE + BOWEL', 'MontBlack', 112, WHITE, 880)
    put(glow, big, XC, 420, a * 0.35 * clamp(p), clamp(p, 0, 1.2)); put(main, big, XC, 420, a * clamp(p), clamp(p, 0, 1.2))
    label(main, 'seatbelt sign = look for both', XC, 520, a * eo(prog(t, 48.7, 49.2)), GOOD, 40, 'MontBlack', 0)
    put(main, fit('Chance fracture: 65% had abdominal injury', 'MontXB', 32, ICE, 860), XC, 590, a * eo(prog(t, 49.0, 49.5)))
    q = eo(prog(t, 49.4, 50.0))
    refs = ['Anderson PA, et al. J Orthop Trauma 1991;5(2):153–60', 'Delaplain PT, et al. JAMA Surg 2022',
            'Wotherspoon S, et al. Emerg Med (Fremantle) 2001', 'Shreffler J, et al. J Emerg Med 2020',
            'Todkar M. Acta Orthop Belg 2005', 'Chance GQ. Br J Radiol 1948;21:452']
    put(main, card(900, 450, fill=(24, 44, 70, 160), outline=SKY + (80,)), XC, 900, a * q)
    for i, r_ in enumerate(refs):
        put(main, fit(r_, 'MontXB', 29, ICE, 840), XC, 720 + i * 70, a * q)
    label(main, 'Save it  ·  Share it with a colleague', XC, 1230, a * eo(prog(t, 50.0, 50.6)), WHITE, 38, 'MontXB', 1)

SCENES = [s1, s2, s3, s4, s5, s6, s7, s8]
if __name__ == '__main__':
    main_cli(TL, SCENES, hook_end=2.8, resume=3.4)
