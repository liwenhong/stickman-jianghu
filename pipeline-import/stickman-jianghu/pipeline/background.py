"""Notebook-paper ink-wash wuxia panorama background generator."""

import math
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

WORLD_W = 3400
WORLD_H = 2600
GROUND_Y = 1650


def _draw_tapered_stroke(draw: ImageDraw.ImageDraw, p0, p1, w0, w1, color):
    """Draw a brush-like tapered quadrilateral between p0 and p1."""
    x0, y0 = p0
    x1, y1 = p1
    dx, dy = x1 - x0, y1 - y0
    dist = math.hypot(dx, dy)
    if dist < 1e-3:
        return
    nx, ny = -dy / dist, dx / dist
    poly = [
        (x0 + nx * w0 * 0.5, y0 + ny * w0 * 0.5),
        (x1 + nx * w1 * 0.5, y1 + ny * w1 * 0.5),
        (x1 - nx * w1 * 0.5, y1 - ny * w1 * 0.5),
        (x0 - nx * w0 * 0.5, y0 - ny * w0 * 0.5),
    ]
    draw.polygon(poly, fill=color)


def _draw_bamboo_leaf(draw: ImageDraw.ImageDraw, x, y, angle_deg, length, width, color):
    """Draw a sharp, curved ink bamboo leaf."""
    ang = math.radians(angle_deg)
    ca, sa = math.cos(ang), math.sin(ang)
    nx, ny = -sa, ca
    p0 = (x, y)
    p1 = (x + ca * length * 0.35 + nx * width * 0.5, y + sa * length * 0.35 + ny * width * 0.5)
    p2 = (x + ca * length, y + sa * length + length * 0.08)
    p3 = (x + ca * length * 0.35 - nx * width * 0.45, y + sa * length * 0.35 - ny * width * 0.45)
    draw.polygon([p0, p1, p2, p3], fill=color)


def _draw_bamboo_stalk(draw: ImageDraw.ImageDraw, base_x, base_y, height, lean, thickness, color, seed):
    """Draw a segmented ink bamboo stalk with nodes and leaf clusters."""
    rng = random.Random(seed)
    segments = rng.randint(7, 10)
    seg_h = height / segments
    cx, cy = float(base_x), float(base_y)

    for i in range(segments):
        t = i / segments
        w0 = thickness * (1.0 - 0.38 * t)
        w1 = thickness * (1.0 - 0.38 * (t + 1.0 / segments))
        nx = cx + lean * seg_h / height + rng.uniform(-6, 6)
        ny = cy - seg_h
        _draw_tapered_stroke(draw, (cx, cy), (nx, ny), w0, w1, color)

        # Bamboo node ring
        dx, dy = nx - cx, ny - cy
        d = math.hypot(dx, dy)
        px, py = -dy / d, dx / d
        nw = w1 * 0.72
        draw.line(
            [(nx - px * nw, ny - py * nw), (nx + px * nw, ny + py * nw)],
            fill=color,
            width=max(2, int(w1 * 0.25)),
        )

        # Leaf clusters on upper half
        if i >= 2 and rng.random() < 0.85:
            side = rng.choice([-1, 1])
            for _ in range(rng.randint(2, 4)):
                bx = nx + side * rng.uniform(5, 38)
                by = ny - rng.uniform(4, 24)
                draw.line([(nx, ny), (bx, by)], fill=color, width=max(1, int(thickness * 0.14)))
                base_ang = (15 if side > 0 else 165) + rng.uniform(-35, 35)
                for _ in range(rng.randint(2, 3)):
                    ang = base_ang + rng.uniform(-28, 28)
                    llen = rng.uniform(48, 92) * (thickness / 14.0)
                    lwid = rng.uniform(9, 15) * (thickness / 14.0)
                    _draw_bamboo_leaf(draw, bx, by, ang, llen, lwid, color)

        cx, cy = nx, ny


def _draw_thatched_hut(draw: ImageDraw.ImageDraw, left_x, ground_y, scale=1.0):
    """Draw a minimalist black-ink thatched wuxia pavilion/hut on the left."""
    ink = (34, 34, 36, 235)
    soft_ink = (65, 65, 68, 190)
    fill_wash = (232, 228, 218, 220)

    w = int(430 * scale)
    h = int(230 * scale)
    roof_h = int(135 * scale)
    x0 = left_x
    x1 = left_x + w
    y_base = ground_y
    y_eave = y_base - h

    # Light wash wall interior
    draw.rectangle([x0 + 45 * scale, y_eave, x1 - 45 * scale, y_base], fill=fill_wash)

    # Pillars
    for px in [x0 + 45 * scale, x0 + 165 * scale, x1 - 45 * scale]:
        _draw_tapered_stroke(draw, (px, y_base), (px, y_eave), 12 * scale, 10 * scale, ink)

    # Horizontal beam & window lattice
    draw.line([(x0 + 45 * scale, y_eave + 14 * scale), (x1 - 45 * scale, y_eave + 14 * scale)], fill=ink, width=int(8 * scale))
    # Window
    wx0, wy0 = x0 + 205 * scale, y_eave + 58 * scale
    wx1, wy1 = x0 + 315 * scale, y_eave + 148 * scale
    draw.rectangle([wx0, wy0, wx1, wy1], outline=ink, width=int(5 * scale))
    draw.line([((wx0 + wx1) / 2, wy0), ((wx0 + wx1) / 2, wy1)], fill=soft_ink, width=int(3 * scale))
    draw.line([(wx0, (wy0 + wy1) / 2), (wx1, (wy0 + wy1) / 2)], fill=soft_ink, width=int(3 * scale))

    # Door opening on left
    dx0, dx1 = x0 + 75 * scale, x0 + 145 * scale
    draw.rectangle([dx0, y_eave + 52 * scale, dx1, y_base], fill=(42, 42, 46, 175), outline=ink, width=int(5 * scale))

    # Curved thatched roof polygon
    roof_poly = [
        (x0 - 38 * scale, y_eave + 16 * scale),
        (x0 + 72 * scale, y_eave - roof_h * 0.85),
        (x0 + w * 0.5, y_eave - roof_h),
        (x1 - 72 * scale, y_eave - roof_h * 0.85),
        (x1 + 38 * scale, y_eave + 16 * scale),
    ]
    draw.polygon(roof_poly, fill=(224, 219, 208, 240), outline=ink)
    # Thick roof ridge & eave ink lines
    for i in range(len(roof_poly)):
        p_a = roof_poly[i]
        p_b = roof_poly[(i + 1) % len(roof_poly)]
        draw.line([p_a, p_b], fill=ink, width=int(8 * scale))

    # Ink thatch strokes
    rng = random.Random(101)
    for i in range(28):
        t = i / 27.0
        rx_top = (x0 + 68 * scale) + t * (w - 136 * scale)
        ry_top = y_eave - roof_h * (0.85 + 0.15 * math.sin(t * math.pi))
        rx_bot = (x0 - 25 * scale) + t * (w + 50 * scale)
        ry_bot = y_eave + 12 * scale + rng.uniform(-6, 8)
        draw.line([(rx_top, ry_top), (rx_bot, ry_bot)], fill=soft_ink, width=int(3 * scale))


def _draw_wooden_fence(draw: ImageDraw.ImageDraw, x_start, x_end, ground_y, height=168):
    """Draw a rustic black-ink wooden fence on the right side (for mobs to leap over)."""
    ink = (28, 28, 30, 245)
    rng = random.Random(404)

    # Horizontal rails first
    for frac in (0.32, 0.72):
        ry = ground_y - height * frac
        pts = []
        steps = 12
        for i in range(steps + 1):
            px = x_start + (x_end - x_start) * (i / steps)
            py = ry + rng.uniform(-4, 4)
            pts.append((px, py))
        draw.line(pts, fill=ink, width=10)

    # Vertical irregular stakes
    x = x_start
    while x <= x_end:
        lean = rng.uniform(-7, 7)
        h = height + rng.uniform(-16, 18)
        w = rng.uniform(11, 15)
        _draw_tapered_stroke(draw, (x, ground_y + 4), (x + lean, ground_y - h), w, w * 0.85, ink)
        # Rope tie marks
        for frac in (0.32, 0.72):
            ry = ground_y - height * frac
            draw.line([(x - 8, ry - 6), (x + 8, ry + 6)], fill=ink, width=4)
        x += rng.uniform(52, 68)


def generate_background(seed: int = 42) -> Image.Image:
    """Generate the full 3400x2600 notebook-paper + ink-wash wuxia panorama (RGB)."""
    rng = np.random.default_rng(seed)

    # 1. Cream school notebook paper base with subtle fiber grain
    base = np.zeros((WORLD_H, WORLD_W, 3), dtype=np.float32)
    base[:, :, 0] = 246.0
    base[:, :, 1] = 243.0
    base[:, :, 2] = 233.0
    grain = rng.normal(0.0, 3.4, (WORLD_H, WORLD_W, 1)).astype(np.float32)
    base = np.clip(base + grain, 0, 255).astype(np.uint8)
    img = Image.fromarray(base, mode="RGB").convert("RGBA")

    # 2. Notebook ruled horizontal light-blue lines & red margin line
    paper_overlay = Image.new("RGBA", (WORLD_W, WORLD_H), (0, 0, 0, 0))
    pdraw = ImageDraw.Draw(paper_overlay)
    line_color = (165, 200, 232, 165)
    for y in range(120, WORLD_H, 58):
        pdraw.line([(0, y), (WORLD_W, y)], fill=line_color, width=2)
    # Subtle red vertical margin line on far left
    pdraw.line([(480, 0), (480, WORLD_H)], fill=(224, 158, 158, 120), width=2)
    pdraw.line([(490, 0), (490, WORLD_H)], fill=(224, 158, 158, 95), width=2)
    img = Image.alpha_composite(img, paper_overlay)

    # 3. Distant misty ink-wash mountains
    mtn_layer = Image.new("RGBA", (WORLD_W, WORLD_H), (0, 0, 0, 0))
    mdraw = ImageDraw.Draw(mtn_layer)
    # Far mountain ridge
    far_pts = [(0, GROUND_Y)]
    for x in range(0, WORLD_W + 80, 80):
        h = (
            340
            + 180 * math.sin(x * 0.0021 + 0.4)
            + 110 * math.sin(x * 0.0053 + 1.8)
            + 55 * math.cos(x * 0.011)
        )
        far_pts.append((x, GROUND_Y - h))
    far_pts.append((WORLD_W, GROUND_Y))
    mdraw.polygon(far_pts, fill=(190, 193, 188, 95))

    # Mid mountain ridge
    mid_pts = [(0, GROUND_Y)]
    for x in range(0, WORLD_W + 60, 60):
        h = (
            200
            + 135 * math.sin(x * 0.0031 + 2.3)
            + 75 * math.cos(x * 0.0079 + 0.6)
        )
        mid_pts.append((x, GROUND_Y - h))
    mid_pts.append((WORLD_W, GROUND_Y))
    mdraw.polygon(mid_pts, fill=(155, 160, 156, 90))
    mtn_layer = mtn_layer.filter(ImageFilter.GaussianBlur(radius=6))
    img = Image.alpha_composite(img, mtn_layer)

    # 4. Ink-wash scenery layer (distant bamboo, hut, foreground-back bamboo, wooden fence, ground)
    ink_layer = Image.new("RGBA", (WORLD_W, WORLD_H), (0, 0, 0, 0))
    idraw = ImageDraw.Draw(ink_layer)

    # Distant soft-ink bamboo grove
    distant_color = (95, 98, 96, 130)
    for idx, bx in enumerate([580, 740, 1180, 1310, 1460, 1630, 1820, 2060, 2240, 2520, 2720, 2940]):
        _draw_bamboo_stalk(
            idraw,
            bx,
            GROUND_Y,
            height=920 + (idx % 4) * 140,
            lean=((idx % 3) - 1) * 55,
            thickness=11,
            color=distant_color,
            seed=200 + idx,
        )

    # Thatched hut on left-mid background
    _draw_thatched_hut(idraw, left_x=730, ground_y=GROUND_Y, scale=0.95)

    # Darker crisp ink bamboo stalks framing the clearing
    dark_color = (30, 32, 34, 225)
    for idx, (bx, lean, th) in enumerate([
        (610, -45, 15),
        (665, -20, 13),
        (1240, 35, 13),
        (1540, -25, 12),
        (2380, 40, 15),
        (2460, 18, 14),
        (2640, -30, 16),
        (2810, 25, 14),
    ]):
        _draw_bamboo_stalk(
            idraw,
            bx,
            GROUND_Y,
            height=1080 + (idx % 3) * 150,
            lean=lean,
            thickness=th,
            color=dark_color,
            seed=500 + idx,
        )

    # Wooden fence on the right-mid ground
    _draw_wooden_fence(idraw, x_start=2260, x_end=2800, ground_y=GROUND_Y, height=168)

    # Expressive ink brush ground line + grass tufts & stones
    py_rng = random.Random(777)
    pts = []
    for x in range(0, WORLD_W + 40, 40):
        pts.append((x, GROUND_Y + py_rng.uniform(-3.0, 3.0)))
    idraw.line(pts, fill=(24, 24, 26, 245), width=7)
    # Secondary dry-brush ground shadow
    pts2 = [(x, y + 8) for (x, y) in pts]
    idraw.line(pts2, fill=(60, 60, 62, 90), width=4)

    # Minimal ink grass tufts along ground
    for gx in range(520, 2950, 115):
        gx_j = gx + py_rng.uniform(-30, 30)
        for _ in range(py_rng.randint(2, 4)):
            ang = math.radians(py_rng.uniform(-130, -50))
            glen = py_rng.uniform(16, 36)
            idraw.line(
                [(gx_j, GROUND_Y + 1), (gx_j + math.cos(ang) * glen, GROUND_Y + math.sin(ang) * glen)],
                fill=(32, 34, 36, 185),
                width=3,
            )

    img = Image.alpha_composite(img, ink_layer)
    return img.convert("RGB")


# --------------------------------------------------------------------------------------
# Episode-1 scenes in the same notebook-paper ink style: sect hall / hall exit / mountain path
# --------------------------------------------------------------------------------------

def _notebook_paper(seed: int = 42) -> Image.Image:
    rng = np.random.default_rng(seed)
    base = np.zeros((WORLD_H, WORLD_W, 3), dtype=np.float32)
    base[:, :, 0], base[:, :, 1], base[:, :, 2] = 246.0, 243.0, 233.0
    grain = rng.normal(0.0, 3.4, (WORLD_H, WORLD_W, 1)).astype(np.float32)
    img = Image.fromarray(np.clip(base + grain, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")
    overlay = Image.new("RGBA", (WORLD_W, WORLD_H), (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    for y in range(120, WORLD_H, 58):
        d.line([(0, y), (WORLD_W, y)], fill=(165, 200, 232, 165), width=2)
    d.line([(480, 0), (480, WORLD_H)], fill=(224, 158, 158, 120), width=2)
    d.line([(490, 0), (490, WORLD_H)], fill=(224, 158, 158, 95), width=2)
    # paper fibres
    frng = random.Random(seed * 31 + 7)
    for _ in range(900):
        fx, fy = frng.uniform(0, WORLD_W), frng.uniform(0, WORLD_H)
        ang = frng.uniform(0, 3.14159); ln = frng.uniform(6, 22)
        d.line([(fx, fy), (fx + ln * math.cos(ang), fy + ln * math.sin(ang))],
               fill=(214, 206, 188, 46), width=1)
    return Image.alpha_composite(img, overlay)


def _ink_text(draw, xy, text, size, fill=(28, 28, 32, 245), vertical=False):
    from PIL import ImageFont
    try:
        font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc", size=size, index=2)
    except Exception:
        font = ImageFont.load_default()
    if vertical:
        x, y = xy
        for ch in text:
            draw.text((x, y), ch, font=font, fill=fill)
            y += size + 14
    else:
        draw.text(xy, text, font=font, fill=fill)


def _mountain_wash(draw, base_y=GROUND_Y, alpha=90):
    for (amp, col, ph) in [(430, (190, 193, 188, alpha), 0.4), (260, (155, 160, 156, alpha + 10), 2.3)]:
        pts = [(0, base_y)]
        for x in range(0, WORLD_W + 80, 80):
            h = amp * 0.62 + amp * 0.38 * math.sin(x * 0.0021 + ph) + 60 * math.cos(x * 0.007 + ph)
            pts.append((x, base_y - max(60.0, h)))
        pts.append((WORLD_W, base_y))
        draw.polygon(pts, fill=col)


def _ground_line(draw, seed=777):
    rng = random.Random(seed)
    pts = [(x, GROUND_Y + rng.uniform(-3, 3)) for x in range(0, WORLD_W + 40, 40)]
    draw.line(pts, fill=(24, 24, 26, 245), width=7)
    draw.line([(x, y + 8) for x, y in pts], fill=(60, 60, 62, 90), width=4)


def generate_hall_background(seed: int = 7, exit_door: bool = False) -> Image.Image:
    """Qingyun sect hall, side-section ink drawing on notebook paper.

    Anchors (world coords): platform top y=1510 (x 900-1480), master seat x=1150,
    desk x 1240-1500, hall floor GROUND_Y=1650, exit doorway x 2420-3020 when exit_door.
    """
    img = _notebook_paper(seed)
    layer = Image.new("RGBA", (WORLD_W, WORLD_H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    ink = (30, 32, 34, 235)
    soft = (80, 84, 86, 170)
    wash = (233, 230, 220, 200)
    pale = (214, 218, 210, 150)

    # back wall wash + lattice windows
    d.rectangle([620, 700, 3120, GROUND_Y], fill=(238, 235, 226, 165))
    for wx in (1560, 1980, 2620):
        if exit_door and wx > 2400:
            continue
        d.rectangle([wx, 900, wx + 300, 1260], outline=soft, width=6)
        for i in range(1, 4):
            d.line([(wx + i * 75, 900), (wx + i * 75, 1260)], fill=soft, width=3)
        for i in range(1, 4):
            d.line([(wx, 900 + i * 90), (wx + 300, 900 + i * 90)], fill=soft, width=3)

    # roof: layered eaves + beams
    d.polygon([(520, 720), (900, 540), (1700, 470), (2600, 540), (3220, 720),
               (3060, 760), (1700, 610), (680, 760)], fill=(226, 221, 210, 235), outline=ink)
    for i in range(26):
        x = 640 + i * 96
        d.line([(x, 735), (x + 130, 600 + 60 * math.sin(i / 25 * math.pi))], fill=soft, width=3)
    d.line([(620, 780), (3120, 780)], fill=ink, width=14)
    d.line([(620, 830), (3120, 830)], fill=soft, width=6)

    # plaque
    d.rounded_rectangle([1500, 850, 1920, 985], radius=16, fill=(250, 247, 238, 245), outline=ink, width=7)
    _ink_text(d, (1562, 838), "青云门", 82)
    d.rectangle([1862, 918, 1896, 952], fill=(186, 42, 42, 245))

    # vertical banners
    for bx, txt in [(1360, "正气"), (2020, "长存")]:
        d.rectangle([bx, 880, bx + 92, 1330], fill=(246, 243, 234, 225), outline=soft, width=5)
        _ink_text(d, (bx + 18, 930), txt, 56, vertical=True)

    # pillars + lanterns
    for px in (760, 1480, 2240, 2980):
        if exit_door and px > 2400:
            continue
        _draw_tapered_stroke(d, (px, GROUND_Y), (px, 790), 26, 20, ink)
        d.line([(px - 42, 830), (px + 42, 830)], fill=ink, width=8)
    for lx in (1120, 2620):
        if exit_door and lx > 2400:
            continue
        d.line([(lx, 800), (lx, 880)], fill=ink, width=4)
        d.ellipse([lx - 42, 880, lx + 42, 990], outline=ink, width=5)
        d.line([(lx - 42, 935), (lx + 42, 935)], fill=soft, width=3)
        d.line([(lx, 990), (lx, 1030)], fill=(186, 42, 42, 220), width=5)

    # raised platform (master) + steps + desk + seat back
    d.rectangle([900, 1510, 1480, GROUND_Y], fill=pale, outline=ink, width=6)
    for i in range(3):
        sx = 1480 + i * 74
        d.rectangle([sx, 1510 + i * 47, sx + 74, GROUND_Y], fill=wash, outline=soft, width=4)
    d.rectangle([1030, 1210, 1092, 1420], outline=ink, width=8)          # seat back
    d.line([(1018, 1210), (1104, 1210)], fill=ink, width=12)
    d.line([(1030, 1420), (1210, 1420)], fill=ink, width=10)             # seat cushion
    d.rectangle([1240, 1395, 1500, 1435], fill=wash, outline=ink, width=7)  # desk top
    for dx in (1270, 1460):
        d.line([(dx, 1435), (dx, 1510)], fill=ink, width=9)
    d.rectangle([1310, 1352, 1400, 1395], fill=(250, 247, 238, 240), outline=soft, width=4)  # book/scroll

    # floor boards
    for fy in (1695, 1760, 1845):
        d.line([(620, fy), (3120, fy)], fill=(120, 130, 140, 90), width=3)

    if exit_door:
        # doorway opening onto pale mountains + bamboo (right side)
        d.rectangle([2420, 860, 3020, GROUND_Y], fill=(244, 242, 233, 255))
        door_layer = Image.new("RGBA", (WORLD_W, WORLD_H), (0, 0, 0, 0))
        _mountain_wash(ImageDraw.Draw(door_layer))
        door_layer = door_layer.crop((2420, 860, 3020, GROUND_Y))
        layer.alpha_composite(door_layer, (2420, 860))
        d = ImageDraw.Draw(layer)
        for idx, bx in enumerate([2520, 2680, 2880]):
            _draw_bamboo_stalk(d, bx, GROUND_Y, height=760 + idx * 90, lean=(idx - 1) * 30,
                               thickness=11, color=(70, 74, 72, 170), seed=900 + idx)
        d.rectangle([2420, 860, 3020, GROUND_Y], outline=ink, width=14)
        d.line([(2420, 860), (3020, 860)], fill=ink, width=18)
        for i in range(3):  # threshold steps down
            d.rectangle([2420 + i * 60, GROUND_Y + i * 34, 3020 - i * 60, GROUND_Y + 34 + i * 34],
                        outline=soft, width=4)

    _ground_line(d, seed=31)
    img = Image.alpha_composite(img, layer)
    return img.convert("RGB")


def generate_mountain_background(seed: int = 11) -> Image.Image:
    """Mountain path below the sect: bamboo/pine, stone steps, signpost, notebook paper."""
    img = _notebook_paper(seed)
    layer = Image.new("RGBA", (WORLD_W, WORLD_H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    ink = (30, 32, 34, 230)
    soft = (85, 90, 88, 165)
    _mountain_wash(d, alpha=95)
    for idx, bx in enumerate([620, 820, 1180, 1450, 2050, 2380, 2720, 3000]):
        _draw_bamboo_stalk(d, bx, GROUND_Y, height=900 + (idx % 4) * 130, lean=((idx % 3) - 1) * 42,
                           thickness=12, color=(95, 98, 96, 140), seed=300 + idx)
    for idx, bx in enumerate([700, 1620, 2560, 2900]):
        _draw_bamboo_stalk(d, bx, GROUND_Y, height=1080 + (idx % 3) * 140, lean=(idx - 1) * 26,
                           thickness=15, color=(30, 32, 34, 225), seed=600 + idx)
    # stone steps descending left -> right along the path
    for i in range(9):
        sx = 760 + i * 235
        sy = GROUND_Y - 52 + i * 6
        d.polygon([(sx, sy), (sx + 210, sy + 8), (sx + 200, GROUND_Y), (sx + 10, GROUND_Y)],
                  fill=(222, 219, 209, 190), outline=soft)
    # signpost pointing back to the sect
    d.line([(1010, GROUND_Y), (1010, GROUND_Y - 330)], fill=ink, width=14)
    d.polygon([(1010, GROUND_Y - 352), (730, GROUND_Y - 316), (1010, GROUND_Y - 258)],
              fill=(246, 243, 234, 235), outline=ink)
    _ink_text(d, (812, GROUND_Y - 352), "青云门", 46)
    _draw_wooden_fence(d, x_start=2280, x_end=2820, ground_y=GROUND_Y, height=150)
    _ground_line(d, seed=47)
    img = Image.alpha_composite(img, layer)
    return img.convert("RGB")


def generate_fortress_background(seed: int = 13) -> Image.Image:
    """Heifengzhai mountain stronghold: gate, banner flag, palisade, torches, notebook paper.
    Anchors: gate opening x 2050-2620, ground GROUND_Y, flag pole x=2330."""
    img = _notebook_paper(seed)
    layer = Image.new("RGBA", (WORLD_W, WORLD_H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    ink = (30, 32, 34, 235); soft = (85, 90, 88, 170); wash = (230, 224, 210, 210)
    d.rectangle([0, 520, WORLD_W, GROUND_Y], fill=(243, 231, 205, 90))
    _mountain_wash(d, alpha=80)
    for idx, bx in enumerate([620, 860, 2900, 3080]):
        _draw_bamboo_stalk(d, bx, GROUND_Y, height=980 + idx * 80, lean=(idx - 1) * 30,
                           thickness=13, color=(60, 64, 62, 180), seed=700 + idx)
    d.rectangle([1500, 1080, 3150, GROUND_Y], fill=wash, outline=ink, width=7)
    x = 1520
    while x < 3130:
        if not (2030 < x < 2640):
            d.line([(x, 1080), (x, GROUND_Y)], fill=soft, width=5)
            d.polygon([(x - 16, 1080), (x + 16, 1080), (x, 1028)], fill=wash, outline=soft)
        x += 64
    d.line([(1500, 1220), (3150, 1220)], fill=soft, width=6)
    d.polygon([(1920, 900), (2330, 740), (2750, 900), (2620, 950), (2050, 950)],
              fill=(226, 221, 210, 240), outline=ink)
    for i in range(10):
        gx = 1990 + i * 74
        d.line([(gx, 915), (gx + 90, 800)], fill=soft, width=3)
    d.line([(1960, 965), (2710, 965)], fill=ink, width=12)
    d.rectangle([2050, 965, 2620, GROUND_Y], fill=(74, 70, 72, 235))
    for gx in range(2110, 2620, 72):
        d.line([(gx, 965), (gx, GROUND_Y)], fill=(46, 44, 48, 200), width=5)
    for gy in (1120, 1330, 1540):
        d.line([(2050, gy), (2620, gy)], fill=(46, 44, 48, 180), width=7)
    d.line([(2335, 965), (2335, GROUND_Y)], fill=(30, 30, 34, 255), width=10)
    d.polygon([(2050, 965), (1930, 1040), (1930, GROUND_Y), (2050, GROUND_Y)], fill=wash, outline=ink)
    d.polygon([(2620, 965), (2740, 1040), (2740, GROUND_Y), (2620, GROUND_Y)], fill=wash, outline=ink)
    d.line([(2330, 740), (2330, 430)], fill=ink, width=10)
    d.polygon([(2330, 430), (2740, 478), (2330, 560)], fill=(40, 40, 44, 245))
    _ink_text(d, (2385, 438), "黑风寨", 58, fill=(246, 243, 234, 245))
    for tx in (1740, 2800):
        d.line([(tx, GROUND_Y), (tx, GROUND_Y - 190)], fill=ink, width=10)
        d.polygon([(tx - 26, GROUND_Y - 190), (tx + 26, GROUND_Y - 190), (tx, GROUND_Y - 300)],
                  fill=(232, 116, 28, 220), outline=(186, 42, 42, 220))
    _ground_line(d, seed=59)
    img = Image.alpha_composite(img, layer)
    return img.convert("RGB")


def _brush_line(draw, p0, p1, width, color):
    """Tapered brush stroke for scene linework."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    length = math.hypot(dx, dy)
    if length < 1e-3:
        return
    nx, ny = -dy / length, dx / length
    left, right = [], []
    for i in range(11):
        u = i / 10
        prof = 0.38 + 0.62 * (math.sin(math.pi * u) ** 0.6)
        half = width * 0.5 * prof
        cx, cy = p0[0] + dx * u, p0[1] + dy * u
        left.append((cx + nx * half, cy + ny * half))
        right.append((cx - nx * half, cy - ny * half))
    draw.polygon(left + right[::-1], fill=color)


def _wash_polygon(layer, pts, color, blur=10, layers=3):
    """Layered translucent ink wash with softened edges."""
    for i in range(layers):
        lay = Image.new("RGBA", layer.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(lay)
        grow = (layers - i) * 7
        cx = sum(p[0] for p in pts) / len(pts); cy = sum(p[1] for p in pts) / len(pts)
        grown = [(cx + (x - cx) * (1 + grow / 900.0), cy + (y - cy) * (1 + grow / 900.0)) for x, y in pts]
        d.polygon(grown, fill=color)
        lay = lay.filter(ImageFilter.GaussianBlur(blur + i * 5))
        layer.alpha_composite(lay)


def generate_huashan_background(seed: int = 17) -> Image.Image:
    """Huashan arena v2: layered ridgelines (not triangles), mist bands, perspective
    stone platform, side cliffs, foreground pine/rocks for depth, small stone stele.
    Anchors: platform surface around GROUND_Y, weapon rack right x 2540-2840."""
    rng = random.Random(seed * 97 + 5)
    img = _notebook_paper(seed)
    layer = Image.new("RGBA", (WORLD_W, WORLD_H), (0, 0, 0, 0))
    ink = (30, 32, 34, 235); soft = (85, 90, 88, 150)

    def ridgeline(base_y, peak_h, rough, seed_off):
        r = random.Random(seed_off)
        pts = []
        x = -100
        while x < WORLD_W + 100:
            # clustered peaks and saddles, never a single triangle
            h = peak_h * (0.45 + 0.55 * abs(math.sin(x * 0.0016 + seed_off)) ** 1.4)
            h += r.uniform(-rough, rough)
            pts.append((x, base_y - max(90.0, h)))
            x += r.randint(60, 130)
        return pts

    # three ridge layers, far -> near, each darker and lower
    for (base_y, peak_h, col, blur, soff) in [
            (1420, 980, (166, 180, 174, 48), 7, 11),
            (1500, 760, (140, 158, 150, 66), 4, 23),
            (1560, 520, (118, 140, 132, 84), 2, 37)]:
        lay = Image.new("RGBA", (WORLD_W, WORLD_H), (0, 0, 0, 0))
        pts = ridgeline(base_y, peak_h, 120, soff)
        _wash_polygon(lay, pts + [(WORLD_W + 100, base_y + 200), (-100, base_y + 200)],
                      col, blur=8, layers=2)
        ld = ImageDraw.Draw(lay)
        ld.line(pts, fill=(70, 84, 80, 150), width=4, joint="curve")
        # cun texture strokes down the slopes
        r2 = random.Random(soff * 3)
        for (px, py) in pts[::2]:
            for k in range(3):
                sx = px + r2.uniform(-50, 50); sy = py + r2.uniform(20, 130)
                ld.line([(sx, sy), (sx + r2.uniform(-26, 6), sy + r2.uniform(46, 96))],
                        fill=(84, 100, 94, 88), width=3)
        if blur:
            lay = lay.filter(ImageFilter.GaussianBlur(blur))
        layer.alpha_composite(lay)
        # mist band between layers
        mist = Image.new("RGBA", (WORLD_W, WORLD_H), (0, 0, 0, 0))
        md = ImageDraw.Draw(mist)
        for cx in range(-100, WORLD_W, 380):
            md.ellipse([cx, base_y - 210, cx + 640, base_y - 110], fill=(250, 248, 240, 120))
        mist = mist.filter(ImageFilter.GaussianBlur(26))
        layer.alpha_composite(mist)

    d = ImageDraw.Draw(layer)
    # side cliffs framing the arena (nearer, darker)
    for side in (0, 1):
        pts = []
        for i in range(9):
            u = i / 8
            x = (60 + 420 * (1 - u) + rng.uniform(-36, 36)) if side == 0 else \
                (WORLD_W - 60 - 420 * (1 - u) + rng.uniform(-36, 36))
            pts.append((x, 620 + u * (GROUND_Y - 560)))
        edge = pts + ([(-60, GROUND_Y + 120), (-60, 560)] if side == 0
                      else [(WORLD_W + 60, GROUND_Y + 120), (WORLD_W + 60, 560)])
        _wash_polygon(layer, edge, (96, 112, 104, 130), blur=5, layers=2)
        d = ImageDraw.Draw(layer)
        d.line(pts, fill=(58, 70, 66, 190), width=6, joint="curve")
        for (px, py) in pts[::2]:
            d.line([(px, py), (px + (-46 if side == 0 else 46), py + 90)],
                   fill=(70, 86, 80, 110), width=4)

    # warm glow
    glow = Image.new("RGBA", (WORLD_W, WORLD_H), (0, 0, 0, 0))
    ImageDraw.Draw(glow).ellipse([800, 200, 2600, 1400], fill=(255, 214, 150, 36))
    layer.alpha_composite(glow.filter(ImageFilter.GaussianBlur(180)))
    d = ImageDraw.Draw(layer)

    # perspective stone platform: back edge higher/narrower, front edge lower/wider
    back_y, front_y = GROUND_Y - 46, GROUND_Y + 300
    plat = [(760, back_y), (2680, back_y), (3080, front_y), (360, front_y)]
    d.polygon(plat, fill=(233, 230, 220, 235))
    # slab lines converging toward vanishing point
    vp = (1720, back_y - 520)
    for gx in range(820, 2680, 210):
        t = (front_y - vp[1]) / (back_y - vp[1])
        fx = vp[0] + (gx - vp[0]) * t
        d.line([(gx, back_y), (fx, front_y)], fill=(158, 160, 154, 105), width=4)
    for u in (0.18, 0.42, 0.7):
        y = back_y + (front_y - back_y) * u
        lx = 760 + (360 - 760) * u; rx = 2680 + (3080 - 2680) * u
        d.line([(lx, y), (rx, y)], fill=(158, 160, 154, 95), width=4)
    d.line([plat[0], plat[1]], fill=ink, width=6)
    d.line([plat[3], plat[2]], fill=ink, width=9)
    d.line([plat[0], plat[3]], fill=ink, width=7)
    d.line([plat[1], plat[2]], fill=ink, width=7)
    # front steps
    for i, w in enumerate((980, 1180)):
        sy = front_y + 26 + i * 44
        d.rectangle([1720 - w // 2, sy, 1720 + w // 2, sy + 34],
                    fill=(224, 220, 208, 235), outline=soft, width=4)
    # arena circle on the surface (ellipse due to perspective)
    d.ellipse([1380, GROUND_Y - 34, 2080, GROUND_Y + 96], outline=(120, 124, 118, 190), width=5)

    # small weathered stone stele, left-midground, vertical text
    sx, sy = 1160, GROUND_Y - 330
    d.polygon([(sx, sy + 330), (sx + 8, sy + 40), (sx + 62, sy), (sx + 118, sy + 36),
               (sx + 126, sy + 330)], fill=(214, 212, 202, 240), outline=soft)
    for i in range(5):
        d.line([(sx + 14, sy + 70 + i * 52), (sx + 112, sy + 62 + i * 52)],
               fill=(170, 170, 160, 120), width=3)
    _ink_text(d, (sx + 38, sy + 52), "华山", 46, vertical=True)

    # pines at different depths (far small left, near larger right)
    for px, ph, alpha in [(880, 430, 200), (2520, 560, 235)]:
        d.line([(px, GROUND_Y - 20), (px + 36, GROUND_Y - 20 - ph)], fill=ink, width=13)
        for ox, oy, r in [(-160, -ph, 170), (26, -ph - 92, 200), (180, -ph + 16, 150)]:
            cx, cy = px + ox + r, GROUND_Y - 20 + oy + 36
            d.line([(px + 36, GROUND_Y - 20 - ph + 56), (cx, cy)], fill=ink, width=8)
            d.ellipse([cx - r, cy - 32, cx + r, cy + 32], fill=(92, 126, 100, 64))
            for k in range(11):
                ex = cx + r * (0.5 + 0.5 * ((k % 3) / 2)) * (1 if k % 2 == 0 else -1)
                ey = cy + 42 * abs(k - 5) / 5 - 24
                d.line([(cx, cy), (ex, ey)], fill=(66, 100, 78, alpha), width=5)

    # weapon rack right-midground
    for rx in (2560, 2830):
        d.line([(rx, GROUND_Y + 6), (rx, GROUND_Y - 286)], fill=ink, width=11)
    d.line([(2520, GROUND_Y - 266), (2870, GROUND_Y - 266)], fill=ink, width=10)
    d.line([(2520, GROUND_Y - 112), (2870, GROUND_Y - 112)], fill=ink, width=8)
    for wx in (2610, 2696, 2782):
        d.line([(wx, GROUND_Y - 266), (wx + 13, GROUND_Y - 24)], fill=ink, width=7)
        d.polygon([(wx - 8, GROUND_Y - 284), (wx + 10, GROUND_Y - 284), (wx + 2, GROUND_Y - 322)],
                  fill=(52, 54, 58, 255))

    # foreground layer: pine branch top-left + rocks bottom corners (slightly soft)
    fg = Image.new("RGBA", (WORLD_W, WORLD_H), (0, 0, 0, 0))
    fd = ImageDraw.Draw(fg)
    fd.line([(-40, 300), (520, 430)], fill=(34, 40, 38, 235), width=20)
    fd.line([(180, 356), (430, 560)], fill=(34, 40, 38, 225), width=12)
    for cx, cy, r in [(300, 430, 230), (560, 500, 180), (120, 520, 170)]:
        fd.ellipse([cx - r, cy - 40, cx + r, cy + 40], fill=(70, 104, 82, 92))
        for k in range(13):
            ex = cx + r * (0.55 + 0.45 * ((k % 3) / 2)) * (1 if k % 2 == 0 else -1)
            ey = cy + 56 * abs(k - 6) / 6 - 30
            fd.line([(cx, cy), (ex, ey)], fill=(52, 86, 66, 215), width=6)
    for pts in [[(-60, 2260), (240, 2020), (560, 2140), (640, 2380), (-60, 2400)],
                [(WORLD_W + 60, 2220), (3140, 2000), (2840, 2130), (2780, 2380),
                 (WORLD_W + 60, 2400)]]:
        fd.polygon(pts, fill=(104, 110, 104, 235), outline=(52, 58, 56, 235))
    fg = fg.filter(ImageFilter.GaussianBlur(2.2))
    layer.alpha_composite(fg)

    img = Image.alpha_composite(img, layer)
    return img.convert("RGB")



def _persp_floor(d, back_y, front_y, back_x0, back_x1, front_x0, front_x1, fill, line_col, vp_x=1720):
    d.polygon([(back_x0, back_y), (back_x1, back_y), (front_x1, front_y), (front_x0, front_y)], fill=fill)
    vp = (vp_x, back_y - 560)
    for gx in range(back_x0 + 60, back_x1, 220):
        t = (front_y - vp[1]) / (back_y - vp[1])
        d.line([(gx, back_y), (vp[0] + (gx - vp[0]) * t, front_y)], fill=line_col, width=4)
    for u in (0.16, 0.38, 0.64):
        y = back_y + (front_y - back_y) * u
        d.line([(back_x0 + (front_x0 - back_x0) * u, y),
                (back_x1 + (front_x1 - back_x1) * u, y)], fill=line_col, width=4)


def generate_inn_background(seed: int = 21) -> Image.Image:
    """Inn interior with depth: perspective plank floor, back windows, counter,
    tables at several depths, foreground pillars + lanterns. Table anchor x~1750."""
    img = _notebook_paper(seed)
    layer = Image.new("RGBA", (WORLD_W, WORLD_H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    ink = (34, 32, 30, 235); soft = (96, 90, 82, 160); wood = (146, 112, 80, 235)
    # back wall + windows
    d.rectangle([520, 420, 2920, GROUND_Y - 40], fill=(240, 234, 220, 235), outline=soft, width=5)
    for wx in (760, 1240, 2060, 2520):
        d.rectangle([wx, 620, wx + 340, 1080], fill=(248, 246, 238, 240), outline=ink, width=6)
        d.line([(wx + 170, 620), (wx + 170, 1080)], fill=soft, width=4)
        d.line([(wx, 850), (wx + 340, 850)], fill=soft, width=4)
    # hanging sign
    d.line([(1620, 420), (1620, 560)], fill=ink, width=6)
    d.rectangle([1500, 560, 1860, 700], fill=(250, 247, 238, 245), outline=ink, width=7)
    _ink_text(d, (1586, 584), "客栈", 84)
    # perspective floor
    _persp_floor(d, GROUND_Y - 40, GROUND_Y + 330, 620, 2840, 260, 3220,
                 (232, 222, 204, 240), (170, 152, 128, 130))
    # counter right-midground with jars
    d.polygon([(2380, GROUND_Y - 210), (2920, GROUND_Y - 210), (2980, GROUND_Y + 60),
               (2340, GROUND_Y + 60)], fill=(196, 168, 132, 240), outline=ink)
    d.line([(2340, GROUND_Y - 210), (2980, GROUND_Y - 210)], fill=ink, width=8)
    for jx in (2480, 2620, 2760):
        d.ellipse([jx, GROUND_Y - 300, jx + 84, GROUND_Y - 214], fill=(150, 116, 88, 240), outline=ink)
    # tables at depths: far small left, hero table center, near big right-bottom
    def table(cx, cy, w, h=120):
        d.polygon([(cx - w // 2, cy), (cx + w // 2, cy), (cx + w // 2 - 30, cy + 34),
                   (cx - w // 2 + 30, cy + 34)], fill=(214, 190, 156, 245), outline=ink)
        for lx in (cx - w // 2 + 44, cx + w // 2 - 44):
            d.line([(lx, cy + 30), (lx - 12, cy + h)], fill=ink, width=9)
        # bench front
        d.line([(cx - w // 2 + 20, cy + h - 6), (cx + w // 2 - 20, cy + h - 6)], fill=wood, width=12)
    table(980, GROUND_Y - 150, 430, 96)
    table(1750, GROUND_Y - 60, 560, 130)
    # teapot + cups on hero table
    d.ellipse([1810, GROUND_Y - 116, 1896, GROUND_Y - 62], fill=(70, 84, 96, 245), outline=ink)
    d.line([(1890, GROUND_Y - 96), (1936, GROUND_Y - 110)], fill=ink, width=7)
    for cx in (1640, 1720):
        d.rectangle([cx, GROUND_Y - 88, cx + 44, GROUND_Y - 62], fill=(250, 248, 240, 245), outline=ink, width=4)
    # foreground pillars + lanterns (near layer)
    for px in (430, 2960):
        d.rectangle([px, 240, px + 92, GROUND_Y + 330], fill=(120, 92, 68, 245), outline=ink, width=6)
    for lx, ly in [(900, 430), (1700, 360), (2500, 430)]:
        d.line([(lx, 240), (lx, ly - 70)], fill=ink, width=5)
        d.ellipse([lx - 74, ly - 70, lx + 74, ly + 80], fill=(222, 84, 64, 235), outline=ink, width=5)
        d.line([(lx - 74, ly + 4), (lx + 74, ly + 4)], fill=(150, 44, 36, 220), width=4)
    img = Image.alpha_composite(img, layer)
    return img.convert("RGB")


def generate_bamboo2_background(seed: int = 23) -> Image.Image:
    """Bamboo forest with depth: far/mid/near stalk layers, mist, perspective path."""
    rng = random.Random(seed * 53)
    img = _notebook_paper(seed)
    layer = Image.new("RGBA", (WORLD_W, WORLD_H), (0, 0, 0, 0))
    # path perspective
    d = ImageDraw.Draw(layer)
    _persp_floor(d, GROUND_Y - 60, GROUND_Y + 340, 1280, 2180, 700, 2820,
                 (236, 232, 218, 235), (176, 176, 162, 110))
    for (n, wdt, col, blur, ybase) in [(46, 13, (128, 158, 132, 120), 4, GROUND_Y - 60),
                                       (30, 22, (92, 132, 100, 175), 2, GROUND_Y - 10),
                                       (14, 36, (62, 104, 76, 225), 0, GROUND_Y + 60)]:
        lay = Image.new("RGBA", (WORLD_W, WORLD_H), (0, 0, 0, 0))
        ld = ImageDraw.Draw(lay)
        for i in range(n):
            x = rng.uniform(-60, WORLD_W + 60)
            if 1180 < x < 2280 and wdt > 20:
                continue  # keep path clear in near layers
            lean = rng.uniform(-46, 46)
            ld.line([(x, ybase + 120), (x + lean, 180)], fill=col, width=wdt)
            for sy in range(420, int(ybase), 300):
                u = (ybase + 120 - sy) / (ybase - 60)
                ld.line([(x + lean * u - wdt * 0.62, sy), (x + lean * u + wdt * 0.62, sy)],
                        fill=(52, 84, 62, col[3]), width=max(3, wdt // 5))
            for k in range(4):
                ly = rng.uniform(300, 900); u = (ybase + 120 - ly) / (ybase - 60)
                bx = x + lean * u
                side = 1 if k % 2 == 0 else -1
                _draw_bamboo_leaf(ld, bx + side * 60, ly, side * rng.uniform(18, 44),
                                  rng.uniform(90, 150), 20, (70, 116, 84, col[3]))
        if blur:
            lay = lay.filter(ImageFilter.GaussianBlur(blur))
        layer.alpha_composite(lay)
        mist = Image.new("RGBA", (WORLD_W, WORLD_H), (0, 0, 0, 0))
        md = ImageDraw.Draw(mist)
        for cx in range(-100, WORLD_W, 460):
            md.ellipse([cx, 1080, cx + 700, 1220], fill=(250, 248, 240, 96))
        layer.alpha_composite(mist.filter(ImageFilter.GaussianBlur(30)))
    img = Image.alpha_composite(img, layer)
    return img.convert("RGB")


def generate_market_background(seed: int = 29) -> Image.Image:
    """Market street with depth: receding stalls both sides, lantern strings, gate far."""
    img = _notebook_paper(seed)
    layer = Image.new("RGBA", (WORLD_W, WORLD_H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    ink = (34, 34, 36, 235); soft = (96, 96, 94, 155)
    # distant gate
    for px in (1460, 1980):
        d.line([(px, GROUND_Y - 120), (px, 760)], fill=soft, width=16)
    d.polygon([(1380, 760), (1720, 660), (2060, 760), (1960, 800), (1480, 800)],
              fill=(228, 224, 214, 235), outline=soft)
    # street perspective
    _persp_floor(d, GROUND_Y - 110, GROUND_Y + 350, 1080, 2380, 420, 3060,
                 (238, 234, 222, 240), (178, 176, 164, 115))
    # stalls receding: far small -> near big, both sides
    def stall(cx, cy, w, h, awn):
        d.polygon([(cx - w // 2, cy - h), (cx + w // 2, cy - h), (cx + w // 2 - 26, cy - h + 64),
                   (cx - w // 2 + 26, cy - h + 64)], fill=awn, outline=ink)
        for lx in (cx - w // 2 + 30, cx + w // 2 - 30):
            d.line([(lx, cy - h + 56), (lx, cy)], fill=ink, width=9)
        d.rectangle([cx - w // 2 + 16, cy - 108, cx + w // 2 - 16, cy - 30],
                    fill=(220, 202, 172, 240), outline=ink, width=5)
        for gx in range(int(cx - w // 2 + 60), int(cx + w // 2 - 60), 74):
            d.ellipse([gx, cy - 142, gx + 52, cy - 100], fill=(196, 120, 70, 235), outline=soft)
    stall(980, GROUND_Y - 60, 470, 360, (206, 96, 76, 235))
    stall(2520, GROUND_Y - 60, 470, 360, (84, 122, 140, 235))
    stall(700, GROUND_Y + 150, 640, 470, (84, 122, 140, 240))
    stall(2780, GROUND_Y + 150, 640, 470, (206, 96, 76, 240))
    # lantern strings across street
    for (y0, sag) in [(520, 130), (700, 110)]:
        pts = [(x, y0 + sag * math.sin(math.pi * (x - 500) / 2400)) for x in range(500, 2950, 90)]
        d.line(pts, fill=soft, width=4)
        for (lx, ly) in pts[2::3]:
            d.ellipse([lx - 40, ly + 8, lx + 40, ly + 92], fill=(224, 92, 68, 230), outline=ink, width=4)
    img = Image.alpha_composite(img, layer)
    return img.convert("RGB")
