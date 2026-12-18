"""VFX & physics: no-gore line shatter, 2D displacement wave, slash trails, sparks, emotions."""

import math
import random
from typing import Dict, List, Tuple
import numpy as np
from PIL import Image, ImageDraw

from .skeleton import HEAD_RADIUS, STROKE_W, compute_joints, sample_character_state


def build_shatter_pieces(char_cfg: dict, ground_y: float) -> List[dict]:
    """Snapshot a character's bones right at shatter_time into deterministic 2D physics pieces."""
    shatter_t = char_cfg.get("shatter_time")
    if shatter_t is None:
        return []
    state = sample_character_state(char_cfg, shatter_t - 0.002)
    if state is None:
        return []

    scale = char_cfg.get("scale", 1.0)
    joints = compute_joints(
        state["x"],
        ground_y,
        state["y_air"],
        state["facing"],
        state["pose"],
        scale=scale,
        grounded=state["grounded"],
        weapon_len=char_cfg.get("weapon_len", 130.0),
    )
    color = tuple(char_cfg.get("color", [26, 26, 28, 255]))
    launch_dir = char_cfg.get("shatter_dir", 1.0)  # +1 right, -1 left
    rng = random.Random(int(shatter_t * 1000) + hash(char_cfg["id"]) % 10000)

    pieces = []
    bone_pairs = [
        ("hip", "shoulder"),
        ("hip", "l_knee"), ("l_knee", "l_foot"),
        ("hip", "r_knee"), ("r_knee", "r_foot"),
        ("shoulder", "l_elbow"), ("l_elbow", "l_hand"),
        ("shoulder", "r_elbow"), ("r_elbow", "r_hand"),
        ("r_hand", "w_tip"),
    ]
    for a, b in bone_pairs:
        p0, p1 = joints[a], joints[b]
        cx, cy = (p0[0] + p1[0]) * 0.5, (p0[1] + p1[1]) * 0.5
        length = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
        pieces.append({
            "kind": "line",
            "t0": shatter_t,
            "x0": cx, "y0": cy,
            "vx": launch_dir * rng.uniform(220, 680) + rng.uniform(-120, 120),
            "vy": rng.uniform(-820, -240),
            "ang0": ang,
            "omega": rng.uniform(-14.0, 14.0),
            "length": length,
            "width": STROKE_W * scale * (0.65 if a == "r_hand" and b == "w_tip" else 0.92),
            "color": color,
        })

    # Head hollow circle piece
    hx, hy = joints["head"]
    pieces.append({
        "kind": "circle",
        "t0": shatter_t,
        "x0": hx, "y0": hy,
        "vx": launch_dir * rng.uniform(260, 620) + rng.uniform(-90, 90),
        "vy": rng.uniform(-900, -420),
        "ang0": 0.0,
        "omega": rng.uniform(-10.0, 10.0),
        "radius": HEAD_RADIUS * scale,
        "width": STROKE_W * scale * 0.9,
        "color": color,
    })
    return pieces


def _eval_piece_physics(p: dict, dt: float, ground_y: float) -> Tuple[float, float, float]:
    """Deterministic ballistic motion with 2 ground bounces and sliding friction."""
    g = 2300.0
    rest_y = ground_y - (p["radius"] if p["kind"] == "circle" else 6.0)
    x = p["x0"]
    y = p["y0"]
    vx = p["vx"]
    vy = p["vy"]
    ang = p["ang0"]
    omega = p["omega"]

    # Step in fixed 1/60s increments (max 2.5s of motion; after that fully settled)
    sim_dt = min(dt, 2.5)
    step = 1.0 / 60.0
    t = 0.0
    settled = False
    while t < sim_dt:
        h = min(step, sim_dt - t)
        if not settled:
            vy += g * h
            x += vx * h
            y += vy * h
            ang += omega * h
            if y >= rest_y:
                y = rest_y
                if abs(vy) > 95.0:
                    vy = -vy * 0.36
                    vx *= 0.62
                    omega *= 0.55
                else:
                    vy = 0.0
                    vx *= max(0.0, 1.0 - 7.0 * h)
                    omega *= max(0.0, 1.0 - 9.0 * h)
                    # Gently flatten line pieces onto ground
                    if p["kind"] == "line":
                        target = round(ang / math.pi) * math.pi
                        ang += (target - ang) * min(1.0, 12.0 * h)
                    if abs(vx) < 8.0 and abs(omega) < 0.2:
                        settled = True
        t += h
    return x, y, ang


def draw_shatter_pieces(
    draw: ImageDraw.ImageDraw,
    pieces: List[dict],
    sim_t: float,
    ground_y: float,
    world_to_screen,
    zoom: float,
):
    for p in pieces:
        dt = sim_t - p["t0"]
        if dt < 0:
            continue
        x, y, ang = _eval_piece_physics(p, dt, ground_y)
        sx, sy = world_to_screen(x, y)
        if p["kind"] == "circle":
            r = p["radius"] * zoom
            w = max(2, int(round(p["width"] * zoom)))
            draw.ellipse([sx - r, sy - r, sx + r, sy + r], outline=p["color"], width=w)
        else:
            half = p["length"] * 0.5 * zoom
            dx = math.cos(ang) * half
            dy = math.sin(ang) * half
            w = max(2, int(round(p["width"] * zoom)))
            draw.line([(sx - dx, sy - dy), (sx + dx, sy + dy)], fill=p["color"], width=w)


def apply_displacement_wave(
    bg_rgb: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    strength: float,
    t: float,
) -> np.ndarray:
    """Apply real 2D swirl + ripple pixel displacement to the background RGB crop."""
    H, W, _ = bg_rgb.shape
    pad = int(radius * 1.35) + 4
    x0 = max(0, int(cx) - pad)
    x1 = min(W, int(cx) + pad)
    y0 = max(0, int(cy) - pad)
    y1 = min(H, int(cy) + pad)
    if x1 <= x0 + 2 or y1 <= y0 + 2:
        return bg_rgb

    out = bg_rgb.copy()
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx = xx - cx
    dy = yy - cy
    dist = np.sqrt(dx * dx + dy * dy) + 1e-5
    norm_r = dist / max(radius, 1.0)
    mask = norm_r < 1.3

    env = np.where(mask, np.maximum(0.0, 1.0 - norm_r / 1.3) ** 1.6, 0.0)

    # Swirl + concentric shockwave ripple so notebook blue lines & ink bamboo visibly warp!
    ripple = np.sin(dist * 0.048 - t * 22.0) * strength * env
    swirl_ang = 0.95 * env * (0.70 + 0.30 * np.sin(t * 14.0 - dist * 0.02))

    cos_a = np.cos(swirl_ang)
    sin_a = np.sin(swirl_ang)
    rx = dx * cos_a - dy * sin_a
    ry = dx * sin_a + dy * cos_a

    ux = dx / dist
    uy = dy / dist
    src_x = np.clip(cx + rx + ux * ripple, 0, W - 1.001)
    src_y = np.clip(cy + ry + uy * ripple, 0, H - 1.001)

    # Fast bilinear interpolation
    ix = src_x.astype(np.int32)
    iy = src_y.astype(np.int32)
    fx = (src_x - ix)[..., None]
    fy = (src_y - iy)[..., None]

    p00 = bg_rgb[iy, ix].astype(np.float32)
    p10 = bg_rgb[iy, ix + 1].astype(np.float32)
    p01 = bg_rgb[iy + 1, ix].astype(np.float32)
    p11 = bg_rgb[iy + 1, ix + 1].astype(np.float32)

    interp = (
        p00 * (1.0 - fx) * (1.0 - fy)
        + p10 * fx * (1.0 - fy)
        + p01 * (1.0 - fx) * fy
        + p11 * fx * fy
    )
    out[y0:y1, x0:x1] = np.clip(interp, 0, 255).astype(np.uint8)
    return out


def draw_energy_wave(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    radius: float,
    t: float,
    alpha_scale: float = 1.0,
):
    """Draw the Purple Boss's massive swirling purple energy wave."""
    a_main = int(215 * alpha_scale)
    a_soft = int(110 * alpha_scale)
    a_core = int(235 * alpha_scale)

    # Outer swirling vortex arcs
    for ring in range(4):
        r = radius * (0.45 + ring * 0.19)
        spin = (t * 420.0 * (1 if ring % 2 == 0 else -1) + ring * 75.0) % 360.0
        bbox = [cx - r, cy - r * 1.18, cx + r, cy + r * 1.18]
        col = (123, 44, 191, max(30, a_main - ring * 35))
        draw.arc(bbox, start=spin, end=spin + 165, fill=col, width=max(4, int(18 - ring * 3)))
        draw.arc(bbox, start=spin + 190, end=spin + 310, fill=(199, 125, 255, a_soft), width=max(3, int(11 - ring * 2)))

    # Leading crescent energy blade (left-facing)
    cres_pts_outer = []
    cres_pts_inner = []
    steps = 20
    for i in range(steps + 1):
        ang = math.radians(105 + (i / steps) * 150)  # left arc
        ox = cx + math.cos(ang) * radius * 0.92
        oy = cy + math.sin(ang) * radius * 1.25
        ix = cx + math.cos(ang) * radius * 0.56 + radius * 0.18
        iy = cy + math.sin(ang) * radius * 0.95
        cres_pts_outer.append((ox, oy))
        cres_pts_inner.append((ix, iy))
    cres_poly = cres_pts_outer + list(reversed(cres_pts_inner))
    draw.polygon(cres_poly, fill=(157, 78, 221, int(180 * alpha_scale)))

    # Bright inner lavender-white core arc
    inner_pts = []
    for i in range(steps + 1):
        ang = math.radians(118 + (i / steps) * 124)
        inner_pts.append((cx + math.cos(ang) * radius * 0.78, cy + math.sin(ang) * radius * 1.08))
    draw.line(inner_pts, fill=(240, 215, 255, a_core), width=10)

    # Trailing purple ink speed streaks
    rng = random.Random(int(t * 30))
    for _ in range(10):
        sy = cy + rng.uniform(-radius * 0.95, radius * 0.95)
        sx0 = cx + rng.uniform(radius * 0.1, radius * 0.65)
        sx1 = sx0 + rng.uniform(radius * 0.4, radius * 1.1)
        draw.line([(sx0, sy), (sx1, sy + rng.uniform(-12, 12))], fill=(123, 44, 191, int(130 * alpha_scale)), width=rng.randint(3, 7))


def draw_slash_arc(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    radius: float,
    start_deg: float,
    end_deg: float,
    color: Tuple[int, int, int, int],
    width: int = 24,
):
    """Draw a bold tapered sword slash smear."""
    steps = 16
    outer = []
    inner = []
    for i in range(steps + 1):
        u = i / steps
        ang = math.radians(start_deg + (end_deg - start_deg) * u)
        taper = math.sin(u * math.pi)
        w = width * taper
        outer.append((cx + math.cos(ang) * (radius + w * 0.5), cy + math.sin(ang) * (radius + w * 0.5)))
        inner.append((cx + math.cos(ang) * (radius - w * 0.5), cy + math.sin(ang) * (radius - w * 0.5)))
    draw.polygon(outer + list(reversed(inner)), fill=color)


def draw_clash_sparks(
    draw: ImageDraw.ImageDraw,
    sx: float,
    sy: float,
    progress: float,
    zoom: float,
    accent=(255, 214, 102, 255),
):
    """Draw crisp anime X-clash sparks, star flash, and expanding shockwave ring."""
    if progress < 0.0 or progress > 1.0:
        return
    fade = max(0.0, 1.0 - progress)
    alpha = int(255 * fade)

    # Expanding shockwave ring
    r = (22 + progress * 155) * zoom
    ring_w = max(2, int(8 * fade * zoom))
    draw.ellipse([sx - r, sy - r, sx + r, sy + r], outline=(35, 35, 42, int(170 * fade)), width=ring_w)

    # 4-point star flash at impact
    if progress < 0.45:
        sf = (1.0 - progress / 0.45) * 95 * zoom
        for ang_deg in (0, 45, 90, 135):
            rad = math.radians(ang_deg)
            l = sf if ang_deg % 90 == 0 else sf * 0.65
            draw.line(
                [(sx - math.cos(rad) * l, sy - math.sin(rad) * l),
                 (sx + math.cos(rad) * l, sy + math.sin(rad) * l)],
                fill=(255, 250, 220, int(255 * (1.0 - progress / 0.45))),
                width=max(3, int(9 * zoom * (1.0 - progress / 0.45))),
            )

    # Radiating spark streaks
    rng = random.Random(909)
    for _ in range(14):
        ang = rng.uniform(0, math.tau)
        d0 = (16 + progress * rng.uniform(75, 195)) * zoom
        d1 = d0 + rng.uniform(18, 52) * zoom * fade
        col = (accent[0], accent[1], accent[2], alpha)
        draw.line(
            [(sx + math.cos(ang) * d0, sy + math.sin(ang) * d0),
             (sx + math.cos(ang) * d1, sy + math.sin(ang) * d1)],
            fill=col,
            width=max(2, int(4.5 * zoom)),
        )


def draw_iai_flash(draw: ImageDraw.ImageDraw, W: int, H: int, progress: float, y_center: float):
    """Razor-sharp horizontal/diagonal Iai slash line across the entire frame."""
    if progress < 0.0 or progress > 1.0:
        return
    fade = max(0.0, 1.0 - progress)
    y0 = y_center + 65
    y1 = y_center - 65
    # Purple outer flash
    draw.line([(0, y0), (W, y1)], fill=(157, 78, 221, int(220 * fade)), width=max(4, int(34 * fade)))
    # Pure white inner cut line
    draw.line([(0, y0), (W, y1)], fill=(255, 255, 255, int(255 * fade)), width=max(2, int(14 * fade)))


def draw_emotion_symbol(
    draw: ImageDraw.ImageDraw,
    kind: str,
    sx: float,
    sy: float,
    zoom: float,
    t: float,
):
    """Draw minimalist comic emotion symbol above a character's head."""
    s = zoom
    if kind == "!":
        # Bold ink exclamation mark with 3 burst ticks
        ink = (210, 38, 48, 245)
        draw.line([(sx, sy - 58 * s), (sx, sy - 20 * s)], fill=ink, width=max(4, int(10 * s)))
        r = 6 * s
        draw.ellipse([sx - r, sy - 10 * s - r, sx + r, sy - 10 * s + r], fill=ink)
        for ang_deg in (-135, -90, -45):
            rad = math.radians(ang_deg)
            draw.line(
                [(sx + math.cos(rad) * 44 * s, sy - 38 * s + math.sin(rad) * 44 * s),
                 (sx + math.cos(rad) * 62 * s, sy - 38 * s + math.sin(rad) * 62 * s)],
                fill=ink,
                width=max(2, int(4 * s)),
            )
    elif kind == "glint":
        # 4-point anime blade/eye glint
        pulse = 0.75 + 0.25 * math.sin(t * 28.0)
        l = 36 * s * pulse
        col = (29, 99, 220, 235)
        draw.polygon([(sx, sy - l), (sx + l * 0.2, sy), (sx, sy + l), (sx - l * 0.2, sy)], fill=col)
        draw.polygon([(sx - l, sy), (sx, sy + l * 0.2), (sx + l, sy), (sx, sy - l * 0.2)], fill=col)
    elif kind == "aura":
        # Menacing vertical purple/dark pressure lines rising around Boss
        rng = random.Random(int(t * 15))
        for _ in range(9):
            ax = sx + rng.uniform(-95, 95) * s
            ay0 = sy + rng.uniform(40, 220) * s
            ay1 = ay0 - rng.uniform(70, 160) * s
            draw.line([(ax, ay0), (ax, ay1)], fill=(123, 44, 191, rng.randint(75, 165)), width=max(2, int(4 * s)))
    elif kind == "sweat":
        col = (70, 145, 225, 230)
        draw.polygon([(sx, sy - 30 * s), (sx + 10 * s, sy - 8 * s), (sx - 10 * s, sy - 8 * s)], fill=col)
        draw.ellipse([sx - 10 * s, sy - 16 * s, sx + 10 * s, sy + 2 * s], fill=col)
