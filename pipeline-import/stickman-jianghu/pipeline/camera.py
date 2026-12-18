"""Virtual camera (pan, zoom, shake, cuts) and notebook-style subtitle/bubble renderer."""

import math
import random
from typing import Dict, List, Optional, Tuple
from PIL import Image, ImageDraw, ImageFont

from .skeleton import apply_easing

OUT_W = 1080
OUT_H = 1920

FONT_SERIF_BOLD = "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc"
FONT_SANS_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"

_FONT_CACHE: Dict[Tuple[str, int], ImageFont.FreeTypeFont] = {}


def get_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    key = (path, size)
    if key not in _FONT_CACHE:
        # Index 2 in NotoCJK .ttc is SC (Simplified Chinese); fallback to 0 if needed
        try:
            _FONT_CACHE[key] = ImageFont.truetype(path, size=size, index=2)
        except Exception:
            _FONT_CACHE[key] = ImageFont.truetype(path, size=size, index=0)
    return _FONT_CACHE[key]


def evaluate_camera(
    cam_keyframes: List[dict],
    shakes: List[dict],
    t: float,
) -> Tuple[float, float, float]:
    """Return (cam_x, cam_y, zoom) in world coordinates at real time t."""
    prev_kf = cam_keyframes[0]
    next_kf = cam_keyframes[-1]
    for i in range(len(cam_keyframes) - 1):
        if cam_keyframes[i]["t"] <= t <= cam_keyframes[i + 1]["t"]:
            prev_kf = cam_keyframes[i]
            next_kf = cam_keyframes[i + 1]
            break
    else:
        if t >= cam_keyframes[-1]["t"]:
            prev_kf = cam_keyframes[-1]
            next_kf = cam_keyframes[-1]

    dt = next_kf["t"] - prev_kf["t"]
    ease = next_kf.get("ease", "ease_in_out")
    if ease == "cut" or dt <= 1e-6:
        u = 1.0 if t >= next_kf["t"] else 0.0
    else:
        u = apply_easing((t - prev_kf["t"]) / dt, ease)

    cx = prev_kf["x"] + (next_kf["x"] - prev_kf["x"]) * u
    cy = prev_kf["y"] + (next_kf["y"] - prev_kf["y"]) * u
    zoom = prev_kf["zoom"] + (next_kf["zoom"] - prev_kf["zoom"]) * u

    # Additive damped camera shake
    sx_off = 0.0
    sy_off = 0.0
    for idx, sh in enumerate(shakes):
        st = t - sh["t"]
        dur = sh["duration"]
        if 0.0 <= st <= dur:
            decay = (1.0 - st / dur) ** 1.6
            amp = sh["intensity"] * decay
            rng = random.Random(int(t * 1000) + idx * 97)
            sx_off += rng.uniform(-amp, amp)
            sy_off += rng.uniform(-amp, amp)

    return cx + sx_off, cy + sy_off, zoom


def crop_background(bg_img: Image.Image, cam_x: float, cam_y: float, zoom: float) -> Image.Image:
    """Crop and resize the world panorama to 1080x1920 for the current camera."""
    vw = OUT_W / zoom
    vh = OUT_H / zoom
    left = cam_x - vw * 0.5
    top = cam_y - vh * 0.5
    right = cam_x + vw * 0.5
    bottom = cam_y + vh * 0.5

    # Clamp strictly within panorama bounds
    W, H = bg_img.size
    if left < 0:
        right -= left
        left = 0
    if right > W:
        left -= (right - W)
        right = W
    if top < 0:
        bottom -= top
        top = 0
    if bottom > H:
        top -= (bottom - H)
        bottom = H

    crop = bg_img.crop((left, top, right, bottom))
    return crop.resize((OUT_W, OUT_H), Image.Resampling.BILINEAR)


def make_world_to_screen(cam_x: float, cam_y: float, zoom: float):
    def w2s(wx: float, wy: float) -> Tuple[float, float]:
        return (
            (wx - cam_x) * zoom + OUT_W * 0.5,
            (wy - cam_y) * zoom + OUT_H * 0.5,
        )
    return w2s


def draw_speech_bubble(
    draw: ImageDraw.ImageDraw,
    text: str,
    anchor_sx: float,
    anchor_sy: float,
    accent_color: Tuple[int, int, int, int] = (30, 30, 34, 245),
    alpha: float = 1.0,
):
    """Draw a clean ink-drawn notebook speech bubble clamped inside screen bounds."""
    font = get_font(FONT_SERIF_BOLD, 46)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    pad_x, pad_y = 32, 22
    bw = tw + pad_x * 2
    bh = th + pad_y * 2

    bx = max(44, min(OUT_W - bw - 44, anchor_sx - bw * 0.5))
    by = max(140, min(OUT_H - 420, anchor_sy - bh - 56))

    a_fill = int(255 * alpha)
    a_line = int(245 * alpha)

    # Subtle paper ink shadow
    draw.rounded_rectangle(
        [bx + 6, by + 6, bx + bw + 6, by + bh + 6],
        radius=20,
        fill=(30, 30, 34, int(55 * alpha)),
    )
    # Bubble box
    draw.rounded_rectangle(
        [bx, by, bx + bw, by + bh],
        radius=20,
        fill=(252, 250, 242, a_fill),
        outline=(accent_color[0], accent_color[1], accent_color[2], a_line),
        width=4,
    )
    # Pointer tail toward speaker
    tail_x = max(bx + 36, min(bx + bw - 36, anchor_sx))
    tip_x = max(bx + 24, min(bx + bw - 24, anchor_sx))
    draw.polygon(
        [(tail_x - 14, by + bh - 2), (tail_x + 14, by + bh - 2), (tip_x, by + bh + 28)],
        fill=(252, 250, 242, a_fill),
    )
    draw.line([(tail_x - 14, by + bh), (tip_x, by + bh + 28)], fill=(accent_color[0], accent_color[1], accent_color[2], a_line), width=4)
    draw.line([(tail_x + 14, by + bh), (tip_x, by + bh + 28)], fill=(accent_color[0], accent_color[1], accent_color[2], a_line), width=4)

    # Text
    tx = bx + pad_x - bbox[0]
    ty = by + pad_y - bbox[1]
    draw.text((tx, ty), text, font=font, fill=(24, 24, 28, int(255 * alpha)))


def draw_notebook_caption(
    draw: ImageDraw.ImageDraw,
    text: str,
    position: str = "bottom",
    subtext: Optional[str] = None,
    alpha: float = 1.0,
):
    """Draw calligraphic notebook-margin title or bottom narration/cliffhanger caption."""
    if position == "top_title":
        font = get_font(FONT_SERIF_BOLD, 52)
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        cx = OUT_W * 0.5
        ty = 175
        # Small vermilion wuxia seal square on right
        sx = cx + tw * 0.5 + 26
        sy = ty + 8
        # Opaque notebook-paper plate so bamboo stalks/leaves cannot show through the title.
        plate_left = cx - tw * 0.5 - 28
        plate_right = sx + 34 + 18
        plate_top = ty - 16
        plate_bottom = ty + th + 16 + 18
        draw.rounded_rectangle(
            [plate_left, plate_top, plate_right, plate_bottom],
            radius=14,
            fill=(250, 247, 238, int(255 * alpha)),
        )
        draw.text((cx - tw * 0.5 - bbox[0], ty - bbox[1]), text, font=font, fill=(26, 26, 30, int(255 * alpha)))
        draw.line([(cx - tw * 0.5 - 16, ty + th + 16), (cx + tw * 0.5 + 16, ty + th + 16)], fill=(36, 36, 40, int(190 * alpha)), width=4)
        draw.rectangle([sx, sy, sx + 34, sy + 34], fill=(186, 42, 42, int(255 * alpha)))
        sfont = get_font(FONT_SERIF_BOLD, 22)
        draw.text((sx + 6, sy + 3), "武", font=sfont, fill=(250, 246, 236, int(245 * alpha)))
    else:
        # Bottom notebook margin caption (clean ink strip, no garish TV graphics)
        font = get_font(FONT_SERIF_BOLD, 46)
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        pad_x, pad_y = 40, 24
        bw = tw + pad_x * 2
        bh = th + pad_y * 2
        bx = (OUT_W - bw) * 0.5
        by = OUT_H - 285
        draw.rounded_rectangle(
            [bx, by, bx + bw, by + bh],
            radius=12,
            fill=(248, 245, 236, int(255 * alpha)),
            outline=(32, 32, 36, int(210 * alpha)),
            width=3,
        )
        draw.text((bx + pad_x - bbox[0], by + pad_y - bbox[1]), text, font=font, fill=(22, 22, 26, int(255 * alpha)))
        if subtext:
            sfont = get_font(FONT_SANS_BOLD, 30)
            sb = draw.textbbox((0, 0), subtext, font=sfont)
            stw = sb[2] - sb[0]
            draw.text(((OUT_W - stw) * 0.5 - sb[0], by + bh + 22 - sb[1]), subtext, font=sfont, fill=(140, 38, 46, int(235 * alpha)))
