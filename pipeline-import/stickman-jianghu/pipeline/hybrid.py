"""Hybrid production pipeline: procedural story segments + AI-generated combat clips.

The procedural engine renders *exact* 1080x1920 keyframes (no text / UI) that are fed to a
video model as image / first-frame / last-frame references, so AI combat clips inherit the
same notebook-paper ink-wash background, camera framing and stickman character designs.
Procedural story clips (intro / outro) are authored so their boundary frames equal those
keyframes, giving seamless cuts.  All clips are then normalised and stitched with one
unified procedural wuxia audio track.

CLI
---
  python -m pipeline.hybrid keyframes  SCENE.json OUT_DIR [--only NAME ...]
  python -m pipeline.hybrid render     SCENE.json OUT.mp4
  python -m pipeline.hybrid stitch     --clips A.mp4 B.mp4 ... --out OUT.mp4 [--audio-spec SPEC.json] [--xfade SEC]
  python -m pipeline.hybrid build-demo [--ai-shot1 P] [--ai-shot2 P] [--out P]
  python -m pipeline.hybrid compare    REF.png VIDEO (--at SEC | --frame N | --last) [--out PNG]
"""

import argparse
import json
import math
import os
import subprocess
import tempfile
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .audio import synthesize_episode_audio
from .background import GROUND_Y, generate_background, generate_hall_background, generate_mountain_background, generate_fortress_background, generate_huashan_background, generate_inn_background, generate_bamboo2_background, generate_market_background, _draw_bamboo_leaf
from .camera import (
    OUT_H,
    OUT_W,
    crop_background,
    draw_notebook_caption,
    draw_speech_bubble,
    make_world_to_screen,
)
from .skeleton import (
    DEFAULT_WEAPON_LEN,
    POSE_LIBRARY,
    apply_easing,
    compute_joints,
    draw_stickman,
    interpolate_pose,
)
from .vfx import draw_emotion_symbol

FPS = 30
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_BG_CACHE: Dict[tuple, Image.Image] = {}


def get_panorama(seed: int = 42, kind: str = "bamboo") -> Image.Image:
    key = (kind, seed)
    if key not in _BG_CACHE:
        if kind == "hall":
            _BG_CACHE[key] = generate_hall_background(seed=seed, exit_door=False)
        elif kind == "hall_exit":
            _BG_CACHE[key] = generate_hall_background(seed=seed, exit_door=True)
        elif kind == "inn":
            _BG_CACHE[key] = generate_inn_background(seed=seed)
        elif kind == "bamboo2":
            _BG_CACHE[key] = generate_bamboo2_background(seed=seed)
        elif kind == "market":
            _BG_CACHE[key] = generate_market_background(seed=seed)
        elif kind == "huashan":
            _BG_CACHE[key] = generate_huashan_background(seed=seed)
        elif kind == "fortress":
            _BG_CACHE[key] = generate_fortress_background(seed=seed)
        elif kind == "mountain":
            _BG_CACHE[key] = generate_mountain_background(seed=seed)
        else:
            _BG_CACHE[key] = generate_background(seed=seed)
    return _BG_CACHE[key]


# --------------------------------------------------------------------------------------
# Character / prop sampling
# --------------------------------------------------------------------------------------

def _resolve_pose(kf: dict) -> Dict[str, float]:
    pose = dict(POSE_LIBRARY[kf.get("pose", "stand_calm")])
    pose.update(kf.get("pose_override", {}))
    return pose


def _lerp(a, b, u):
    return a + (b - a) * u


def sample_track(kfs: List[dict], t: float) -> Optional[dict]:
    """Sample a character track. Keyframes: t, x, y_air, facing, pose, pose_override, ease, visible, has_weapon."""
    if not kfs:
        return None
    if t < kfs[0]["t"] - 1e-9 and not kfs[0].get("hold_before", True):
        return None
    prev_kf, next_kf = kfs[0], kfs[-1]
    for i in range(len(kfs) - 1):
        if kfs[i]["t"] <= t <= kfs[i + 1]["t"]:
            prev_kf, next_kf = kfs[i], kfs[i + 1]
            break
    else:
        if t >= kfs[-1]["t"]:
            prev_kf = next_kf = kfs[-1]
    if not prev_kf.get("visible", True):
        return None
    dt = next_kf["t"] - prev_kf["t"]
    u = 0.0 if dt <= 1e-9 else apply_easing((t - prev_kf["t"]) / dt, next_kf.get("ease", "ease_in_out"))
    y_air = _lerp(prev_kf.get("y_air", 0.0), next_kf.get("y_air", 0.0), u)
    arc = next_kf.get("jump_arc", 0.0)
    if arc > 0 and dt > 1e-9:
        ru = max(0.0, min(1.0, (t - prev_kf["t"]) / dt))
        y_air += 4.0 * arc * ru * (1.0 - ru)
    facing = prev_kf.get("facing", 1) if u < 0.5 else next_kf.get("facing", prev_kf.get("facing", 1))
    if dt <= 1e-9:
        facing = prev_kf.get("facing", 1)
    return {
        "x": _lerp(prev_kf["x"], next_kf["x"], u),
        "y_air": y_air,
        "facing": facing,
        "pose": interpolate_pose(_resolve_pose(prev_kf), _resolve_pose(next_kf), u),
        "grounded": (y_air <= 1.0) and prev_kf.get("grounded", True) and next_kf.get("grounded", prev_kf.get("grounded", True)),
        "has_weapon": prev_kf.get("has_weapon", True) if u < 0.5 else next_kf.get("has_weapon", prev_kf.get("has_weapon", True)),
        "scale": _lerp(prev_kf.get("scale", 1.0), next_kf.get("scale", prev_kf.get("scale", 1.0)), u),
        "ground_dy": _lerp(prev_kf.get("ground_dy", 0.0), next_kf.get("ground_dy", prev_kf.get("ground_dy", 0.0)), u),
    }


def eval_camera(scene: dict, t: float) -> Tuple[float, float, float]:
    kfs = scene["camera_keyframes"]
    prev_kf, next_kf = kfs[0], kfs[-1]
    for i in range(len(kfs) - 1):
        if kfs[i]["t"] <= t <= kfs[i + 1]["t"]:
            prev_kf, next_kf = kfs[i], kfs[i + 1]
            break
    else:
        if t >= kfs[-1]["t"]:
            prev_kf = next_kf = kfs[-1]
    dt = next_kf["t"] - prev_kf["t"]
    u = 0.0 if dt <= 1e-9 else apply_easing((t - prev_kf["t"]) / dt, next_kf.get("ease", "ease_in_out"))
    return (
        _lerp(prev_kf["x"], next_kf["x"], u),
        _lerp(prev_kf["y"], next_kf["y"], u),
        _lerp(prev_kf["zoom"], next_kf["zoom"], u),
    )


def _rot(px, py, cx, cy, deg):
    a = math.radians(deg)
    dx, dy = px - cx, py - cy
    return (cx + dx * math.cos(a) - dy * math.sin(a), cy + dx * math.sin(a) + dy * math.cos(a))


def draw_prop_dadao_ground(draw, w2s, zoom, x, y, angle_deg, color=(26, 26, 28, 255), scale=1.0, length=172.0):
    """A bandit broadsword lying on the ground (world coords, angle in degrees, 0 = pointing +x)."""
    a = math.radians(angle_deg)
    ux, uy = math.cos(a), math.sin(a)
    nx, ny = -uy, ux
    L = length * scale
    sw = 11.0 * zoom * scale
    p0 = (x, y)
    steps = 12
    spine, edge = [], []
    for i in range(steps + 1):
        s = i / steps
        along = s * L
        bend = 0.13 * L * s ** 1.8
        cx, cy = x + ux * along + nx * bend, y + uy * along + ny * bend
        spine.append(w2s(cx + nx * sw * (0.30 + 0.10 * s) / zoom, cy + ny * sw * (0.30 + 0.10 * s) / zoom))
        edge.append(w2s(cx - nx * sw * (0.42 + 0.62 * s) / zoom, cy - ny * sw * (0.42 + 0.62 * s) / zoom))
    draw.polygon(spine + edge[::-1], fill=color)
    # handle + ring pommel behind the guard
    h0 = w2s(x - ux * 6 * scale, y - uy * 6 * scale)
    h1 = w2s(x - ux * 50 * scale, y - uy * 50 * scale)
    draw.line([h0, h1], fill=color, width=max(2, int(round(sw * 0.6))))
    rr = sw * 0.78
    rcx, rcy = w2s(x - ux * 60 * scale, y - uy * 60 * scale)
    draw.ellipse([rcx - rr, rcy - rr, rcx + rr, rcy + rr], outline=color, width=max(2, int(round(sw * 0.36))))


def draw_prop_basket(draw, w2s, zoom, x, y):
    ink = (70, 56, 40, 245)
    a = w2s(x - 62, y - 78); b = w2s(x + 62, y)
    draw.polygon([a, (b[0], a[1]), b, (a[0] + 14 * zoom, b[1])], fill=(232, 226, 210, 235), outline=ink)
    for i in range(1, 4):
        p0 = w2s(x - 62 + i * 31, y - 78); p1 = w2s(x - 48 + i * 28, y)
        draw.line([p0, p1], fill=ink, width=max(2, int(3 * zoom)))
    c = w2s(x, y - 78)
    draw.arc([c[0] - 52 * zoom, c[1] - 46 * zoom, c[0] + 52 * zoom, c[1] + 20 * zoom],
             start=180, end=360, fill=ink, width=max(2, int(4 * zoom)))
    p0 = w2s(x - 30, y - 112); p1 = w2s(x + 34, y - 78)
    draw.rectangle([p0, p1], fill=(250, 247, 238, 245), outline=ink, width=max(2, int(3 * zoom)))


def draw_prop_spear_stuck(draw, w2s, zoom, x, y):
    """Broken spear (short head half) stuck in roadside earth: short shaft,
    jagged splintered break clearly visible above ground, red tassel."""
    ink = (40, 36, 32, 255)
    base = w2s(x, y); top = w2s(x + 18, y - 138)
    draw.line([base, top], fill=ink, width=max(3, int(8 * zoom)))
    tip = w2s(x + 24, y - 188)
    draw.polygon([(top[0] - 12 * zoom, top[1]), (top[0] + 12 * zoom, top[1]), tip],
                 fill=(52, 54, 58, 255))
    for spread in (-16, 0, 16):
        e = w2s(x + 18 + spread, y - 92)
        draw.line([top, e], fill=(196, 32, 44, 235), width=max(2, int(4 * zoom)))
    # jagged break: splinters bursting from lower shaft above ground
    for dx, dy in [(-34, -52), (-20, -74), (30, -64), (42, -40)]:
        p0 = w2s(x + 6, y - 34); p1 = w2s(x + dx, y + dy)
        draw.line([p0, p1], fill=ink, width=max(2, int(3 * zoom)))
    for dx in (-40, -18, 20, 42):
        p0 = w2s(x + dx, y); p1 = w2s(x + dx * 0.6, y - 16)
        draw.line([p0, p1], fill=ink, width=max(2, int(3 * zoom)))

def draw_prop_spear_ground(draw, w2s, zoom, x, y, broken=False, flip=1):
    """Wooden spear lying on the ground: shaft + triangular head + red tassel.
    Broken variant: head half and shaft half separated with a jagged gap."""
    ink = (40, 36, 32, 255)
    gy = y - 6
    if not broken:
        a, b = w2s(x, gy), w2s(x + flip * 300, gy - 4)
        draw.line([a, b], fill=ink, width=max(3, int(7 * zoom)))
        hx, hy = w2s(x + flip * 300, gy - 4)
        tx, ty = w2s(x + flip * 356, gy - 6)
        draw.polygon([(hx, hy - 13 * zoom), (hx, hy + 13 * zoom), (tx, ty)], fill=(52, 54, 58, 255))
        for spread in (-16, 0, 16):
            ex, ey = w2s(x + flip * 262, gy + 16 + abs(spread) * 0.4)
            draw.line([(hx, hy), (ex, ey + spread * zoom * 0.4)], fill=(196, 32, 44, 235),
                      width=max(2, int(4 * zoom)))
    else:
        # shaft half (left), jagged break, head half kicked slightly right/up
        a, b = w2s(x, gy), w2s(x + flip * 150, gy - 2)
        draw.line([a, b], fill=ink, width=max(3, int(7 * zoom)))
        c, dd = w2s(x + flip * 196, gy - 14), w2s(x + flip * 318, gy - 22)
        draw.line([c, dd], fill=ink, width=max(3, int(7 * zoom)))
        hx, hy = dd
        tx, ty = w2s(x + flip * 374, gy - 26)
        draw.polygon([(hx, hy - 13 * zoom), (hx, hy + 13 * zoom), (tx, ty)], fill=(52, 54, 58, 255))
        for spread in (-16, 0, 16):
            ex, ey = w2s(x + flip * 282, gy + 2)
            draw.line([(hx, hy), (ex, ey + spread * zoom * 0.4)], fill=(196, 32, 44, 235),
                      width=max(2, int(4 * zoom)))
        # splinters at the break
        for dx, dy in [(162, -16), (174, -26), (184, -10)]:
            p0 = w2s(x + flip * dx, gy - 4)
            p1 = w2s(x + flip * (dx + 16), gy + dy)
            draw.line([p0, p1], fill=ink, width=max(2, int(3 * zoom)))

def draw_horse(draw, w2s, zoom, x, ground_y, t, facing=1, color=(96, 64, 44, 255), scale=1.0):
    """Stick-style horse: body, neck/head, 4 galloping legs, tail, mane, saddle."""
    f = 1 if facing >= 0 else -1
    s = scale
    def P(dx, dy):
        return w2s(x + f * dx * s, ground_y + dy * s)
    lw = max(3, int(13 * zoom * s))
    # legs (gallop phase)
    for i, (hx, ph) in enumerate([(-150, 0.0), (-118, 0.9), (128, 2.6), (160, 3.5)]):
        swing = math.sin(t * 9.0 + ph) * 74
        lift = max(0.0, math.cos(t * 9.0 + ph)) * 54
        hip = P(hx, -196); knee = P(hx + swing * 0.55, -104 - lift * 0.5)
        hoof = P(hx + swing, -lift)
        draw.line([hip, knee, hoof], fill=color, width=lw, joint="curve")
    # tail
    tail = [P(-196, -252), P(-262, -196 + math.sin(t * 9.0) * 16), P(-286, -96)]
    draw.line(tail, fill=(44, 32, 24, 255), width=max(3, int(15 * zoom * s)), joint="curve")
    # body
    draw.line([P(-188, -248), P(150, -262)], fill=color, width=max(6, int(88 * zoom * s)))
    # neck + head
    draw.line([P(138, -258), P(238, -372)], fill=color, width=max(5, int(44 * zoom * s)))
    draw.line([P(238, -372), P(322, -330)], fill=color, width=max(4, int(30 * zoom * s)))
    ear = P(226, -398); draw.polygon([P(212, -376), ear, P(244, -380)], fill=color)
    eye = P(262, -356); er = max(2, 5 * zoom * s)
    draw.ellipse([eye[0] - er, eye[1] - er, eye[0] + er, eye[1] + er], fill=(24, 22, 20, 255))
    # mane
    mane = [P(128, -286), P(176, -356), P(222, -398)]
    draw.line(mane, fill=(44, 32, 24, 255), width=max(3, int(17 * zoom * s)), joint="curve")
    # saddle + blanket
    draw.polygon([P(-72, -292), P(66, -296), P(80, -238), P(-58, -234)],
                 fill=(178, 52, 48, 245), outline=(90, 30, 28, 255))
    draw.line([P(-46, -300), P(44, -302)], fill=(70, 46, 30, 255), width=max(3, int(13 * zoom * s)))
    return P(-4, -300)  # saddle top (world->screen)


def draw_ink_leaf(draw, w2s, zoom, x, y, angle_deg, size=1.0, color=(34, 36, 38, 210)):
    sx, sy = w2s(x, y)
    _draw_bamboo_leaf(draw, sx, sy, angle_deg, 62 * size * zoom, 13 * size * zoom, color)


# --------------------------------------------------------------------------------------
# Frame rendering
# --------------------------------------------------------------------------------------

def render_scene_frame(scene: dict, t: float, ui: bool = True) -> Image.Image:
    """Render one 1080x1920 RGB frame of a hybrid scene at time t (seconds)."""
    bg = get_panorama(int(scene.get("bg_seed", 42)), scene.get("bg_kind", "bamboo"))
    cam_x, cam_y, zoom = eval_camera(scene, t)
    frame = crop_background(bg, cam_x, cam_y, zoom).convert("RGBA")
    base_w2s = make_world_to_screen(cam_x, cam_y, zoom)

    SS = 2  # supersample foreground (characters/props) for smooth brush edges
    fg = Image.new("RGBA", (OUT_W * SS, OUT_H * SS), (0, 0, 0, 0))
    draw = ImageDraw.Draw(fg, "RGBA")
    _w2s_orig = base_w2s
    base_w2s = lambda x, y: (lambda p: (p[0] * SS, p[1] * SS))(_w2s_orig(x, y))
    zoom = zoom * SS

    # props (e.g., dropped broadsword)
    for pr in scene.get("props", []):
        if pr.get("t_start", -1e9) <= t <= pr.get("t_end", 1e9):
            if pr["kind"] == "basket":
                draw_prop_basket(draw, base_w2s, zoom, pr["x"], pr.get("y", GROUND_Y))
            elif pr["kind"] == "broken_spear_stuck":
                draw_prop_spear_stuck(draw, base_w2s, zoom, pr["x"], pr.get("y", GROUND_Y))
            elif pr["kind"] in ("spear_ground", "broken_spear_ground"):
                draw_prop_spear_ground(draw, base_w2s, zoom, pr["x"], pr.get("y", GROUND_Y),
                                       broken=(pr["kind"] == "broken_spear_ground"),
                                       flip=pr.get("flip", 1))
            elif pr["kind"] == "dadao_ground":
                draw_prop_dadao_ground(draw, base_w2s, zoom, pr["x"], pr["y"], pr.get("angle", 0),
                                       color=tuple(pr.get("color", [26, 26, 28, 255])), scale=pr.get("scale", 1.0))

    # horses with riders (rider drawn as seated stickman on saddle)
    for hs in scene.get("horses", []):
        st = sample_track(hs["keyframes"], t)
        if st is None:
            continue
        hscale = hs.get("scale", 1.0) * st.get("scale", 1.0)
        hground = GROUND_Y + st.get("ground_dy", 0.0)
        draw_horse(draw, base_w2s, zoom, st["x"], hground, t + hs.get("phase", 0.0),
                   facing=st["facing"], color=tuple(hs.get("color", [96, 64, 44, 255])), scale=hscale)
        # rider: seated pose, hips at saddle height
        rj = compute_joints(st["x"] - 4 * hscale, hground - 258 * hscale, 0.0, st["facing"],
                            POSE_LIBRARY["seated_master"], scale=hscale * 0.96,
                            grounded=True, weapon_len=0)
        # bob with gallop
        bob = math.sin((t + hs.get("phase", 0.0)) * 9.0 + 0.6) * 7 * hscale
        rj = {k: (v[0], v[1] + bob) for k, v in rj.items()}
        draw_stickman(draw, rj, base_w2s, zoom, color=tuple(hs["rider_color"]),
                      has_weapon=False, headband=hs.get("headband", True),
                      facing=st["facing"], t=t, scale=hscale * 0.96,
                      headband_color=tuple(hs["headband_color"]) if hs.get("headband_color") else None)

    heads: Dict[str, Tuple[float, float]] = {}
    for ch in scene.get("characters", []):
        st = sample_track(ch["keyframes"], t)
        if st is None:
            continue
        scale = ch.get("scale", 1.0) * st.get("scale", 1.0)
        wtype = ch.get("weapon_type", "katana")
        wlen = ch.get("weapon_len", DEFAULT_WEAPON_LEN.get(wtype, 152.0))
        joints = compute_joints(st["x"], GROUND_Y + st.get("ground_dy", 0.0), st["y_air"], st["facing"], st["pose"],
                                scale=scale, grounded=st["grounded"], weapon_len=wlen)
        rot = ch.get("rotate")
        w2s = base_w2s
        if rot:
            # rotate the whole figure around a world pivot (used for sprawled / tumbling bodies)
            piv = rot.get("pivot", "hip")
            px, py = joints[piv]
            ang = rot["deg"]
            joints = {k: _rot(v[0], v[1], px, py, ang) for k, v in joints.items()}
        heads[ch["id"]] = _w2s_orig(*joints["head"])
        # soft contact shadow under feet
        fx0, fy0 = base_w2s(*joints["l_foot"]); fx1, fy1 = base_w2s(*joints["r_foot"])
        sh_cx, sh_cy = (fx0 + fx1) / 2, max(fy0, fy1) + 6 * zoom
        sh_rx = max(46 * zoom, abs(fx1 - fx0) * 0.75)
        draw.ellipse([sh_cx - sh_rx, sh_cy - 9 * zoom, sh_cx + sh_rx, sh_cy + 9 * zoom],
                     fill=(40, 42, 46, 58))
        draw_stickman(
            draw, joints, w2s, zoom,
            color=tuple(ch["color"]),
            weapon_color=tuple(ch["weapon_color"]) if ch.get("weapon_color") else None,
            weapon_glow=tuple(ch["weapon_glow"]) if ch.get("weapon_glow") else None,
            has_weapon=st["has_weapon"] and ch.get("has_weapon", True),
            headband=ch.get("headband", False),
            bamboo_hat=ch.get("bamboo_hat", False),
            facing=st["facing"],
            t=t + ch.get("ribbon_t_offset", 0.0),
            scale=scale,
            weapon_type=wtype,
            headband_color=tuple(ch["headband_color"]) if ch.get("headband_color") else None,
            crimson_sash=ch.get("crimson_sash", False) or ch.get("accessory") in ("crimson_sash", "bandit_chief"),
            beard=ch.get("beard", False),
            topknot=ch.get("topknot", False),
        )

    # drifting ink leaves (deterministic trajectories)
    for lf in scene.get("leaves", []):
        if lf.get("t_start", -1e9) <= t <= lf.get("t_end", 1e9):
            lt = t - lf.get("t_start", 0.0) + lf.get("phase_t", 0.0)
            x = lf["x"] + lf.get("vx", -18.0) * lt + lf.get("sway", 22.0) * math.sin(lt * lf.get("sway_f", 1.7) + lf.get("phase", 0.0))
            y = lf["y"] + lf.get("vy", 26.0) * lt
            ang = lf.get("angle", 30.0) + lf.get("spin", 40.0) * lt
            draw_ink_leaf(draw, base_w2s, zoom, x, y, ang, lf.get("size", 1.0), tuple(lf.get("color", [34, 36, 38, 210])))

    for em in scene.get("emotions", []):
        if em["t_start"] <= t <= em["t_end"]:
            if em["target"] in heads:
                hx, hy = heads[em["target"]]
                fi = min(1.0, (t - em["t_start"]) / 0.12)
                fo = min(1.0, (em["t_end"] - t) / 0.12)
                if min(fi, fo) > 0.05:
                    draw_emotion_symbol(draw, em["kind"], hx * SS + em.get("dx", 0) * zoom, hy * SS + em.get("dy", -70) * zoom, zoom, t)

    fg = fg.resize((OUT_W, OUT_H), Image.LANCZOS)
    out = Image.alpha_composite(frame, fg)

    if ui:
        uil = Image.new("RGBA", (OUT_W, OUT_H), (0, 0, 0, 0))
        ud = ImageDraw.Draw(uil, "RGBA")
        for dlg in scene.get("dialogues", []):
            if dlg["t_start"] <= t <= dlg["t_end"]:
                fin = dlg.get("fade_in", 0.18)
                fout = dlg.get("fade_out", 0.18)
                a_in = 1.0 if fin <= 0 else min(1.0, (t - dlg["t_start"]) / fin)
                a_out = 1.0 if fout <= 0 else min(1.0, (dlg["t_end"] - t) / fout)
                alpha = max(0.0, min(a_in, a_out))
                if alpha <= 0.0:
                    continue
                if dlg.get("style", "bubble") == "bubble" and dlg.get("speaker") in heads:
                    hx, hy = heads[dlg["speaker"]]
                    draw_speech_bubble(ud, dlg["text"], hx + dlg.get("dx", 0), hy - 26 * zoom + dlg.get("dy", 0),
                                       accent_color=tuple(dlg.get("accent", [30, 30, 34, 245])), alpha=alpha)
                else:
                    draw_notebook_caption(ud, dlg["text"], position=dlg.get("position", "bottom"),
                                          subtext=dlg.get("subtext"), alpha=alpha)
        out = Image.alpha_composite(out, uil)
    return out.convert("RGB")


# --------------------------------------------------------------------------------------
# Keyframe export & procedural clip rendering
# --------------------------------------------------------------------------------------

def export_keyframes(scene_path: str, out_dir: str, only: Optional[List[str]] = None) -> List[str]:
    with open(scene_path, "r", encoding="utf-8") as f:
        spec = json.load(f)
    os.makedirs(out_dir, exist_ok=True)
    written = []
    for kf in spec["keyframes"]:
        if only and kf["name"] not in only:
            continue
        scene = spec["scenes"][kf["scene"]]
        img = render_scene_frame(scene, float(kf["t"]), ui=bool(kf.get("ui", False)))
        path = os.path.join(out_dir, f"{kf['name']}.png")
        img.save(path)
        written.append(path)
        print(f"  keyframe {kf['name']}: scene={kf['scene']} t={kf['t']} -> {path}")
    return written


def _ffmpeg_raw_writer(path: str, fps: int = FPS):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{OUT_W}x{OUT_H}", "-r", str(fps), "-i", "-", "-an",
           "-c:v", "libx264", "-preset", "slow", "-crf", "10", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", path]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)


def render_scene_clip(scene: dict, out_mp4: str, fps: int = FPS) -> str:
    duration = float(scene["duration"])
    n = int(round(duration * fps))
    proc = _ffmpeg_raw_writer(out_mp4, fps)
    for i in range(n):
        t = i / fps
        img = render_scene_frame(scene, t, ui=True)
        # Optional exact boundary pinning: force first/last frame to equal a reference render
        pin_first = scene.get("pin_first")
        pin_last = scene.get("pin_last")
        if i == 0 and pin_first:
            img = render_scene_frame(scene["_pin_scenes"][pin_first["scene"]], float(pin_first["t"]), ui=False)
        if i == n - 1 and pin_last:
            img = render_scene_frame(scene["_pin_scenes"][pin_last["scene"]], float(pin_last["t"]), ui=False)
        proc.stdin.write(img.tobytes())
    proc.stdin.close()
    err = proc.stderr.read().decode()
    if proc.wait() != 0:
        raise RuntimeError(err)
    return out_mp4


def render_clip_from_spec(scene_path: str, clip_name: str, out_mp4: str) -> str:
    with open(scene_path, "r", encoding="utf-8") as f:
        spec = json.load(f)
    scene = dict(spec["scenes"][clip_name])
    scene["_pin_scenes"] = spec["scenes"]
    return render_scene_clip(scene, out_mp4, int(spec.get("fps", FPS)))


# --------------------------------------------------------------------------------------
# Probing / normalising / stitching
# --------------------------------------------------------------------------------------

def probe(path: str) -> dict:
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
           "-show_entries", "stream=width,height,r_frame_rate,nb_read_frames,duration:format=duration",
           "-of", "json", path]
    info = json.loads(subprocess.check_output(cmd))
    st = info["streams"][0]
    num, den = st["r_frame_rate"].split("/")
    fps = float(num) / float(den or 1)
    frames = int(st.get("nb_read_frames") or 0)
    dur = float(st.get("duration") or info["format"]["duration"])
    has_audio = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index",
                                "-of", "csv=p=0", path], capture_output=True, text=True).stdout.strip() != ""
    return {"width": st["width"], "height": st["height"], "fps": fps, "frames": frames, "duration": dur, "has_audio": has_audio}


def normalize_clip(src: str, dst: str, fps: int = FPS, trim_start: float = 0.0, trim_end: Optional[float] = None) -> dict:
    """Scale/crop to 1080x1920 (cover), convert fps, drop audio. Returns probe of result."""
    vf = (f"scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=increase:flags=lanczos,"
          f"crop={OUT_W}:{OUT_H},fps={fps},setsar=1,format=yuv420p")
    cmd = ["ffmpeg", "-y", "-v", "error"]
    if trim_start:
        cmd += ["-ss", f"{trim_start:.4f}"]
    cmd += ["-i", src]
    if trim_end is not None:
        cmd += ["-t", f"{max(0.0, trim_end - trim_start):.4f}"]
    cmd += ["-vf", vf, "-an", "-c:v", "libx264", "-preset", "slow", "-crf", "12", "-pix_fmt", "yuv420p", dst]
    subprocess.run(cmd, check=True)
    return probe(dst)


def build_audio_spec_from_timeline(segments: List[dict], extra: Optional[dict] = None) -> dict:
    total = segments[-1]["end"] if segments else 0.0
    spec = {"duration": total, "combat_music_start": None, "combat_music_end": None,
            "audio_cues": [], "silence_windows": [], "segments": segments}
    if extra:
        spec.update(extra)
    return spec


def synthesize_timeline_audio(spec: dict, wav_path: str):
    """Unified procedural wuxia track. Uses pipeline.audio (guzheng intro, taiko combat, SFX, silence)."""
    ep = dict(spec)
    dur = float(spec["duration"])
    if ep.get("combat_music_start") is None:
        ep["combat_music_start"] = dur + 10  # disabled
        ep["combat_music_end"] = dur + 10
    synthesize_episode_audio(ep, wav_path)


def stitch(clips: List[str], out_mp4: str, audio_spec: Optional[dict] = None, xfade: float = 0.0,
           keep_clip_audio: bool = False, fps: int = FPS, work_dir: Optional[str] = None) -> dict:
    """Normalise + concatenate clips, mux unified procedural audio. Returns timeline info."""
    tmp_root = work_dir or tempfile.mkdtemp(prefix="hybrid_stitch_")
    os.makedirs(tmp_root, exist_ok=True)
    norm = []
    for i, c in enumerate(clips):
        p = c if isinstance(c, str) else c["path"]
        dst = os.path.join(tmp_root, f"norm_{i:02d}.mp4")
        if isinstance(c, dict):
            normalize_clip(p, dst, fps, c.get("trim_start", 0.0), c.get("trim_end"))
        else:
            normalize_clip(p, dst, fps)
        norm.append(dst)

    segments = []
    t = 0.0
    for i, p in enumerate(norm):
        info = probe(p)
        d = info["frames"] / fps if info["frames"] else info["duration"]
        start = t if i == 0 else t - (xfade if xfade > 0 else 0.0)
        segments.append({"index": i, "source": clips[i] if isinstance(clips[i], str) else clips[i]["path"],
                         "start": round(start, 4), "end": round(start + d, 4), "frames": info["frames"]})
        t = start + d
    total = t

    silent = os.path.join(tmp_root, "video_only.mp4")
    if xfade > 0 and len(norm) > 1:
        cmd = ["ffmpeg", "-y", "-v", "error"]
        for p in norm:
            cmd += ["-i", p]
        fc = []
        prev = "[0:v]"
        off = 0.0
        for i in range(1, len(norm)):
            off = segments[i]["start"]
            outl = f"[v{i}]"
            fc.append(f"{prev}[{i}:v]xfade=transition=fade:duration={xfade}:offset={off:.4f}{outl}")
            prev = outl
        cmd += ["-filter_complex", ";".join(fc), "-map", prev, "-an", "-c:v", "libx264", "-preset", "slow",
                "-crf", "14", "-pix_fmt", "yuv420p", "-r", str(fps), silent]
        subprocess.run(cmd, check=True)
    else:
        lst = os.path.join(tmp_root, "list.txt")
        with open(lst, "w") as f:
            for p in norm:
                f.write(f"file '{os.path.abspath(p)}'\n")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", silent], check=True)

    os.makedirs(os.path.dirname(os.path.abspath(out_mp4)), exist_ok=True)
    if audio_spec is None:
        audio_spec = {"duration": total, "combat_music_start": 0.0, "combat_music_end": total}
    audio_spec = dict(audio_spec)
    audio_spec["duration"] = total
    wav = os.path.join(tmp_root, "unified.wav")
    synthesize_timeline_audio(audio_spec, wav)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", silent, "-i", wav, "-map", "0:v:0", "-map", "1:a:0",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-t", f"{total:.4f}",
                    "-movflags", "+faststart", out_mp4], check=True)
    tl = {"output": out_mp4, "duration": round(total, 4), "segments": segments, "audio_wav": wav}
    with open(os.path.splitext(out_mp4)[0] + ".timeline.json", "w", encoding="utf-8") as f:
        json.dump(tl, f, ensure_ascii=False, indent=2)
    return tl


def compare_frames(ref_png: str, video: str, at: Optional[float] = None, frame: Optional[int] = None,
                   last: bool = False, out_png: Optional[str] = None) -> dict:
    """Compare a decoded video frame against a reference PNG (seam check)."""
    with tempfile.TemporaryDirectory() as tmp:
        fp = os.path.join(tmp, "f.png")
        if last:
            info = probe(video)
            frame = info["frames"] - 1
        if frame is not None:
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", video, "-vf", f"select=eq(n\\,{frame})", "-vsync", "0",
                            "-frames:v", "1", fp], check=True)
        else:
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{at:.4f}", "-i", video, "-frames:v", "1", fp], check=True)
        a = np.asarray(Image.open(ref_png).convert("RGB")).astype(np.float32)
        b_img = Image.open(fp).convert("RGB")
        if b_img.size != (a.shape[1], a.shape[0]):
            b_img = b_img.resize((a.shape[1], a.shape[0]), Image.LANCZOS)
        b = np.asarray(b_img).astype(np.float32)
        diff = np.abs(a - b)
        res = {"mean_abs_diff": float(diff.mean()), "max_abs_diff": float(diff.max()),
               "pct_pixels_diff_gt_24": float((diff.max(axis=2) > 24).mean() * 100.0)}
        if out_png:
            side = Image.new("RGB", (a.shape[1] * 2 // 2, a.shape[0] // 2))
            side.paste(Image.open(ref_png).convert("RGB").resize((a.shape[1] // 2, a.shape[0] // 2)), (0, 0))
            side.paste(b_img.resize((a.shape[1] // 2, a.shape[0] // 2)), (a.shape[1] // 2, 0))
            side.save(out_png)
        return res


# --------------------------------------------------------------------------------------
# Demo helpers & CLI
# --------------------------------------------------------------------------------------

DEMO_DIR = os.path.join(ROOT, "hybrid_assets", "shen_qingyi")
DEMO_SPEC = os.path.join(DEMO_DIR, "scene_shen_qingyi.json")


def render_demo_assets(spec_path: str = DEMO_SPEC, out_dir: str = DEMO_DIR) -> dict:
    """Export the 3 zero-UI reference keyframes + procedural intro/outro story clips."""
    os.makedirs(out_dir, exist_ok=True)
    out = {"keyframes": export_keyframes(spec_path, out_dir)}
    out["intro"] = render_clip_from_spec(spec_path, "intro_story", os.path.join(out_dir, "intro_story.mp4"))
    out["outro"] = render_clip_from_spec(spec_path, "outro_story", os.path.join(out_dir, "outro_story.mp4"))
    return out


def build_demo(ai_shot1: str, ai_shot2: str, out_mp4: str, asset_dir: str = DEMO_DIR,
               audio_spec_path: Optional[str] = None, xfade: float = 0.0) -> dict:
    """Stitch intro -> AI shot 1 -> AI shot 2 -> outro with one unified wuxia audio track."""
    intro = os.path.join(asset_dir, "intro_story.mp4")
    outro = os.path.join(asset_dir, "outro_story.mp4")
    clips = [intro, ai_shot1, ai_shot2, outro]
    for c in clips:
        if not os.path.exists(c):
            raise FileNotFoundError(c)
    # probe normalised durations to place cues on the stitched timeline
    durs = [probe(c)["duration"] for c in clips]
    starts = [0.0]
    for d in durs[:-1]:
        starts.append(starts[-1] + d - xfade)
    total = starts[-1] + durs[-1]
    if audio_spec_path:
        with open(audio_spec_path, "r", encoding="utf-8") as f:
            spec = json.load(f)
    else:
        s_intro, s1, s2, s_out = starts
        spec = {
            "duration": total,
            "combat_music_start": s1,
            "combat_music_end": s_out + 0.2,
            "audio_cues": [
                {"kind": "whoosh", "t": s1 + 0.6, "gain": 0.6},
                {"kind": "clang", "t": s1 + 1.1, "gain": 0.7},
                {"kind": "whoosh", "t": s1 + 1.6, "gain": 0.6},
                {"kind": "clang", "t": s1 + 2.2, "gain": 0.65},
                {"kind": "thud", "t": s1 + 3.4, "gain": 0.6},
                {"kind": "whoosh", "t": s1 + 4.0, "gain": 0.7},
                {"kind": "whoosh", "t": s2 + 0.8, "gain": 0.7},
                {"kind": "clang", "t": s2 + 1.8, "gain": 0.8},
                {"kind": "whoosh", "t": s2 + 2.4, "gain": 0.6},
                {"kind": "boss_boom", "t": s_out + 0.05, "gain": 0.35},
                {"kind": "end_chord", "t": s_out + 0.4, "gain": 0.8},
            ],
            "silence_windows": [],
        }
    return stitch(clips, out_mp4, audio_spec=spec, xfade=xfade)


def main(argv: Optional[List[str]] = None):
    ap = argparse.ArgumentParser(prog="python -m pipeline.hybrid", description="Hybrid procedural + AI pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("keyframes", help="export zero-UI 1080x1920 reference PNG keyframes")
    p.add_argument("scene"); p.add_argument("out_dir"); p.add_argument("--only", nargs="*")

    p = sub.add_parser("render", help="render a procedural story clip from a scene spec")
    p.add_argument("scene"); p.add_argument("clip"); p.add_argument("out")

    p = sub.add_parser("demo-assets", help="export keyframes + intro/outro for the Shen Qingyi demo")
    p.add_argument("--spec", default=DEMO_SPEC); p.add_argument("--out-dir", default=DEMO_DIR)

    p = sub.add_parser("stitch", help="normalise + stitch clips with unified procedural audio")
    p.add_argument("--clips", nargs="+", required=True); p.add_argument("--out", required=True)
    p.add_argument("--audio-spec"); p.add_argument("--xfade", type=float, default=0.0)

    p = sub.add_parser("build-demo", help="intro + AI shot1 + AI shot2 + outro")
    p.add_argument("--ai-shot1", required=True); p.add_argument("--ai-shot2", required=True)
    p.add_argument("--out", default=os.path.join(ROOT, "output", "hybrid_shen_qingyi_ep01.mp4"))
    p.add_argument("--audio-spec"); p.add_argument("--xfade", type=float, default=0.0)
    p.add_argument("--dry-run", action="store_true")

    p = sub.add_parser("compare", help="compare a video frame with a reference PNG")
    p.add_argument("ref"); p.add_argument("video")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--at", type=float); g.add_argument("--frame", type=int); g.add_argument("--last", action="store_true")
    p.add_argument("--out")

    a = ap.parse_args(argv)
    if a.cmd == "keyframes":
        export_keyframes(a.scene, a.out_dir, a.only)
    elif a.cmd == "render":
        print(render_clip_from_spec(a.scene, a.clip, a.out))
    elif a.cmd == "demo-assets":
        print(json.dumps(render_demo_assets(a.spec, a.out_dir), ensure_ascii=False, indent=2))
    elif a.cmd == "stitch":
        spec = None
        if a.audio_spec:
            with open(a.audio_spec, "r", encoding="utf-8") as f:
                spec = json.load(f)
        print(json.dumps(stitch(a.clips, a.out, audio_spec=spec, xfade=a.xfade), ensure_ascii=False, indent=2))
    elif a.cmd == "build-demo":
        if a.dry_run:
            for c in [os.path.join(DEMO_DIR, "intro_story.mp4"), a.ai_shot1, a.ai_shot2, os.path.join(DEMO_DIR, "outro_story.mp4")]:
                print(c, "OK" if os.path.exists(c) else "MISSING", probe(c) if os.path.exists(c) else "")
        else:
            print(json.dumps(build_demo(a.ai_shot1, a.ai_shot2, a.out, audio_spec_path=a.audio_spec, xfade=a.xfade),
                             ensure_ascii=False, indent=2))
    elif a.cmd == "compare":
        print(json.dumps(compare_frames(a.ref, a.video, at=a.at, frame=a.frame, last=a.last, out_png=a.out), indent=2))


if __name__ == "__main__":
    main()
