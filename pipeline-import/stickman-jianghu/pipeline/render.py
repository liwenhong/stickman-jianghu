"""Main CLI renderer for 《火柴人江湖》procedural 2D animation pipeline."""

import argparse
import json
import os
import subprocess
import tempfile
from multiprocessing import Pool, cpu_count
from typing import Dict, List, Tuple
import numpy as np
from PIL import Image, ImageDraw

from .audio import synthesize_episode_audio
from .background import GROUND_Y, generate_background
from .camera import (
    FONT_SANS_BOLD,
    OUT_H,
    OUT_W,
    crop_background,
    draw_notebook_caption,
    draw_speech_bubble,
    evaluate_camera,
    get_font,
    make_world_to_screen,
)
from .skeleton import compute_joints, draw_stickman, sample_character_state
from .vfx import (
    apply_displacement_wave,
    build_shatter_pieces,
    draw_clash_sparks,
    draw_emotion_symbol,
    draw_energy_wave,
    draw_iai_flash,
    draw_shatter_pieces,
    draw_slash_arc,
)

_G_BG: Image.Image = None
_G_EP: dict = None
_G_SHATTER: List[dict] = None


def _map_hitstop_time(real_t: float, hit_stops: List[dict]) -> float:
    """Freeze simulation time at hs_t during [hs_t, hs_t + duration] without drifting later cues."""
    for hs in hit_stops:
        hs_t = float(hs["t"])
        hs_d = float(hs["duration"])
        if hs_t <= real_t < hs_t + hs_d:
            return hs_t
    return real_t


def _init_worker(bg_bytes: bytes, bg_size: Tuple[int, int], ep: dict, shatter_pieces: List[dict]):
    global _G_BG, _G_EP, _G_SHATTER
    _G_BG = Image.frombytes("RGB", bg_size, bg_bytes)
    _G_EP = ep
    _G_SHATTER = shatter_pieces


def _render_single_frame(frame_idx: int) -> bytes:
    ep = _G_EP
    fps = int(ep.get("fps", 30))
    t = frame_idx / fps
    sim_t = _map_hitstop_time(t, ep.get("hit_stops", []))

    # 1. Virtual camera crop of notebook + ink-wash panorama
    cam_x, cam_y, zoom = evaluate_camera(ep["camera_keyframes"], ep.get("shakes", []), t)
    bg_crop = crop_background(_G_BG, cam_x, cam_y, zoom)
    w2s = make_world_to_screen(cam_x, cam_y, zoom)

    # 2. Check active displacement energy wave(s) — warp background BEFORE compositing characters!
    active_waves = []
    for wv in ep.get("energy_waves", []):
        if wv["t_start"] <= t <= wv["t_end"]:
            u = (t - wv["t_start"]) / max(1e-5, wv["t_end"] - wv["t_start"])
            wx = wv["x_start"] + (wv["x_end"] - wv["x_start"]) * u
            wy = wv["y"]
            sx, sy = w2s(wx, wy)
            rad = wv["radius"] * zoom
            fade = min(1.0, u / 0.12) * min(1.0, (1.0 - u) / 0.15)
            active_waves.append((sx, sy, rad, wv.get("displacement", 42.0) * zoom * fade, fade))

    if active_waves:
        bg_np = np.asarray(bg_crop)
        for sx, sy, rad, disp, _fade in active_waves:
            bg_np = apply_displacement_wave(bg_np, sx, sy, rad, disp, t)
        frame = Image.fromarray(bg_np, mode="RGB").convert("RGBA")
    else:
        frame = bg_crop.convert("RGBA")

    # 3. Foreground RGBA overlay
    fg = Image.new("RGBA", (OUT_W, OUT_H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(fg, "RGBA")

    # 3a. Shattered black mob line debris on/falling to ground
    draw_shatter_pieces(draw, _G_SHATTER, sim_t, GROUND_Y, w2s, zoom)

    # 3b. Active characters
    char_heads: Dict[str, Tuple[float, float]] = {}
    for ch in ep["characters"]:
        st = sample_character_state(ch, sim_t)
        if st is None:
            continue
        scale = ch.get("scale", 1.0)
        joints = compute_joints(
            st["x"],
            GROUND_Y,
            st["y_air"],
            st["facing"],
            st["pose"],
            scale=scale,
            grounded=st["grounded"],
            weapon_len=ch.get("weapon_len", 152.0),
        )
        char_heads[ch["id"]] = w2s(*joints["head"])
        draw_stickman(
            draw,
            joints,
            w2s,
            zoom,
            color=tuple(ch["color"]),
            weapon_color=tuple(ch["weapon_color"]) if ch.get("weapon_color") else None,
            weapon_glow=tuple(ch["weapon_glow"]) if ch.get("weapon_glow") else None,
            has_weapon=st["has_weapon"],
            headband=ch.get("headband", False),
            bamboo_hat=ch.get("bamboo_hat", False),
            facing=st["facing"],
            t=sim_t,
            scale=scale,
            weapon_type=ch.get("weapon_type", "katana"),
            headband_color=tuple(ch["headband_color"]) if ch.get("headband_color") else None,
            crimson_sash=ch.get("crimson_sash", False) or ch.get("accessory") in ("crimson_sash", "bandit_chief"),
        )

    # 3c. Slash arcs
    for sl in ep.get("slash_arcs", []):
        if sl["t"] <= t <= sl["t"] + sl["dur"]:
            prog = (t - sl["t"]) / sl["dur"]
            alpha = int(sl["color"][3] * (1.0 - prog))
            sx, sy = w2s(sl["x"], sl["y"])
            col = (sl["color"][0], sl["color"][1], sl["color"][2], alpha)
            draw_slash_arc(
                draw, sx, sy, sl["radius"] * zoom,
                sl["start_deg"], sl["end_deg"], col,
                width=max(4, int(sl.get("width", 28) * zoom * (1.0 - 0.5 * prog))),
            )

    # 3d. Swirling purple energy wave graphic on top of distorted background
    for sx, sy, rad, _disp, fade in active_waves:
        draw_energy_wave(draw, sx, sy, rad, t, alpha_scale=fade)

    # 3e. Clash sparks
    for sp in ep.get("sparks", []):
        if sp["t"] <= t <= sp["t"] + sp["dur"]:
            prog = (t - sp["t"]) / sp["dur"]
            sx, sy = w2s(sp["x"], sp["y"])
            draw_clash_sparks(draw, sx, sy, prog, zoom, accent=tuple(sp.get("color", [255, 214, 102, 255])))

    # 3f. Iai full-screen flash
    for iai in ep.get("iai_flashes", []):
        if iai["t"] <= t <= iai["t"] + iai["dur"]:
            prog = (t - iai["t"]) / iai["dur"]
            _, sy = w2s(cam_x, iai.get("y", GROUND_Y - 190))
            draw_iai_flash(draw, OUT_W, OUT_H, prog, sy)

    # 3g. Comic emotion symbols (!, glint, aura, sweat)
    for em in ep.get("emotions", []):
        if em["t_start"] <= t <= em["t_end"]:
            target = em["target"]
            if target in char_heads:
                hx, hy = char_heads[target]
                draw_emotion_symbol(
                    draw,
                    em["kind"],
                    hx + em.get("dx", 0) * zoom,
                    hy + em.get("dy", -42) * zoom,
                    zoom,
                    t,
                )

    # 4. Storytelling / UI layer — drawn on its own transparent layer and
    # composited LAST, so title, speech bubbles, subtitles and ending captions
    # always sit above the background, bamboo, characters, debris and VFX.
    ui = Image.new("RGBA", (OUT_W, OUT_H), (0, 0, 0, 0))
    ui_draw = ImageDraw.Draw(ui, "RGBA")
    for dlg in ep.get("dialogues", []):
        if dlg["t_start"] <= t <= dlg["t_end"]:
            fade_in = min(1.0, (t - dlg["t_start"]) / 0.18)
            fade_out = min(1.0, (dlg["t_end"] - t) / 0.18)
            alpha = max(0.0, min(fade_in, fade_out))
            style = dlg.get("style", "bubble")
            if style == "bubble" and dlg.get("speaker") in char_heads:
                hx, hy = char_heads[dlg["speaker"]]
                draw_speech_bubble(
                    ui_draw,
                    dlg["text"],
                    hx,
                    hy - 26 * zoom,
                    accent_color=tuple(dlg.get("accent", [30, 30, 34, 245])),
                    alpha=alpha,
                )
            else:
                draw_notebook_caption(
                    ui_draw,
                    dlg["text"],
                    position=dlg.get("position", "bottom"),
                    subtext=dlg.get("subtext"),
                    alpha=alpha,
                )

    scene = Image.alpha_composite(frame, fg)
    out = Image.alpha_composite(scene, ui).convert("RGB")
    return out.tobytes()


def build_contact_sheet(video_path: str, sheet_path: str, timestamps: List[float]):
    """Extract 12 key frames from the rendered MP4 into a 4x3 labeled contact sheet."""
    cols, rows = 4, 3
    tw, th = 360, 640
    sheet = Image.new("RGB", (cols * tw, rows * th), (24, 24, 26))
    draw = ImageDraw.Draw(sheet)
    font = get_font(FONT_SANS_BOLD, 24)

    with tempfile.TemporaryDirectory() as tmp:
        for idx, ts in enumerate(timestamps[:12]):
            png_path = os.path.join(tmp, f"f_{idx:02d}.png")
            subprocess.run(
                [
                    "ffmpeg", "-y", "-ss", f"{ts:.2f}", "-i", video_path,
                    "-vframes", "1", "-vf", f"scale={tw}:{th}", png_path,
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
            )
            im = Image.open(png_path)
            r, c = divmod(idx, cols)
            x0, y0 = c * tw, r * th
            sheet.paste(im, (x0, y0))
            label = f"t={ts:05.2f}s"
            draw.rectangle([x0 + 8, y0 + 8, x0 + 132, y0 + 42], fill=(20, 20, 24))
            draw.text((x0 + 14, y0 + 11), label, font=font, fill=(255, 255, 255))

    sheet.save(sheet_path)


def render_episode(episode_path: str, output_mp4: str, contact_sheet_path: str = None):
    with open(episode_path, "r", encoding="utf-8") as f:
        ep = json.load(f)

    fps = int(ep.get("fps", 30))
    duration = float(ep["duration"])
    total_frames = int(round(duration * fps))
    os.makedirs(os.path.dirname(os.path.abspath(output_mp4)), exist_ok=True)

    print("[1/4] Generating notebook ink-wash panorama...", flush=True)
    bg_img = generate_background(seed=int(ep.get("bg_seed", 42)))

    print("[2/4] Precomputing mob shatter physics & synthesizing audio...", flush=True)
    shatter_pieces: List[dict] = []
    for ch in ep["characters"]:
        if ch.get("shatter_time") is not None:
            shatter_pieces.extend(build_shatter_pieces(ch, GROUND_Y))

    with tempfile.TemporaryDirectory() as tmp:
        wav_path = os.path.join(tmp, "audio.wav")
        synthesize_episode_audio(ep, wav_path)

        workers = min(8, cpu_count())
        print(f"[3/4] Rendering {total_frames} frames ({OUT_W}x{OUT_H} @ {fps}fps) across {workers} cores...", flush=True)
        ffmpeg_cmd = [
            "ffmpeg", "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", f"{OUT_W}x{OUT_H}",
            "-r", str(fps),
            "-i", "-",
            "-i", wav_path,
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", "18",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "192k",
            "-movflags", "+faststart",
            "-shortest",
            output_mp4,
        ]
        proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

        bg_bytes = bg_img.tobytes()
        bg_size = bg_img.size
        with Pool(processes=workers, initializer=_init_worker, initargs=(bg_bytes, bg_size, ep, shatter_pieces)) as pool:
            for idx, frame_bytes in enumerate(pool.imap(_render_single_frame, range(total_frames), chunksize=8)):
                proc.stdin.write(frame_bytes)
                if (idx + 1) % 150 == 0 or idx + 1 == total_frames:
                    print(f"      rendered {idx + 1}/{total_frames} frames", flush=True)

        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace")
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg failed (code {ret}):\n{stderr}")

    print(f"[4/4] Saved video: {output_mp4}", flush=True)
    if contact_sheet_path:
        ts_list = ep.get(
            "contact_sheet_timestamps",
            [1.3, 3.2, 5.1, 5.65, 8.0, 10.1, 13.05, 15.1, 19.3, 21.4, 23.1, 25.4],
        )
        build_contact_sheet(output_mp4, contact_sheet_path, ts_list)
        print(f"      Saved contact sheet: {contact_sheet_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Render a 《火柴人江湖》episode from JSON.")
    parser.add_argument("episode", help="Path to episode JSON file")
    parser.add_argument("output", help="Path to output MP4 file")
    parser.add_argument("--contact-sheet", default=None, help="Optional 12-frame contact sheet PNG path")
    args = parser.parse_args()
    render_episode(args.episode, args.output, args.contact_sheet)


if __name__ == "__main__":
    main()
