"""《独孤九剑·挑战各大门派》第1支《破剑式·华山剑宗》30s: 钩子3+对峙3+打斗18(生成)+金句4+进度2."""
import json
import os
import subprocess
import sys
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PIPE = os.path.abspath(os.path.join(HERE, "..", "pipeline-import", "stickman-jianghu"))
sys.path.insert(0, PIPE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "ep01-shots1-5")))
from build_ep01_shots1_5 import BLUE, INK, bubble, caption, char, kf, shen  # noqa: E402
from pipeline.audio import _add_mono, _karplus_pluck, _synth_clang, _synth_taiko, _synth_whoosh  # noqa: E402
from pipeline.hybrid import probe, render_scene_frame  # noqa: E402

SPEC = os.path.join(HERE, "scene_dugu_ep01.json")
NAVY = [35, 52, 110, 255]
CYAN = [29, 99, 220, 245]


def swordsman(kfs):
    for k in kfs:  # foreground depth: nearer, larger, lower
        k.setdefault("ground_dy", 52); k.setdefault("scale", 1.07)
    return shen(kfs, weapon_type="katana", weapon_len=172, has_weapon=True,
                weapon_glow=[60, 200, 220, 140])


def opponent(kfs, has=True):
    for k in kfs:  # background depth: farther, smaller, higher
        k.setdefault("ground_dy", -38); k.setdefault("scale", 0.92)
    return char("opp", NAVY, kfs, topknot=True, weapon_type="katana", weapon_len=172,
                has_weapon=has, weapon_glow=[190, 200, 215, 120])


def arena(duration, characters, dialogues=None, props=None, cam=((1700, 1280, 0.8), (1700, 1280, 0.82))):
    (x0, y0, z0), (x1, y1, z1) = cam
    return {
        "duration": duration, "bg_kind": "huashan", "bg_seed": 17,
        "camera_keyframes": [
            {"t": 0, "x": x0, "y": y0, "zoom": z0, "ease": "linear"},
            {"t": duration, "x": x1, "y": y1, "zoom": z1, "ease": "ease_in_out"}],
        "characters": characters, "props": props or [], "dialogues": dialogues or [],
        "leaves": [{"x": 1500, "y": 1080, "vx": -22, "vy": 26, "sway": 16, "spin": 30, "phase": 1},
                   {"x": 2100, "y": 1000, "vx": -18, "vy": 22, "sway": 14, "spin": 26, "phase": 3}],
    }


def make_spec():
    scenes = {}
    # 1 hook 3s
    scenes["shot1"] = arena(3.0, [
        swordsman([kf(0, 1380, 1, "stand_calm", pose_override={"r_uarm": 18, "r_farm": 26, "weapon_ang": 24})]),
        opponent([kf(0, 2080, -1, "stand_calm", pose_override={"r_uarm": 24, "r_farm": 34, "weapon_ang": 30})]),
    ], dialogues=[caption("破剑式，能破华山快剑？", 0.15, 2.9, "top_title")],
        cam=((1720, 1290, 0.76), (1720, 1280, 0.8)))
    # 2 confrontation 3s, end = fight start
    scenes["shot2"] = arena(3.0, [
        swordsman([kf(0, 1380, 1, "stand_calm", pose_override={"r_uarm": 18, "r_farm": 26, "weapon_ang": 24}),
                   kf(3.0, 1420, 1, "stand_calm", pose_override={"r_uarm": 14, "r_farm": 20, "weapon_ang": 18})]),
        opponent([kf(0, 2080, -1, "stand_calm", pose_override={"r_uarm": 24, "r_farm": 34, "weapon_ang": 30}),
                  kf(1.2, 2040, -1, "spear_guard", ease="ease_out"),
                  kf(3.0, 2040, -1, "spear_guard")]),
    ], dialogues=[bubble("opp", "华山剑宗，请赐教。", 0.2, 1.55, [35, 52, 110, 245], dx=-40),
                  bubble("shen", "独孤九剑，只攻不守。", 1.6, 2.95, CYAN)],
        cam=((1720, 1280, 0.8), (1730, 1280, 0.82)))
    # fight keyframes
    scenes["fight_start"] = arena(0.1, [
        swordsman([kf(0, 1420, 1, "stand_calm", pose_override={"r_uarm": 14, "r_farm": 20, "weapon_ang": 18})]),
        opponent([kf(0, 2040, -1, "spear_guard")]),
    ], cam=((1730, 1280, 0.82), (1730, 1280, 0.82)))
    scenes["fight_end"] = arena(0.1, [
        swordsman([kf(0, 1720, 1, "spear_lunge_finish", pose_override={"weapon_ang": 84})]),
        opponent([kf(0, 2080, -1, "shock_lean_back", has_weapon=False)], has=False),
    ], props=[{"kind": "dadao_ground", "x": 2380, "y": 1642, "angle": 72}],
        cam=((1730, 1280, 0.82), (1730, 1280, 0.82)))

    # procedural placeholder fight 18s (replace with generated segment when quota returns)
    scenes["fight"] = arena(18.0, [
        swordsman([
            kf(0, 1420, 1, "stand_calm", pose_override={"r_uarm": 14, "r_farm": 20, "weapon_ang": 18}),
            kf(1.2, 1400, 1, "stand_calm", pose_override={"torso": -14, "head": -10, "r_uarm": 14, "r_farm": 20, "weapon_ang": 18}, ease="dash"),
            kf(2.4, 1440, 1, "stand_calm", pose_override={"torso": 22, "head": 18, "r_uarm": 14, "r_farm": 20, "weapon_ang": 18}, ease="dash"),
            kf(3.6, 1380, 1, "stand_calm", pose_override={"torso": -10, "head": -6, "r_uarm": 14, "r_farm": 20, "weapon_ang": 18}, ease="dash"),
            kf(5.5, 1320, 1, "stand_calm", pose_override={"torso": -16, "head": -12, "r_uarm": 14, "r_farm": 20, "weapon_ang": 18}, ease="ease_out"),
            kf(7.5, 1280, 1, "stand_calm", pose_override={"torso": 18, "head": 14, "r_uarm": 14, "r_farm": 20, "weapon_ang": 18}, ease="dash"),
            kf(9.5, 1300, 1, "iai_still", ease="ease_in_out"),
            kf(11.0, 1300, 1, "iai_still"),
            kf(12.0, 1520, 1, "dash_forward", ease="dash"),
            kf(13.2, 1680, 1, "slash_follow", ease="dash"),
            kf(14.5, 1720, 1, "spear_lunge_finish", pose_override={"weapon_ang": 84}, ease="ease_out"),
            kf(18.0, 1720, 1, "spear_lunge_finish", pose_override={"weapon_ang": 84}),
        ]),
        opponent([
            kf(0, 2040, -1, "spear_guard"),
            kf(0.8, 1960, -1, "slash_windup", ease="ease_in"),
            kf(1.2, 1880, -1, "slash_sweep", ease="dash"),
            kf(2.0, 1840, -1, "slash_windup", ease="ease_in"),
            kf(2.4, 1760, -1, "slash_follow", ease="dash"),
            kf(3.2, 1720, -1, "slash_windup", ease="ease_in"),
            kf(3.6, 1640, -1, "slash_sweep", ease="dash"),
            kf(5.0, 1580, -1, "slash_windup", ease="ease_in"),
            kf(5.5, 1500, -1, "slash_follow", ease="dash"),
            kf(7.0, 1460, -1, "slash_windup", ease="ease_in"),
            kf(7.5, 1380, -1, "slash_sweep", ease="dash"),
            kf(9.5, 1420, -1, "slash_windup", ease="ease_in_out"),
            kf(11.0, 1420, -1, "slash_windup"),
            kf(12.6, 1560, -1, "knockback_stumble", has_weapon=False, ease="dash"),
            kf(14.0, 1960, -1, "knockback_stumble", has_weapon=False, ease="ease_out"),
            kf(15.0, 2080, -1, "shock_lean_back", has_weapon=False, ease="ease_out"),
            kf(18.0, 2080, -1, "shock_lean_back", has_weapon=False),
        ]),
    ], props=[{"kind": "dadao_ground", "x": 2380, "y": 1642, "angle": 72, "t_start": 13.4, "t_end": 18.0}],
        cam=((1730, 1280, 0.82), (1730, 1280, 0.82)))
    scenes["fight"]["emotions"] = [
        {"kind": "glint", "target": "shen", "t_start": 10.6, "t_end": 11.6, "dx": 30, "dy": -64},
        {"kind": "!", "target": "opp", "t_start": 12.4, "t_end": 13.6, "dx": 26, "dy": -70},
    ]
    # 4 golden line 4s, start = fight end
    scenes["shot4"] = arena(4.0, [
        swordsman([kf(0, 1720, 1, "spear_lunge_finish", pose_override={"weapon_ang": 84}),
                   kf(1.2, 1680, 1, "stand_calm", ease="ease_in_out",
                      pose_override={"r_uarm": 18, "r_farm": 26, "weapon_ang": 24}),
                   kf(4.0, 1680, 1, "stand_calm", pose_override={"r_uarm": 18, "r_farm": 26, "weapon_ang": 24})]),
        opponent([kf(0, 2080, -1, "shock_lean_back", has_weapon=False),
                  kf(1.6, 2100, -1, "salute", has_weapon=False, ease="ease_in_out"),
                  kf(4.0, 2100, -1, "salute", has_weapon=False)], has=False),
    ], props=[{"kind": "dadao_ground", "x": 2380, "y": 1642, "angle": 72}],
        dialogues=[bubble("shen", "剑越快，破绽越急。", 0.5, 2.6, CYAN),
                   bubble("opp", "……服了。", 2.8, 3.9, [35, 52, 110, 245], dx=-30)],
        cam=((1730, 1280, 0.82), (1760, 1280, 0.8)))
    # 5 progress card 2s
    scenes["shot5"] = arena(2.0, [
        swordsman([kf(0, 1500, 1, "stand_calm", pose_override={"r_uarm": 18, "r_farm": 26, "weapon_ang": 24})]),
    ], dialogues=[caption("《独孤九剑 · 挑战各大门派》", 0.05, 2.0, "top_title"),
                  caption("已破 1 派 · 下一派：少林", 0.3, 2.0, "bottom", subtext="破掌式，能破金刚掌？")],
        cam=((1700, 1280, 0.8), (1700, 1280, 0.82)))
    spec = {"fps": 30, "scenes": scenes, "keyframes": []}
    with open(SPEC, "w", encoding="utf-8") as f:
        json.dump(spec, f, ensure_ascii=False, indent=2)
    return spec


def export_keyframes(spec):
    for name in ("fight_start", "fight_end"):
        img = render_scene_frame(spec["scenes"][name], 0, ui=False)
        path = os.path.join(HERE, f"{name}.png")
        img.save(path)
        print("keyframe", path, img.size)


def voice_wav(name, atempo=1.12):
    src = os.path.join(HERE, "audio", f"{name}.mp3")
    dst = os.path.join(HERE, "audio", f"{name}.wav")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", src, "-af", f"atempo={atempo}",
                    "-ar", "44100", "-ac", "1", dst], check=True)
    with wave.open(dst) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0


def mix_audio(path, fight_dur, fight_wav=None):
    total = 12.0 + fight_dur
    sr = 44100
    mix = np.zeros((int(total * sr), 2), dtype=np.float32)
    notes = [293.66, 440.0, 523.25, 440.0, 349.23, 293.66]
    t, i = 0.2, 0
    while t < total - 1.2:
        in_fight = 6.0 <= t < 6.0 + fight_dur
        _add_mono(mix, _karplus_pluck(notes[i % len(notes)], 2.0, decay=0.9965),
                  t, gain=0.06 if in_fight else 0.10, pan=(-0.25 if i % 2 == 0 else 0.25))
        t += 1.2 if in_fight else 2.4
        i += 1
    F = fight_dur
    for name, start, gain in [("opp1", 3.2, 0.95), ("shen1", 4.6, 0.95),
                              ("shen2", 6.5 + F, 0.98), ("opp2", 8.8 + F, 0.9)]:
        _add_mono(mix, voice_wav(name), start, gain=gain, pan=0.0)
    for dt, kind in [(0.4, "whoosh"), (2.0, "clang"), (3.6, "whoosh"), (5.4, "clang"),
                     (7.2, "whoosh"), (9.0, "clang"), (11.0, "whoosh"), (13.0, "clang"),
                     (15.0, "whoosh")]:
        if dt >= fight_dur - 0.5:
            break
        snd = _synth_whoosh(0.4, 700, 2600) if kind == "whoosh" else _synth_clang(0.55)
        _add_mono(mix, snd, 6.0 + dt, gain=0.38, pan=0.15)
    for dt in np.arange(0.0, fight_dur - 0.4, 1.5):
        _add_mono(mix, _synth_taiko(0.7), 6.0 + float(dt), gain=0.3)
    _add_mono(mix, _synth_taiko(1.0), 6.0 + fight_dur - 0.2, gain=0.5)
    if fight_wav and os.path.exists(fight_wav):
        with wave.open(fight_wav) as w:
            frames = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
            if w.getnchannels() == 2:
                frames = frames.reshape(-1, 2).mean(axis=1)
        _add_mono(mix, frames[: int(fight_dur * sr)], 6.0, gain=0.65, pan=0.0)
    peak = float(np.max(np.abs(mix))) + 1e-6
    if peak > 0.89:
        mix = mix / peak * 0.89
    pcm = (np.clip(mix, -1, 1) * 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return total


def stitch(fight_path):
    fight_norm = os.path.join(HERE, "fight_norm.mp4")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", fight_path,
                    "-vf", "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,fps=30",
                    "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                    "-pix_fmt", "yuv420p", fight_norm], check=True)
    fight_dur = probe(fight_norm)["duration"]
    fight_wav = os.path.join(HERE, "audio", "fight_gen.wav")
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", fight_path,
                        "-vn", "-ar", "44100", "-ac", "1", fight_wav])
    if r.returncode != 0:
        fight_wav = None
    order = ["shot1", "shot2", None, "shot4", "shot5"]
    lst = os.path.join(HERE, "concat.txt")
    with open(lst, "w") as f:
        for name in order:
            f.write(f"file '{fight_norm if name is None else os.path.join(HERE, name + '.mp4')}'\n")
    silent = os.path.join(HERE, "silent.mp4")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", lst,
                    "-c", "copy", silent], check=True)
    wav = os.path.join(HERE, "audio", "mix.wav")
    total = mix_audio(wav, fight_dur, fight_wav)
    final = os.path.abspath(os.path.join(HERE, "..", "files", "独孤九剑_第1支_破剑式华山剑宗.mp4"))
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", silent, "-i", wav,
                    "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-preset", "veryfast",
                    "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k",
                    "-t", str(total), "-movflags", "+faststart", final], check=True)
    print("FINAL", final, probe(final))
    return final


if __name__ == "__main__":
    export_keyframes(make_spec())
