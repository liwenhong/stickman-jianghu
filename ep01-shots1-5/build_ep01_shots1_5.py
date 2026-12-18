"""《火柴人江湖》第1集《逐出师门》前5镜 — notebook-ink pipeline build.

Shots (30fps, 1080x1920, total 33.4s):
  1 大殿跪地自报家门 6.2s | 2 掌门拍案逐出 5.6s | 3 赵横踩断木枪 8.2s
  4 离殿背影+师父低语 5.8s | 5 下山吐槽听见哭喊 7.6s
All procedural (story shots); fight shots later use video generation with
duration set by the plot, not capped at 4-5s.
"""
import json
import math
import os
import subprocess
import sys
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PIPE = os.path.abspath(os.path.join(HERE, "..", "pipeline-import", "stickman-jianghu"))
sys.path.insert(0, PIPE)
from pipeline.audio import _add_mono, _karplus_pluck, _synth_shatter, _synth_thud, _synth_whoosh  # noqa: E402
from pipeline.hybrid import probe  # noqa: E402

SPEC = os.path.join(HERE, "scene_ep01_shots1_5.json")
FINAL = os.path.abspath(os.path.join(HERE, "..", "files", "火柴人江湖_第1集_前5镜_逐出师门.mp4"))
SHOTS = [("shot1", 6.2), ("shot2", 5.6), ("shot3", 8.2), ("shot4", 5.8), ("shot5", 7.6)]
STARTS = [0.0, 6.2, 11.8, 20.0, 25.8]
TOTAL = 33.4

BLUE = [29, 99, 220, 255]
GREEN = [24, 92, 64, 255]
NAVY = [35, 52, 110, 255]
GREY = [70, 72, 76, 255]
BLACK = [26, 26, 28, 255]
INK = [24, 24, 26, 255]


def kf(t, x, facing, pose, **kw):
    d = {"t": t, "x": x, "facing": facing, "pose": pose}
    d.update(kw)
    return d


def char(cid, color, kfs, **kw):
    d = {"id": cid, "color": color, "weapon_color": INK, "keyframes": kfs}
    d.update(kw)
    return d


def shen(kfs, **kw):
    base = {"headband": True, "headband_color": [34, 196, 214, 255],
            "weapon_type": "broken_spear", "has_weapon": False}
    base.update(kw)
    return char("shen", BLUE, kfs, **base)


def master(kfs):
    return char("master", GREEN, kfs, beard=True, scale=1.08, has_weapon=False)


def zhao(kfs):
    return char("zhao", NAVY, kfs, topknot=True, weapon_type="katana", weapon_len=140)


def disciple(cid, x, color=GREY, scale=0.94, pose="stand_calm"):
    return char(cid, color, [kf(0, x, -1, pose)], scale=scale, has_weapon=False)


def walk_kfs(t0, t1, x0, x1, facing=1, carry=False, scale0=1.0, scale1=1.0, step=0.45):
    kfs, t, i = [], t0, 0
    while t < t1 - 1e-6:
        u = (t - t0) / (t1 - t0)
        pose = ("carry_walk_a" if i % 2 == 0 else "carry_walk_b") if carry else \
               ("walk_a" if i % 2 == 0 else "walk_b")
        kfs.append(kf(round(t, 3), round(x0 + (x1 - x0) * u, 1), facing, pose,
                      ease="linear", scale=round(scale0 + (scale1 - scale0) * u, 3),
                      **({"has_weapon": True} if carry else {})))
        t += step
        i += 1
    kfs.append(kf(t1, x1, facing, "carry_stand" if carry else "stand_calm",
                  ease="linear", scale=scale1, **({"has_weapon": True} if carry else {})))
    return kfs


def bubble(speaker, text, t0, t1, accent, dx=0):
    return {"style": "bubble", "speaker": speaker, "text": text, "t_start": t0, "t_end": t1,
            "fade_in": 0.12, "fade_out": 0.15, "accent": accent, "dx": dx}


def caption(text, t0, t1, position="bottom", subtext=None):
    d = {"style": "caption", "position": position, "text": text, "t_start": t0, "t_end": t1,
         "fade_in": 0.2, "fade_out": 0.25}
    if subtext:
        d["subtext"] = subtext
    return d


def make_spec():
    scenes = {}

    # ---- Shot 1: hall wide, Shen kneeling, narration ----
    scenes["shot1"] = {
        "duration": 6.2, "bg_kind": "hall", "bg_seed": 7,
        "camera_keyframes": [
            {"t": 0, "x": 1760, "y": 1300, "zoom": 0.75, "ease": "linear"},
            {"t": 6.2, "x": 1720, "y": 1290, "zoom": 0.79, "ease": "ease_in_out"}],
        "characters": [
            master([kf(0, 1150, 1, "seated_master", ground_dy=-140)]),
            shen([kf(0, 1780, -1, "kneel_both"),
                  kf(3.2, 1780, -1, "kneel_both", pose_override={"head": 14}),
                  kf(6.2, 1780, -1, "kneel_both", pose_override={"head": 8})]),
            disciple("disc_a", 2060),
            zhao([kf(0, 2240, -1, "hand_on_hilt")]),
            disciple("disc_b", 2440, BLACK, 0.96),
        ],
        "props": [{"kind": "spear_ground", "x": 1480, "flip": 1}],
        "dialogues": [
            caption("《火柴人江湖》第一集 · 逐出师门", 0.0, 1.7, "top_title"),
            caption("我叫沈青衣，青云门外门弟子。", 0.35, 3.1),
            caption("今天，是我被逐出师门的日子。", 3.1, 6.0),
        ],
    }

    # ---- Shot 2: master close, slam desk, expel ----
    scenes["shot2"] = {
        "duration": 5.6, "bg_kind": "hall", "bg_seed": 7,
        "camera_keyframes": [
            {"t": 0, "x": 1300, "y": 1250, "zoom": 1.02, "ease": "linear"},
            {"t": 5.6, "x": 1240, "y": 1230, "zoom": 1.12, "ease": "ease_in_out"}],
        "characters": [
            master([kf(0, 1150, 1, "seated_master", ground_dy=-140),
                    kf(3.7, 1150, 1, "seated_master", ground_dy=-140),
                    kf(4.05, 1150, 1, "seated_raise", ground_dy=-140, ease="ease_out"),
                    kf(4.25, 1150, 1, "seated_slam", ground_dy=-140, ease="dash"),
                    kf(5.6, 1150, 1, "seated_slam", ground_dy=-140)]),
            disciple("disc_a", 1640, GREY, 0.92, "stand_calm"),
            shen([kf(0, 1900, -1, "kneel_both")]),
        ],
        "dialogues": [
            bubble("master", "沈青衣！私闯禁地，偷学禁枪！", 0.4, 2.95, [24, 92, 64, 245], dx=120),
            bubble("master", "即日起，逐出青云门！", 3.05, 5.35, [24, 92, 64, 245], dx=120),
        ],
    }

    # ---- Shot 3: Zhao stomps the wooden spear, Shen rises smiling ----
    zhao_kfs = walk_kfs(0.0, 1.6, 2340, 2140, facing=-1, step=0.4)
    zhao_kfs += [
        kf(1.9, 2140, -1, "point_taunt", ease="ease_out"),
        kf(3.35, 2140, -1, "point_taunt"),
        kf(3.55, 2100, -1, "stomp_raise", ease="ease_out"),
        kf(3.68, 2060, -1, "stomp_down", ease="dash"),
        kf(4.25, 2060, -1, "stomp_down"),
        kf(4.7, 2160, -1, "stand_calm", ease="ease_in_out"),
        kf(8.2, 2160, -1, "hand_on_hilt"),
    ]
    scenes["shot3"] = {
        "duration": 8.2, "bg_kind": "hall", "bg_seed": 7,
        "camera_keyframes": [
            {"t": 0, "x": 1980, "y": 1280, "zoom": 0.88, "ease": "linear"},
            {"t": 8.2, "x": 1840, "y": 1270, "zoom": 0.94, "ease": "ease_in_out"}],
        "characters": [
            master([kf(0, 1150, 1, "seated_master", ground_dy=-140)]),
            shen([kf(0, 1680, 1, "kneel_both", pose_override={"head": 30}),
                  kf(4.25, 1680, 1, "kneel_both", pose_override={"head": 34}),
                  kf(5.0, 1680, 1, "stand_calm", ease="ease_in_out"),
                  kf(5.5, 1680, 1, "salute", ease="ease_in_out"),
                  kf(6.1, 1680, 1, "stand_calm", ease="ease_in_out"),
                  kf(8.2, 1680, 1, "stand_calm")]),
            zhao(zhao_kfs),
            disciple("disc_b", 2460, BLACK, 0.96),
        ],
        "props": [
            {"kind": "spear_ground", "x": 1760, "t_start": 0, "t_end": 3.67},
            {"kind": "broken_spear_ground", "x": 1760, "t_start": 3.68, "t_end": 8.2},
        ],
        "emotions": [{"kind": "glint", "target": "shen", "t_start": 5.0, "t_end": 5.9, "dx": 34, "dy": -62}],
        "dialogues": [
            bubble("zhao", "师弟，废物就该有废物的样子。", 0.6, 3.5, [35, 52, 110, 245], dx=-60),
            bubble("shen", "行。枪断了，路还长。", 4.35, 6.15, [29, 99, 220, 245]),
            bubble("shen", "各位，后会有期。", 6.15, 8.05, [29, 99, 220, 245]),
        ],
    }

    # ---- Shot 4: Shen walks out through the doorway, master whispers ----
    shen4 = walk_kfs(0.0, 3.4, 1680, 2480, facing=1, carry=True, scale0=1.0, scale1=0.8, step=0.42)
    shen4.append(kf(5.8, 2480, 1, "carry_stand", scale=0.8, has_weapon=True))
    scenes["shot4"] = {
        "duration": 5.8, "bg_kind": "hall_exit", "bg_seed": 7,
        "camera_keyframes": [
            {"t": 0, "x": 1820, "y": 1300, "zoom": 0.75, "ease": "linear"},
            {"t": 3.4, "x": 1840, "y": 1300, "zoom": 0.75, "ease": "ease_in_out"},
            {"t": 5.8, "x": 1840, "y": 1300, "zoom": 0.75, "ease": "linear"}],
        "characters": [
            master([kf(0, 1150, 1, "seated_master", ground_dy=-140),
                    kf(2.7, 1150, 1, "seated_master", ground_dy=-140,
                       pose_override={"torso": 10, "head": 12}),
                    kf(5.8, 1150, 1, "seated_master", ground_dy=-140,
                       pose_override={"torso": 12, "head": 16})]),
            zhao([kf(0, 2080, 1, "hand_on_hilt")]),
            shen(shen4, has_weapon=True),
        ],
        "dialogues": [
            bubble("master", "孩子，活下去……别回头。", 2.7, 5.75, [24, 92, 64, 245], dx=140),
        ],
    }

    # ---- Shot 5: down the mountain path, hears a cry, stops ----
    shen5 = walk_kfs(0.0, 6.8, 1280, 2080, facing=1, carry=True, step=0.45)
    shen5 += [kf(7.05, 2110, 1, "carry_stand", ease="ease_out", has_weapon=True),
              kf(7.6, 2110, 1, "carry_stand", has_weapon=True,
                 pose_override={"head": -6, "torso": 2})]
    scenes["shot5"] = {
        "duration": 7.6, "bg_kind": "mountain", "bg_seed": 11,
        "camera_keyframes": [
            {"t": 0, "x": 1520, "y": 1300, "zoom": 0.75, "ease": "linear"},
            {"t": 6.8, "x": 1960, "y": 1300, "zoom": 0.75, "ease": "linear"},
            {"t": 7.6, "x": 1980, "y": 1290, "zoom": 0.78, "ease": "ease_in_out"}],
        "characters": [shen(shen5, has_weapon=True)],
        "leaves": [
            {"x": 1500, "y": 1150, "vx": -26, "vy": 30, "sway": 20, "spin": 36, "phase": 0},
            {"x": 1840, "y": 1050, "vx": -22, "vy": 26, "sway": 16, "spin": 30, "phase": 2},
            {"x": 2250, "y": 1200, "vx": -28, "vy": 32, "sway": 22, "spin": 40, "phase": 4},
        ],
        "emotions": [{"kind": "!", "target": "shen", "t_start": 7.0, "t_end": 7.6, "dx": 30, "dy": -70}],
        "dialogues": [
            bubble("shen", "逐出师门第一天：没钱、没枪、没饭。", 0.4, 3.6, [29, 99, 220, 245]),
            bubble("shen", "江湖，我来了——先找个地方蹭饭。", 3.6, 6.95, [29, 99, 220, 245]),
        ],
    }

    spec = {"fps": 30, "scenes": scenes, "keyframes": []}
    with open(SPEC, "w", encoding="utf-8") as f:
        json.dump(spec, f, ensure_ascii=False, indent=2)
    return spec


def render_shots():
    procs, outs = [], []
    for name, _ in SHOTS:
        out = os.path.join(HERE, f"{name}.mp4")
        outs.append(out)
        procs.append(subprocess.Popen(
            [sys.executable, "-m", "pipeline.hybrid", "render", SPEC, name, out],
            cwd=PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True))
    for (name, _), p in zip(SHOTS, procs):
        out, _ = p.communicate()
        print(name, out.strip().splitlines()[-1] if out.strip() else p.returncode)
        if p.returncode != 0:
            raise RuntimeError(f"{name} render failed:\n{out}")
    return outs


def voice_wav(name, atempo=1.15):
    src = os.path.join(HERE, "audio", f"{name}.mp3")
    dst = os.path.join(HERE, "audio", f"{name}.wav")
    af = f"atempo={atempo}" if atempo != 1.0 else "anull"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", src, "-af", af,
                    "-ar", "44100", "-ac", "1", dst], check=True)
    with wave.open(dst) as w:
        frames = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    return frames


def mix_audio(path):
    sr = 44100
    mix = np.zeros((int(TOTAL * sr), 2), dtype=np.float32)
    # sparse guzheng-ish pentatonic bed, quieter under dialogue
    notes = [293.66, 349.23, 440.0, 392.0, 293.66, 261.63, 349.23, 440.0]
    t = 0.2
    i = 0
    while t < TOTAL - 1.5:
        gain = 0.10 if t < 25.8 else 0.13
        _add_mono(mix, _karplus_pluck(notes[i % len(notes)], 2.2, decay=0.9965),
                  t, gain=gain, pan=(-0.25 if i % 2 == 0 else 0.25))
        t += 2.6
        i += 1
    # voices: (file, start, atempo, gain)
    for name, start, tempo, gain in [
        ("s1_shen", 0.35, 1.15, 0.95),
        ("s2_master", 6.6, 1.15, 1.0),
        ("s3_zhao", 12.4, 1.15, 0.95),
        ("s3_shen", 16.15, 1.15, 0.95),
        ("s4_master", 22.7, 1.0, 0.8),
        ("s5_shen", 26.2, 1.15, 0.95),
    ]:
        _add_mono(mix, voice_wav(name, tempo), start, gain=gain, pan=0.0)
    # SFX
    _add_mono(mix, _synth_thud(0.45), STARTS[1] + 4.25, gain=0.85)          # desk slam
    _add_mono(mix, _synth_shatter(0.7), STARTS[2] + 3.68, gain=0.8, pan=0.2)  # spear crack
    _add_mono(mix, _synth_whoosh(0.35, 500, 1800), STARTS[3] + 0.1, gain=0.25, pan=-0.2)
    # distant cry at the end of shot 5 (descending wail, quiet)
    dur = 0.85
    tt = np.linspace(0, dur, int(dur * sr), dtype=np.float32)
    freq = 880 - 260 * (tt / dur) + 40 * np.sin(2 * np.pi * 9 * tt)
    phase = 2 * np.pi * np.cumsum(freq) / sr
    cry = (np.sin(phase) * 0.16 * np.minimum(1, tt / 0.12) * np.minimum(1, (dur - tt) / 0.25)).astype(np.float32)
    _add_mono(mix, cry, TOTAL - 0.8, gain=0.7, pan=0.45)
    # birds on the mountain path
    for bt in (26.4, 28.1, 30.3):
        bd = 0.22
        bt_arr = np.linspace(0, bd, int(bd * sr), dtype=np.float32)
        bf = 2400 + 700 * np.sin(2 * np.pi * 6 * bt_arr)
        bphase = 2 * np.pi * np.cumsum(bf) / sr
        chirp = (np.sin(bphase) * 0.05 * np.sin(np.pi * bt_arr / bd)).astype(np.float32)
        _add_mono(mix, chirp, bt, gain=0.8, pan=-0.4)
    peak = float(np.max(np.abs(mix))) + 1e-6
    if peak > 0.89:
        mix = mix / peak * 0.89
    pcm = (np.clip(mix, -1, 1) * 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return path


def main():
    make_spec()
    outs = render_shots()
    lst = os.path.join(HERE, "concat.txt")
    with open(lst, "w") as f:
        for o in outs:
            f.write(f"file '{o}'\n")
    silent = os.path.join(HERE, "shots1_5_silent.mp4")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", lst,
                    "-c", "copy", silent], check=True)
    wav = mix_audio(os.path.join(HERE, "audio", "mix_ep01_shots1_5.wav"))
    os.makedirs(os.path.dirname(FINAL), exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", silent, "-i", wav,
                    "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-preset", "veryfast",
                    "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k",
                    "-t", str(TOTAL), "-movflags", "+faststart", FINAL], check=True)
    print("FINAL", FINAL, probe(FINAL))


if __name__ == "__main__":
    main()
