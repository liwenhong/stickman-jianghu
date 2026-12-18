"""《火柴人江湖》第1集镜6-14: 劫道/对峙/起势/打斗(视频生成)/留情/致谢/立志/黑风寨卡点/字卡."""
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
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "ep01-shots1-5")))
from build_ep01_shots1_5 import BLUE, INK, bubble, caption, char, kf, shen, walk_kfs  # noqa: E402
from pipeline.audio import _add_mono, _karplus_pluck, _synth_clang, _synth_taiko, _synth_thud, _synth_whoosh  # noqa: E402
from pipeline.hybrid import probe, render_scene_frame  # noqa: E402

SPEC = os.path.join(HERE, "scene_ep01_shots6_14.json")
# (name, duration) — shot9 fight is video-generated, duration filled in at stitch time
SHOTS = [("shot6", 5.2), ("shot7", 12.2), ("shot8", 2.2), ("shot10", 4.6),
         ("shot11", 11.9), ("shot12", 5.6), ("shot13", 8.2), ("shot14", 3.0)]

BLACK = [26, 26, 28, 255]
BROWN = [122, 96, 72, 255]
ORANGE = [232, 116, 28, 255]
RED = [176, 36, 44, 245]


def chief(kfs):
    return char("chief", BLACK, kfs, crimson_sash=True, scale=1.08,
                weapon_type="dadao", weapon_len=172)


def bandit(cid, x, kfs=None, scale=0.96):
    # natural standing stance while talking; action poses only once fighting starts
    return char(cid, BLACK, kfs or [kf(0, x, -1, "stand_calm")],
                scale=scale, weapon_type="dadao", weapon_len=160)


def oldman(kfs):
    return char("old", BROWN, kfs, beard=True, scale=0.92,
                weapon_type="branch", weapon_len=150, weapon_color=[90, 70, 50, 255])


def shen_branch(kfs, has=True):
    return shen(kfs, weapon_type="branch", weapon_len=274, has_weapon=has)


def mountain_scene(duration, characters, dialogues=None, props=None, emotions=None,
                   cam=((1900, 1300, 0.78), (1900, 1300, 0.78)), leaves=True):
    (x0, y0, z0), (x1, y1, z1) = cam
    scene = {
        "duration": duration, "bg_kind": "mountain", "bg_seed": 11,
        "camera_keyframes": [
            {"t": 0, "x": x0, "y": y0, "zoom": z0, "ease": "linear"},
            {"t": duration, "x": x1, "y": y1, "zoom": z1, "ease": "ease_in_out"}],
        "characters": characters,
        "props": props or [{"kind": "basket", "x": 1340}],
        "dialogues": dialogues or [],
        "emotions": emotions or [],
    }
    if leaves:
        scene["leaves"] = [
            {"x": 1600, "y": 1100, "vx": -24, "vy": 28, "sway": 18, "spin": 34, "phase": 1},
            {"x": 2150, "y": 1020, "vx": -20, "vy": 24, "sway": 15, "spin": 28, "phase": 3},
        ]
    return scene


def make_spec():
    scenes = {}

    # ---- Shot 6: robbery ----
    scenes["shot6"] = mountain_scene(
        5.2,
        [oldman([kf(0, 1650, 1, "old_hunch"), kf(2.4, 1640, 1, "old_hunch",
                     pose_override={"torso": 36, "head": 40}),
                 kf(5.2, 1640, 1, "old_hunch", pose_override={"torso": 34, "head": 38})]),
         bandit("b1", 1880),
         chief([kf(0, 2080, -1, "point_taunt"), kf(2.2, 2080, -1, "point_taunt"),
                kf(5.2, 2080, -1, "boss_idle")]),
         bandit("b2", 2320, [kf(0, 2320, -1, "hand_on_hilt")]),
         bandit("b3", 2500, [kf(0, 2500, -1, "stand_calm", pose_override={"torso": -4})], 0.94)],
        dialogues=[bubble("chief", "老东西，买路钱！", 0.4, 2.25, RED, dx=-40),
                   bubble("old", "好汉，这是给孙子抓药的钱啊……", 2.45, 5.15, [122, 96, 72, 245])],
        cam=((1950, 1300, 0.76), (1980, 1290, 0.8)))

    # ---- Shot 7: Shen enters, confrontation, picks up branch ----
    shen7 = walk_kfs(0.0, 1.8, 1180, 1420, facing=1, carry=True, step=0.45)
    shen7 += [
        kf(2.6, 1420, 1, "carry_stand", has_weapon=True),
        kf(4.9, 1420, 1, "carry_stand", has_weapon=True),
        kf(5.6, 1400, 1, "insert_bend", has_weapon=True, ease="ease_in_out"),
        kf(6.3, 1400, 1, "insert_bend", has_weapon=False),
        kf(7.0, 1430, 1, "stand_calm", has_weapon=False, ease="ease_in_out"),
        kf(9.4, 1430, 1, "stand_calm", has_weapon=False),
        kf(10.0, 1440, 1, "branch_point", has_weapon=True, ease="ease_out"),
        kf(12.2, 1440, 1, "branch_point", has_weapon=True),
    ]
    # shen() helper defaults to broken spear; rebuild with branch after pickup via weapon swap:
    shen7_char = shen(shen7, weapon_type="branch", weapon_len=274, has_weapon=True)
    scenes["shot7"] = mountain_scene(
        12.2,
        [oldman([kf(0, 1640, 1, "old_hunch"), kf(12.2, 1600, -1, "old_hunch")]),
         shen7_char,
         bandit("b1", 1880),
         chief([kf(0, 2080, -1, "boss_idle"), kf(5.0, 2080, -1, "boss_idle"),
                kf(5.6, 2080, -1, "laugh_back", ease="ease_out"),
                kf(7.2, 2080, -1, "laugh_back", pose_override={"torso": -18, "head": -26}),
                kf(8.6, 2080, -1, "laugh_back"),
                kf(9.4, 2080, -1, "point_taunt", ease="ease_in_out"),
                kf(12.2, 2080, -1, "point_taunt")]),
         bandit("b2", 2320, [kf(0, 2320, -1, "hand_on_hilt")]),
         bandit("b3", 2500, [kf(0, 2500, -1, "stand_calm", pose_override={"torso": -4})], 0.94)],
        props=[{"kind": "basket", "x": 1340},
               {"kind": "broken_spear_stuck", "x": 1260, "t_start": 6.3, "t_end": 12.2}],
        dialogues=[bubble("shen", "几位，抢老人的药钱，", 0.5, 2.7, [29, 99, 220, 245]),
                   bubble("shen", "传出去不怕同行笑话？", 2.7, 4.9, [29, 99, 220, 245]),
                   bubble("chief", "哈哈哈，一个被逐出师门的废物，", 5.1, 7.4, RED, dx=-60),
                   bubble("chief", "也敢管黑风寨的事？", 7.4, 9.35, RED, dx=-60),
                   bubble("shen", "废物不废物，试试不就知道了。", 9.55, 12.15, [29, 99, 220, 245])],
        cam=((1900, 1300, 0.76), (1860, 1290, 0.8)))

    # ---- Shot 8: bandits rush, match-cut into generated fight ----
    def rush(cid, x0, x1, scale=0.96):
        return bandit(cid, x0, [kf(0, x0, -1, "bandit_crouch_rush"),
                                kf(2.2, x1, -1, "bandit_crouch_rush", ease="dash")], scale)
    scenes["shot8"] = mountain_scene(
        2.2,
        [oldman([kf(0, 1600, -1, "old_hunch"), kf(1.6, 1420, -1, "old_hunch", ease="ease_out"),
                 kf(2.2, 1420, -1, "old_hunch")]),
         shen_branch([kf(0, 1440, 1, "branch_point"), kf(1.2, 1560, 1, "spear_guard", ease="ease_out"),
                      kf(1.8, 1600, 1, "spear_guard", ease="dash"),
                      kf(2.2, 1600, 1, "spear_guard")]),
         bandit("b1", 1880, [kf(0, 1880, -1, "stand_calm"),
                             kf(1.2, 1900, -1, "bandit_crouch_rush", ease="ease_in"),
                             kf(1.8, 1920, -1, "bandit_crouch_rush", ease="dash"),
                             kf(2.2, 1920, -1, "bandit_crouch_rush")]),
         chief([kf(0, 2080, -1, "point_taunt"), kf(1.2, 2180, -1, "chief_overhead_chop", ease="ease_in"),
                kf(1.8, 2220, -1, "chief_overhead_chop", ease="dash"),
                kf(2.2, 2220, -1, "chief_overhead_chop")]),
         bandit("b2", 2320, [kf(0, 2320, -1, "hand_on_hilt"),
                             kf(1.2, 2400, -1, "bandit_crouch_rush", ease="ease_in"),
                             kf(1.8, 2420, -1, "bandit_crouch_rush", ease="dash"),
                             kf(2.2, 2420, -1, "bandit_crouch_rush")]),
         bandit("b3", 2500, [kf(0, 2500, -1, "stand_calm"),
                             kf(1.2, 2560, -1, "bandit_crouch_rush", ease="ease_in"),
                             kf(1.8, 2580, -1, "bandit_crouch_rush", ease="dash"),
                             kf(2.2, 2580, -1, "bandit_crouch_rush")], 0.94)],
        props=[{"kind": "basket", "x": 1340}, {"kind": "broken_spear_stuck", "x": 1260}],
        cam=((1900, 1290, 0.8), (2000, 1280, 0.82)))

    # ---- Fight keyframes (no UI) for video generation ----
    scenes["shot9_start"] = mountain_scene(
        0.1,
        [oldman([kf(0, 1420, -1, "old_hunch")]),
         shen_branch([kf(0, 1600, 1, "spear_guard")]),
         bandit("b1", 1920),
         chief([kf(0, 2220, -1, "chief_overhead_chop")]),
         bandit("b2", 2420), bandit("b3", 2580, scale=0.94)],
        props=[{"kind": "basket", "x": 1340}, {"kind": "broken_spear_stuck", "x": 1260}],
        cam=((2000, 1280, 0.82), (2000, 1280, 0.82)), leaves=False)
    scenes["shot9_end"] = mountain_scene(
        0.1,
        [oldman([kf(0, 1420, -1, "old_hunch")]),
         shen_branch([kf(0, 1720, 1, "spear_lunge_finish", pose_override={"weapon_ang": 84})]),
         char("chief", BLACK, [kf(0, 2080, -1, "shock_lean_back", has_weapon=False)],
              crimson_sash=True, scale=1.08, weapon_type="dadao", has_weapon=False),
         bandit("b1", 2300, [kf(0, 2300, -1, "sprawled_back", has_weapon=False)]),
         bandit("b2", 2480, [kf(0, 2480, 1, "knockback_seated", has_weapon=False)]),
         bandit("b3", 2620, [kf(0, 2620, -1, "collapse_flat", has_weapon=False)], 0.94)],
        props=[{"kind": "basket", "x": 1340}, {"kind": "broken_spear_stuck", "x": 1260},
               {"kind": "dadao_ground", "x": 2160, "y": 1642, "angle": 10}],
        cam=((2000, 1280, 0.82), (2000, 1280, 0.82)), leaves=False)

    # ---- Shot 10: 留情, bandits flee right ----
    def flee(cid, x0, delay=0.0, scale=0.96, pose0="sprawled_back"):
        kfs = [kf(0, x0, 1, pose0, has_weapon=False),
               kf(1.6 + delay, x0 + 60, 1, "bandit_crouch_rush", has_weapon=False, ease="ease_out")]
        kfs += walk_kfs(1.6 + delay, 4.6, x0 + 60, x0 + 980, facing=1, step=0.34)
        for k in kfs:
            k["has_weapon"] = False
        return char(cid, BLACK, kfs, scale=scale, weapon_type="dadao", has_weapon=False)
    chief10 = [kf(0, 2080, -1, "shock_lean_back", has_weapon=False),
               kf(1.8, 2120, 1, "bandit_crouch_rush", has_weapon=False, ease="ease_out")]
    chief10 += walk_kfs(1.8, 4.6, 2120, 3120, facing=1, step=0.34)
    for k in chief10:
        k["has_weapon"] = False
    scenes["shot10"] = mountain_scene(
        4.6,
        [oldman([kf(0, 1420, -1, "old_hunch"), kf(4.6, 1420, 1, "old_hunch")]),
         shen_branch([kf(0, 1720, 1, "spear_lunge_finish", pose_override={"weapon_ang": 84}),
                      kf(1.2, 1720, 1, "branch_point", ease="ease_in_out"),
                      kf(4.6, 1720, 1, "branch_point")]),
         char("chief", BLACK, chief10, crimson_sash=True, scale=1.08,
              weapon_type="dadao", has_weapon=False),
         flee("b1", 2300, 0.1), flee("b2", 2480, 0.25, pose0="knockback_seated"),
         flee("b3", 2620, 0.4, 0.94, "collapse_flat")],
        props=[{"kind": "basket", "x": 1340}, {"kind": "broken_spear_stuck", "x": 1260},
               {"kind": "dadao_ground", "x": 2160, "y": 1642, "angle": 10}],
        dialogues=[bubble("shen", "这一招，叫『留情』。", 0.35, 2.3, [29, 99, 220, 245]),
                   bubble("shen", "因为我只用了三分力。", 2.3, 4.5, [29, 99, 220, 245])],
        cam=((2000, 1280, 0.82), (1980, 1290, 0.8)))

    # ---- Shot 11: old man thanks, warns about orange chief ----
    scenes["shot11"] = mountain_scene(
        11.9,
        [oldman([kf(0, 1580, 1, "kneel_both"), kf(3.0, 1580, 1, "kneel_both"),
                 kf(4.2, 1580, 1, "old_hunch", ease="ease_in_out"),
                 kf(5.9, 1580, 1, "old_hunch"),
                 kf(8.0, 1580, 1, "old_hunch", pose_override={"torso": 22, "head": 18}),
                 kf(11.9, 1580, 1, "old_hunch", pose_override={"torso": 24, "head": 20})]),
         shen_branch([kf(0, 1780, -1, "branch_point"), kf(3.0, 1740, -1, "help_bend", ease="ease_in_out"),
                      kf(4.2, 1740, -1, "help_bend"), kf(5.2, 1760, -1, "stand_calm", ease="ease_in_out"),
                      kf(11.9, 1760, -1, "stand_calm")], has=False)],
        props=[{"kind": "basket", "x": 1340}, {"kind": "broken_spear_stuck", "x": 1260},
               {"kind": "dadao_ground", "x": 2160, "y": 1642, "angle": 10}],
        dialogues=[bubble("old", "少侠！少侠尊姓大名？", 0.4, 2.95, [122, 96, 72, 245]),
                   bubble("shen", "无名小卒，刚被逐出师门。", 3.15, 5.7, [29, 99, 220, 245]),
                   bubble("old", "黑风寨势力大，少侠快走吧，", 5.95, 8.6, [122, 96, 72, 245]),
                   bubble("old", "他们寨主是橙衣快刀，杀人不眨眼！", 8.6, 11.75, [122, 96, 72, 245])],
        cam=((1750, 1290, 0.82), (1720, 1280, 0.86)))

    # ---- Shot 12: insert broken spear, resolve, walk toward fortress ----
    shen12 = [kf(0, 1760, -1, "stand_calm"),
              kf(1.0, 1500, -1, "walk_a", ease="linear"), kf(1.45, 1400, -1, "walk_b", ease="linear"),
              kf(1.9, 1360, 1, "insert_bend", ease="ease_in_out"),
              kf(2.5, 1360, 1, "insert_bend"),
              kf(3.1, 1400, 1, "stand_calm", ease="ease_in_out"),
              kf(4.6, 1400, 1, "stand_calm")]
    shen12 += walk_kfs(4.6, 5.6, 1400, 1780, facing=1, step=0.34)
    scenes["shot12"] = mountain_scene(
        5.6,
        [oldman([kf(0, 1580, 1, "old_hunch"), kf(5.6, 1580, 1, "old_hunch")]),
         shen(shen12, weapon_type="branch", has_weapon=False)],
        props=[{"kind": "basket", "x": 1340},
               {"kind": "broken_spear_stuck", "x": 1260, "t_start": 0, "t_end": 5.6}],
        dialogues=[bubble("shen", "橙衣快刀……正好，", 0.7, 2.6, [29, 99, 220, 245]),
                   bubble("shen", "我缺一把枪，也缺一个说法。", 2.6, 4.85, [29, 99, 220, 245])],
        cam=((1650, 1290, 0.82), (1750, 1290, 0.8)))

    # ---- Shot 13: fortress, chief reports, orange boss appears ----
    shen13 = walk_kfs(0.0, 3.6, 1180, 1880, facing=1, step=0.45, scale0=0.78, scale1=0.72)
    shen13.append(kf(8.2, 1880, 1, "stand_calm", scale=0.72))
    chief13 = walk_kfs(0.4, 2.6, 1050, 2050, facing=1, step=0.34, scale0=0.9, scale1=0.92)
    chief13 += [kf(3.1, 2080, 1, "kneel_both", scale=0.92, has_weapon=False, ease="ease_in_out"),
                kf(8.2, 2080, 1, "kneel_both", scale=0.92, has_weapon=False)]
    for k in chief13:
        k["has_weapon"] = False
    scenes["shot13"] = {
        "duration": 8.2, "bg_kind": "fortress", "bg_seed": 13,
        "camera_keyframes": [
            {"t": 0, "x": 2050, "y": 1280, "zoom": 0.78, "ease": "linear"},
            {"t": 8.2, "x": 2120, "y": 1270, "zoom": 0.84, "ease": "ease_in_out"}],
        "characters": [
            shen(shen13, weapon_type="branch", has_weapon=False),
            char("chief", BLACK, chief13, crimson_sash=True, weapon_type="dadao", has_weapon=False),
            char("boss", ORANGE,
                 [kf(4.4, 2335, -1, "boss_idle", hold_before=False),
                  kf(8.2, 2335, -1, "boss_idle")],
                 scale=1.05, weapon_type="katana", weapon_len=170,
                 weapon_glow=[255, 150, 60, 160]),
        ],
        "props": [],
        "dialogues": [bubble("chief", "寨主，就是那小子！", 0.5, 2.3, RED, dx=60),
                      bubble("chief", "他说……他说要来讨个说法！", 2.3, 4.35, RED, dx=60),
                      caption("江湖第一课：麻烦，躲是躲不掉的。", 4.7, 8.1)],
        "emotions": [{"kind": "aura", "target": "boss", "t_start": 4.4, "t_end": 8.2, "dx": 0, "dy": -80}],
    }

    # ---- Shot 14: next-episode card ----
    scenes["shot14"] = {
        "duration": 3.0, "bg_kind": "fortress", "bg_seed": 13,
        "camera_keyframes": [
            {"t": 0, "x": 2120, "y": 1270, "zoom": 0.84, "ease": "linear"},
            {"t": 3.0, "x": 2120, "y": 1270, "zoom": 0.86, "ease": "ease_in_out"}],
        "characters": [
            shen([kf(0, 1880, 1, "stand_calm", scale=0.72)], weapon_type="branch", has_weapon=False),
            char("boss", ORANGE, [kf(0, 2335, -1, "boss_idle")], scale=1.05,
                 weapon_type="katana", weapon_len=170, weapon_glow=[255, 150, 60, 160]),
        ],
        "props": [],
        "dialogues": [caption("《火柴人江湖》", 0.1, 3.0, "top_title"),
                      caption("第二集 · 夜闯黑风寨", 0.4, 3.0, "bottom", subtext="— 敬请期待 —")],
    }

    spec = {"fps": 30, "scenes": scenes, "keyframes": []}
    with open(SPEC, "w", encoding="utf-8") as f:
        json.dump(spec, f, ensure_ascii=False, indent=2)
    return spec


def export_keyframes(spec):
    for name in ("shot9_start", "shot9_end"):
        img = render_scene_frame(spec["scenes"][name], 0, ui=False)
        path = os.path.join(HERE, f"{name}.png")
        img.save(path)
        print("keyframe", path, img.size)


if __name__ == "__main__":
    export_keyframes(make_spec())


def voice_wav(name, atempo=1.15):
    src = os.path.join(HERE, "audio", f"{name}.mp3")
    dst = os.path.join(HERE, "audio", f"{name}.wav")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", src, "-af", f"atempo={atempo}",
                    "-ar", "44100", "-ac", "1", dst], check=True)
    with wave.open(dst) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0


def mix_audio(path, fight_dur, fight_wav=None):
    total = 52.9 + fight_dur
    sr = 44100
    mix = np.zeros((int(total * sr), 2), dtype=np.float32)
    notes = [293.66, 349.23, 440.0, 392.0, 523.25, 440.0, 349.23, 293.66]
    t, i = 0.2, 0
    while t < total - 1.5:
        in_fight = 19.6 <= t < 19.6 + fight_dur
        _add_mono(mix, _karplus_pluck(notes[i % len(notes)], 2.0, decay=0.9965),
                  t, gain=0.07 if in_fight else 0.10, pan=(-0.25 if i % 2 == 0 else 0.25))
        t += 1.3 if in_fight else 2.6
        i += 1
    F = fight_dur
    for name, start, gain in [
        ("s6_chief", 0.4, 1.0), ("s6_old", 2.45, 0.95),
        ("s7_shen1", 5.7, 0.95), ("s7_chief", 10.3, 1.0), ("s7_shen2", 14.75, 0.95),
        ("s10_shen", 19.95 + F, 0.98),
        ("s11_old1", 24.6 + F, 0.95), ("s11_shen", 27.35 + F, 0.95), ("s11_old2", 30.15 + F, 0.95),
        ("s12_shen", 36.8 + F, 0.95),
        ("s13_chief", 42.2 + F, 1.0), ("s13_shen", 46.4 + F, 0.95),
    ]:
        _add_mono(mix, voice_wav(name), start, gain=gain, pan=0.0)
    # fight SFX bed (under generated audio if present)
    for dt, kind in [(0.3, "whoosh"), (1.6, "clang"), (3.0, "whoosh"), (4.4, "thud"),
                     (6.0, "whoosh"), (7.6, "clang"), (9.2, "whoosh"), (10.8, "clang")]:
        if dt >= fight_dur - 0.5:
            break
        snd = {"whoosh": lambda: _synth_whoosh(0.4, 600, 2200),
               "clang": lambda: _synth_clang(0.6),
               "thud": lambda: _synth_thud(0.5)}[kind]()
        _add_mono(mix, snd, 19.6 + dt, gain=0.4, pan=0.15)
    for dt in np.arange(0.0, fight_dur - 0.4, 1.3):
        _add_mono(mix, _synth_taiko(0.7), 19.6 + float(dt), gain=0.32)
    _add_mono(mix, _synth_taiko(1.0), 19.6 + fight_dur - 0.2, gain=0.5)
    if fight_wav and os.path.exists(fight_wav):
        with wave.open(fight_wav) as w:
            frames = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
            if w.getnchannels() == 2:
                frames = frames.reshape(-1, 2).mean(axis=1)
        _add_mono(mix, frames[: int(fight_dur * sr)], 19.6, gain=0.65, pan=0.0)
    peak = float(np.max(np.abs(mix))) + 1e-6
    if peak > 0.89:
        mix = mix / peak * 0.89
    pcm = (np.clip(mix, -1, 1) * 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return total


def stitch(fight_path):
    fight_norm = os.path.join(HERE, "shot9_fight_norm.mp4")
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
    order = ["shot6", "shot7", "shot8", None, "shot10", "shot11", "shot12", "shot13", "shot14"]
    lst = os.path.join(HERE, "concat.txt")
    with open(lst, "w") as f:
        for name in order:
            f.write(f"file '{fight_norm if name is None else os.path.join(HERE, name + '.mp4')}'\n")
    silent = os.path.join(HERE, "shots6_14_silent.mp4")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", lst,
                    "-c", "copy", silent], check=True)
    wav = os.path.join(HERE, "audio", "mix_ep01_shots6_14.wav")
    total = mix_audio(wav, fight_dur, fight_wav)
    seg = os.path.abspath(os.path.join(HERE, "..", "files", "火柴人江湖_第1集_镜6-14_劫道打斗.mp4"))
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", silent, "-i", wav,
                    "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-preset", "veryfast",
                    "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k",
                    "-t", str(total), "-movflags", "+faststart", seg], check=True)
    # full episode = shots1-5 + segment
    first = os.path.abspath(os.path.join(HERE, "..", "files", "火柴人江湖_第1集_前5镜_逐出师门.mp4"))
    full = os.path.abspath(os.path.join(HERE, "..", "files", "火柴人江湖_第1集_逐出师门_完整版.mp4"))
    lst2 = os.path.join(HERE, "concat_full.txt")
    with open(lst2, "w") as f:
        f.write(f"file '{first}'\nfile '{seg}'\n")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", lst2,
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", full], check=True)
    print("SEGMENT", seg, probe(seg))
    print("FULL", full, probe(full))
    return seg, full
