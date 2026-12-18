"""Build the ~15s sample: new procedural intro/outro + the zip's two AI fight shots.

Timeline (30fps, 1080x1920):
  0.00-2.70  procedural intro  (new title/dialogue, last frame pinned to ref_shot1_start)
  2.70-7.73  ai_shot1.mp4      (from the provided zip: sidestep, wrist tap, branch sweep)
  7.73-12.77 ai_shot2.mp4      (from the provided zip: vault, reverse thrust, stop at throat)
 12.77-15.07 procedural outro  (first frame pinned to ref_shot2_end, new closing caption)
"""
import copy
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from pipeline.hybrid import probe, render_clip_from_spec, stitch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(ROOT, "hybrid_assets", "shen_qingyi")
SPEC_IN = os.path.join(ASSETS, "scene_shen_qingyi.json")
SPEC_OUT = os.path.join(HERE, "scene_sample15.json")
FINAL = os.path.abspath(os.path.join(ROOT, "..", "..", "files", "火柴人江湖_15秒样片_竹林借路.mp4"))


def make_spec() -> str:
    with open(SPEC_IN, encoding="utf-8") as f:
        spec = json.load(f)
    spec = copy.deepcopy(spec)

    intro = spec["scenes"]["intro_story"]
    intro["duration"] = 2.7
    intro["dialogues"] = [
        {"style": "caption", "position": "top_title",
         "text": "《火柴人江湖》样片 · 竹林借路",
         "t_start": 0.0, "t_end": 2.6, "fade_in": 0.2, "fade_out": 0.25},
        {"style": "bubble", "speaker": "chief", "text": "站住！留下买路财！",
         "t_start": 0.25, "t_end": 1.35, "fade_in": 0.12, "fade_out": 0.12,
         "accent": [176, 36, 44, 245], "dx": -40},
        {"style": "bubble", "speaker": "shen", "text": "借路一过，如何？",
         "t_start": 1.45, "t_end": 2.45, "fade_in": 0.12, "fade_out": 0.15,
         "accent": [29, 99, 220, 245]},
    ]
    intro["emotions"] = [
        {"kind": "glint", "target": "shen", "t_start": 1.7, "t_end": 2.5, "dx": 34, "dy": -62}
    ]
    for ch in intro["characters"]:
        if ch["id"] == "shen":
            ch["keyframes"] = [
                {"t": 0.0, "x": 1230, "facing": 1, "pose": "spear_rest"},
                {"t": 1.45, "x": 1230, "facing": 1, "pose": "spear_rest"},
                {"t": 2.2, "x": 1230, "facing": 1, "pose": "spear_guard", "ease": "ease_out"},
                {"t": 2.7, "x": 1230, "facing": 1, "pose": "spear_guard"},
            ]

    outro = spec["scenes"]["outro_story"]
    outro["duration"] = 2.3
    outro["camera_keyframes"] = [
        {"t": 0, "x": 1720, "y": 1300, "zoom": 0.74},
        {"t": 2.3, "x": 1640, "y": 1320, "zoom": 0.8, "ease": "ease_in_out"},
    ]
    outro["dialogues"] = [
        {"style": "caption", "position": "bottom",
         "text": "「青云门不要的人，江湖收。」",
         "subtext": "— 沈青衣 · 下集待续 —",
         "t_start": 0.35, "t_end": 2.3, "fade_in": 0.45, "fade_out": 0.0}
    ]

    with open(SPEC_OUT, "w", encoding="utf-8") as f:
        json.dump(spec, f, ensure_ascii=False, indent=2)
    return SPEC_OUT


def main():
    spec_path = make_spec()
    intro = os.path.join(HERE, "intro_sample15.mp4")
    outro = os.path.join(HERE, "outro_sample15.mp4")
    render_clip_from_spec(spec_path, "intro_story", intro)
    render_clip_from_spec(spec_path, "outro_story", outro)

    clips = [intro,
             os.path.join(ASSETS, "ai_shot1.mp4"),
             os.path.join(ASSETS, "ai_shot2.mp4"),
             outro]
    durs = [probe(c)["duration"] for c in clips]
    starts = [0.0]
    for d in durs[:-1]:
        starts.append(starts[-1] + d)
    s_intro, s1, s2, s_out = starts
    total = starts[-1] + durs[-1]
    print("segment durations:", [round(d, 3) for d in durs], "total:", round(total, 3))

    audio_spec = {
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
    os.makedirs(os.path.dirname(FINAL), exist_ok=True)
    tl = stitch(clips, FINAL, audio_spec=audio_spec)
    print(json.dumps(tl, ensure_ascii=False, indent=2))
    print("final probe:", probe(FINAL))


if __name__ == "__main__":
    main()
