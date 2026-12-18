"""场景演示样片: 客栈落座 / 竹林行走 / 山道骑马 / 市集多人, 每段6秒."""
import json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
PIPE = os.path.abspath(os.path.join(HERE, "..", "pipeline-import", "stickman-jianghu"))
sys.path.insert(0, PIPE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "ep01-shots1-5")))
from build_ep01_shots1_5 import BLUE, bubble, caption, char, kf, shen  # noqa: E402
from pipeline.hybrid import render_scene_frame  # noqa: E402

NAVY = [35, 52, 110, 255]; GREY = [92, 98, 104, 255]; BROWN = [128, 92, 60, 255]
GREEN = [52, 110, 78, 255]; RED = [178, 52, 48, 255]; PURPLE = [112, 72, 150, 255]

def walk_kfs(t0, t1, x0, x1, facing, dy=0, sc=1.0, step=0.45):
    kfs = []
    n = max(2, int((t1 - t0) / step))
    for i in range(n + 1):
        u = i / n
        kfs.append(kf(t0 + (t1 - t0) * u, x0 + (x1 - x0) * u, facing,
                      "walk_a" if i % 2 == 0 else "walk_b",
                      ground_dy=dy, scale=sc, ease="linear"))
    return kfs

def scene(kind, dur, chars, dialogues=None, horses=None, cam=((1700, 1260, 0.8), (1700, 1260, 0.82))):
    (x0, y0, z0), (x1, y1, z1) = cam
    s = {"duration": dur, "bg_kind": kind, "bg_seed": 21,
         "camera_keyframes": [{"t": 0, "x": x0, "y": y0, "zoom": z0}, {"t": dur, "x": x1, "y": y1, "zoom": z1}],
         "characters": chars, "dialogues": dialogues or []}
    if horses:
        s["horses"] = horses
    return s

scenes = {}
# 1 客栈: 蓝衣进门走到桌边坐下, 掌柜在柜台后, 远桌客人, 小二端茶走过
hero = shen(walk_kfs(0, 2.6, 900, 1560, 1, dy=46, sc=1.06) + [
    kf(3.2, 1620, 1, "seated_master", ground_dy=6, scale=1.06, ease="ease_out"),
    kf(6.0, 1620, 1, "seated_master", ground_dy=6, scale=1.06)])
keeper = char("keeper", BROWN, [kf(0, 2620, -1, "stand_calm", ground_dy=-118, scale=0.9),
                                kf(6, 2620, -1, "stand_calm", ground_dy=-118, scale=0.9)], has_weapon=False)
guest1 = char("g1", GREY, [kf(0, 900, 1, "seated_master", ground_dy=-96, scale=0.88),
                           kf(6, 900, 1, "seated_master", ground_dy=-96, scale=0.88)], has_weapon=False)
guest2 = char("g2", GREEN, [kf(0, 1080, -1, "seated_master", ground_dy=-96, scale=0.88),
                            kf(6, 1080, -1, "seated_master", ground_dy=-96, scale=0.88)], has_weapon=False)
waiter = char("waiter", RED, walk_kfs(1.2, 5.6, 2500, 1960, -1, dy=88, sc=1.1), has_weapon=False)
scenes["inn"] = scene("inn", 6.0, [guest1, guest2, keeper, hero, waiter],
    dialogues=[caption("场景一 · 客栈", 0.0, 2.2, position="top"),
               bubble("keeper", "客官里面请！", 0.4, 2.4, accent=BROWN),
               bubble("shen", "一壶茶，靠窗。", 3.4, 5.6, accent=BLUE)])
# 2 竹林: 蓝衣沿小径走来(由远及近), 樵夫迎面走过, 远处行人
hero2 = shen(walk_kfs(0, 6, 1250, 2050, 1, dy=-30, sc=0.94)[:7] +
             walk_kfs(3.0, 6.0, 1680, 2280, 1, dy=64, sc=1.1))
wood = char("wood", BROWN, walk_kfs(0, 6, 2450, 1150, -1, dy=10, sc=1.0), has_weapon=False)
far = char("far", GREY, walk_kfs(0, 6, 1500, 2050, 1, dy=-92, sc=0.8), has_weapon=False)
scenes["bamboo"] = scene("bamboo2", 6.0, [far, wood, hero2],
    dialogues=[caption("场景二 · 竹林小径", 0.0, 2.2, position="top")],
    cam=((1720, 1240, 0.78), (1720, 1240, 0.82)))
# 3 骑马: 蓝衣策马过山道, 同伴骑马在后, 路人避让
horses = [
    {"rider_color": BLUE, "headband_color": [34, 196, 214, 255], "color": [96, 64, 44, 255],
     "keyframes": [kf(0, 620, 1, "stand_calm", ground_dy=58, scale=1.08, ease="linear"),
                   kf(6, 2920, 1, "stand_calm", ground_dy=58, scale=1.08, ease="linear")]},
    {"rider_color": PURPLE, "headband": False, "color": [52, 50, 54, 255], "phase": 0.7,
     "keyframes": [kf(0, 240, 1, "stand_calm", ground_dy=-34, scale=0.92, ease="linear"),
                   kf(6, 2520, 1, "stand_calm", ground_dy=-34, scale=0.92, ease="linear")]},
]
walker = char("walker", GREY, walk_kfs(0, 6, 2350, 2650, 1, dy=-70, sc=0.86), has_weapon=False)
scenes["horse"] = scene("mountain", 6.0, [walker],
    dialogues=[caption("场景三 · 策马山道", 0.0, 2.2, position="top")], horses=horses,
    cam=((1700, 1220, 0.72), (1700, 1220, 0.76)))
# 4 市集: 多人不同深度穿行, 蓝衣停在摊前
crowd = []
for i, (x0, x1, dy, sc, col) in enumerate([
        (900, 2500, -84, 0.82, GREY), (2600, 1100, -60, 0.88, GREEN),
        (700, 2400, 96, 1.12, BROWN), (2750, 900, 130, 1.18, RED)]):
    crowd.append(char(f"c{i}", col, walk_kfs(0, 6, x0, x1, 1 if x1 > x0 else -1, dy=dy, sc=sc),
                      has_weapon=False))
hero4 = shen(walk_kfs(0, 3.4, 1150, 2050, 1, dy=30, sc=1.04) + [
    kf(4.0, 2100, 1, "stand_calm", ground_dy=30, scale=1.04, ease="ease_out"),
    kf(6.0, 2100, 1, "stand_calm", ground_dy=30, scale=1.04)])
scenes["market"] = scene("market", 6.0, crowd[:2] + [hero4] + crowd[2:],
    dialogues=[caption("场景四 · 市集", 0.0, 2.2, position="top"),
               bubble("shen", "这剑穗，怎么卖？", 4.2, 6.0, accent=BLUE)], cam=((1720, 1240, 0.68), (1720, 1240, 0.72)))

spec = {"fps": 30, "scenes": scenes, "keyframes": []}
path = os.path.join(HERE, "scene_demo.json")
with open(path, "w", encoding="utf-8") as f:
    json.dump(spec, f, ensure_ascii=False)
print("spec", path)
for name, t in [("inn", 4.6), ("bamboo", 4.0), ("horse", 3.2), ("market", 4.8)]:
    img = render_scene_frame(scenes[name], t, ui=True)
    img.save(os.path.join(HERE, f"demo_{name}.png"))
    print("frame", name)
