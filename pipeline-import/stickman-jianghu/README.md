# 《火柴人江湖》程序化 2D 动画制片流水线

一套完全由 **JSON 剧本驱动** 的 9:16 竖屏火柴人武侠短视频程序化渲染引擎，专为系列化、批量产出设计。

## 目录结构

```text
/workspace/stickman-jianghu/
├── README.md                  # 架构与剧本编写说明
├── pipeline/
│   ├── __init__.py
│   ├── background.py          # 作业本浅蓝横线纸 + 水墨竹林/茅屋/木篱笆/远山宽幅全景生成
│   ├── skeleton.py            # 2D FK 骨骼系统、文戏/武戏动作库、缓动曲线与武器/配饰
│   ├── vfx.py                 # 杂兵无血腥线条物理解体、2D 空间扭曲置换波、刀光、火花、漫画情绪符号
│   ├── camera.py              # 虚拟摄像机（推拉摇移/切镜/震动）+ 墨绘气泡与手写风字幕
│   ├── audio.py               # 程序化 WAV 音轨合成（古筝/笛氛围、战鼓、金属拼刀、破空、大招低频、静音留白）
│   └── render.py              # 多核并行渲染 CLI + FFmpeg H.264/AAC 合成 + 12 格验收图生成
├── episodes/
│   └── demo_ep01.json         # 第一集样片完整剧本（约 26.5 秒）
└── output/
    ├── demo_ep01.mp4          # 1080x1920 30fps 成片
    └── contact_sheet.png      # 12 格关键帧视觉自检图
```

## 快速渲染

```bash
cd /workspace/stickman-jianghu
python3 -m pipeline.render episodes/demo_ep01.json output/demo_ep01.mp4 --contact-sheet output/contact_sheet.png
```

## 如何制作新一集？

复制 `episodes/demo_ep01.json` 为 `episodes/ep02.json`，按需修改以下字段即可一键出片：

1. **`characters`**：配置角色颜色、武器长度/发光色、可选标志物（`"headband": true` 飘动发带，`"bamboo_hat": true` 斗笠）、关键帧时间轴（`t`, `x`, `facing`, `pose`, `ease`, `jump_arc`）以及杂兵解体时间 `shatter_time`。
2. **内置动作库（`pipeline/skeleton.py -> POSE_LIBRARY`）**：
   - 文戏：`stand_calm`（静立）、`hand_on_hilt`（按剑）、`salute`（抱拳）、`point_taunt`（指人挑衅）、`boss_idle`（Boss 负手压场）、`kneel_hurt`（单膝跪地）、`collapse_flat`（倒地）。
   - 武戏：`ready_stance`（戒备）、`dash_forward`（前倾突进）、`slash_windup`（蓄力）、`slash_sweep`（大范围横斩）、`slash_follow`（收刀）、`x_clash`（X 形拼刀）、`parry_high`（高位格挡）、`leap_air` / `leap_vault`（腾空越顶）、`brace_wave`（架刀硬抗）、`boss_charge`（大招蓄力）、`iai_crouch` / `iai_still`（居合蓄势与错身静止）。
3. **`dialogues` & `emotions`**：添加对白气泡（`style: "bubble"`）、笔记本页眉/页脚批注字幕（`style: "caption"`），以及头顶漫画符号（`!`, `glint`, `aura`, `sweat`）。
4. **`camera_keyframes` & `shakes` & `hit_stops`**：控制虚拟镜头推拉摇移、镜头震动与打击定格。
5. **`energy_waves`**：设置大招能量波轨迹与 `displacement` 强度，自动驱动背景作业本横线与水墨竹林产生液化扭曲。
6. **`audio_cues` & `silence_windows`**：精准对齐音效与彻底静音留白窗口。
