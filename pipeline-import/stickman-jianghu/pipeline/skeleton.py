"""2D Forward-Kinematics articulated stickman rig, pose library, and easing."""

import math
from typing import Dict, List, Tuple, Optional
from PIL import ImageDraw

# Standard stickman bone lengths in world pixels (~335px standing height)
HEAD_RADIUS = 30.0
NECK_LEN = 12.0
TORSO_LEN = 104.0
UPPER_ARM = 60.0
FORE_ARM = 56.0
THIGH_LEN = 78.0
SHIN_LEN = 78.0
STROKE_W = 11

# Weapon registry. "katana" is the legacy default and renders exactly as before.
WEAPON_TYPES = ("katana", "branch", "dadao", "broken_spear", "wooden_spear")
DEFAULT_WEAPON_LEN = {"katana": 152.0, "branch": 274.0, "dadao": 172.0, "broken_spear": 165.0, "wooden_spear": 280.0}
BRANCH_BUTT_LEN = 62.0  # branch extends behind the grip (spear hold), world px
CRIMSON = (196, 32, 44, 255)
CYAN_RIBBON = (34, 196, 214, 255)

# Angles are in degrees, in local facing space (+1 = facing right):
# 0 deg = straight down (+Y), +90 deg = forward (+X), -90 deg = backward (-X), 180 deg = straight up (-Y).
# Torso angle: 0 deg = straight up (-Y), +deg = lean forward (+X), -deg = lean back (-X).
POSE_LIBRARY: Dict[str, Dict[str, float]] = {
    "stand_calm": {
        "torso": 3, "head": 0,
        "l_uarm": -14, "l_farm": 8,
        "r_uarm": 16, "r_farm": 32,
        "l_thigh": -12, "l_shin": -14,
        "r_thigh": 14, "r_shin": 10,
        "weapon_ang": -55, "hip_dy": 0,
    },
    "hand_on_hilt": {
        "torso": 5, "head": 2,
        "l_uarm": 28, "l_farm": 85,
        "r_uarm": -8, "r_farm": 62,
        "l_thigh": -14, "l_shin": -16,
        "r_thigh": 16, "r_shin": 12,
        "weapon_ang": -110, "hip_dy": 2,
    },
    "salute": {
        "torso": 10, "head": 8,
        "l_uarm": 52, "l_farm": 115,
        "r_uarm": 48, "r_farm": 118,
        "l_thigh": -10, "l_shin": -10,
        "r_thigh": 12, "r_shin": 10,
        "weapon_ang": -100, "hip_dy": 0,
    },
    "point_taunt": {
        "torso": 8, "head": 4,
        "l_uarm": -22, "l_farm": -30,
        "r_uarm": 88, "r_farm": 92,
        "l_thigh": -16, "l_shin": -18,
        "r_thigh": 18, "r_shin": 14,
        "weapon_ang": 90, "hip_dy": 2,
    },
    "ready_stance": {
        "torso": 18, "head": 10,
        "l_uarm": -35, "l_farm": 15,
        "r_uarm": 52, "r_farm": 102,
        "l_thigh": -34, "l_shin": -42,
        "r_thigh": 38, "r_shin": 16,
        "weapon_ang": 132, "hip_dy": 22,
    },
    "boss_idle": {
        "torso": -4, "head": -2,
        "l_uarm": -18, "l_farm": -10,
        "r_uarm": 24, "r_farm": 35,
        "l_thigh": -16, "l_shin": -18,
        "r_thigh": 18, "r_shin": 14,
        "weapon_ang": -25, "hip_dy": 0,
    },
    "dash_forward": {
        "torso": 44, "head": 30,
        "l_uarm": -65, "l_farm": -80,
        "r_uarm": 75, "r_farm": 105,
        "l_thigh": -58, "l_shin": -88,
        "r_thigh": 58, "r_shin": 12,
        "weapon_ang": 155, "hip_dy": 40,
    },
    "slash_windup": {
        "torso": -12, "head": -4,
        "l_uarm": 40, "l_farm": 75,
        "r_uarm": -115, "r_farm": -145,
        "l_thigh": -28, "l_shin": -36,
        "r_thigh": 32, "r_shin": 18,
        "weapon_ang": -170, "hip_dy": 16,
    },
    "slash_sweep": {
        "torso": 36, "head": 22,
        "l_uarm": -62, "l_farm": -75,
        "r_uarm": 98, "r_farm": 95,
        "l_thigh": -44, "l_shin": -56,
        "r_thigh": 52, "r_shin": 20,
        "weapon_ang": 88, "hip_dy": 30,
    },
    "slash_follow": {
        "torso": 26, "head": 14,
        "l_uarm": -45, "l_farm": -52,
        "r_uarm": 42, "r_farm": 25,
        "l_thigh": -36, "l_shin": -40,
        "r_thigh": 42, "r_shin": 24,
        "weapon_ang": 15, "hip_dy": 22,
    },
    "x_clash": {
        "torso": 22, "head": 12,
        "l_uarm": 50, "l_farm": 95,
        "r_uarm": 76, "r_farm": 92,
        "l_thigh": -42, "l_shin": -48,
        "r_thigh": 46, "r_shin": 18,
        "weapon_ang": 122, "hip_dy": 26,
    },
    "parry_high": {
        "torso": -6, "head": -2,
        "l_uarm": 65, "l_farm": 135,
        "r_uarm": 118, "r_farm": 155,
        "l_thigh": -30, "l_shin": -38,
        "r_thigh": 34, "r_shin": 22,
        "weapon_ang": 110, "hip_dy": 16,
    },
    "leap_air": {
        "torso": 38, "head": 25,
        "l_uarm": -80, "l_farm": -40,
        "r_uarm": 125, "r_farm": 150,
        "l_thigh": -45, "l_shin": -115,
        "r_thigh": 72, "r_shin": -15,
        "weapon_ang": 165, "hip_dy": 0,
    },
    "leap_vault": {
        "torso": 72, "head": 50,
        "l_uarm": -110, "l_farm": -130,
        "r_uarm": 135, "r_farm": 160,
        "l_thigh": -20, "l_shin": -105,
        "r_thigh": 88, "r_shin": 10,
        "weapon_ang": 175, "hip_dy": 0,
    },
    "brace_wave": {
        "torso": -18, "head": -8,
        "l_uarm": 68, "l_farm": 125,
        "r_uarm": 78, "r_farm": 138,
        "l_thigh": -48, "l_shin": -56,
        "r_thigh": 44, "r_shin": 30,
        "weapon_ang": 168, "hip_dy": 32,
    },
    "boss_charge": {
        "torso": -16, "head": -10,
        "l_uarm": 55, "l_farm": 95,
        "r_uarm": -130, "r_farm": -155,
        "l_thigh": -38, "l_shin": -44,
        "r_thigh": 38, "r_shin": 24,
        "weapon_ang": -155, "hip_dy": 22,
    },
    "iai_crouch": {
        "torso": 52, "head": 38,
        "l_uarm": 22, "l_farm": 75,
        "r_uarm": -25, "r_farm": 55,
        "l_thigh": -60, "l_shin": -95,
        "r_thigh": 68, "r_shin": 12,
        "weapon_ang": -115, "hip_dy": 55,
    },
    "iai_still": {
        "torso": 14, "head": 10,
        "l_uarm": -16, "l_farm": -12,
        "r_uarm": 18, "r_farm": 28,
        "l_thigh": -26, "l_shin": -30,
        "r_thigh": 28, "r_shin": 22,
        "weapon_ang": -15, "hip_dy": 14,
    },
    "kneel_hurt": {
        "torso": 35, "head": 45,
        "l_uarm": 15, "l_farm": -10,
        "r_uarm": 30, "r_farm": 10,
        "l_thigh": -18, "l_shin": -108,
        "r_thigh": 68, "r_shin": -8,
        "weapon_ang": 5, "hip_dy": 78,
    },
    "collapse_flat": {
        "torso": 88, "head": 82,
        "l_uarm": 95, "l_farm": 85,
        "r_uarm": 110, "r_farm": 100,
        "l_thigh": -84, "l_shin": -88,
        "r_thigh": -76, "r_shin": -80,
        "weapon_ang": 90, "hip_dy": 140,
    },
    # ---- Hybrid pipeline: spear/branch & bandit poses (additive; existing poses unchanged) ----
    "spear_guard": {
        "torso": 12, "head": 6,
        "l_uarm": 42, "l_farm": 78,
        "r_uarm": 8, "r_farm": 62,
        "l_thigh": -30, "l_shin": -36,
        "r_thigh": 32, "r_shin": 16,
        "weapon_ang": 80, "hip_dy": 16,
    },
    "spear_rest": {
        "torso": 2, "head": 0,
        "l_uarm": -14, "l_farm": 8,
        "r_uarm": 14, "r_farm": 26,
        "l_thigh": -12, "l_shin": -14,
        "r_thigh": 14, "r_shin": 10,
        "weapon_ang": 172, "hip_dy": 0,
    },
    "spear_coil": {
        "torso": 46, "head": 30,
        "l_uarm": 30, "l_farm": 8,
        "r_uarm": -28, "r_farm": -48,
        "l_thigh": -66, "l_shin": -100,
        "r_thigh": 62, "r_shin": 6,
        "weapon_ang": -104, "hip_dy": 62,
    },
    "spear_lunge_finish": {
        "torso": 30, "head": 16,
        "l_uarm": -62, "l_farm": -92,
        "r_uarm": 84, "r_farm": 88,
        "l_thigh": -66, "l_shin": -70,
        "r_thigh": 74, "r_shin": 4,
        "weapon_ang": 90, "hip_dy": 58,
    },
    "bandit_crouch_rush": {
        "torso": 42, "head": 26,
        "l_uarm": -48, "l_farm": -60,
        "r_uarm": 55, "r_farm": 10,
        "l_thigh": -56, "l_shin": -84,
        "r_thigh": 52, "r_shin": 8,
        "weapon_ang": 172, "hip_dy": 44,
    },
    "knockback_stumble": {
        "torso": -38, "head": -26,
        "l_uarm": -120, "l_farm": -150,
        "r_uarm": -70, "r_farm": -120,
        "l_thigh": 52, "l_shin": 20,
        "r_thigh": -46, "r_shin": -96,
        "weapon_ang": -150, "hip_dy": 22,
    },
    "knockback_airborne": {
        "torso": -58, "head": -42,
        "l_uarm": -140, "l_farm": -170,
        "r_uarm": -100, "r_farm": -150,
        "l_thigh": 78, "l_shin": 48,
        "r_thigh": 44, "r_shin": 92,
        "weapon_ang": -160, "hip_dy": 0,
    },
    "sprawled_back": {
        "torso": -66, "head": -80,
        "l_uarm": -112, "l_farm": -128,
        "r_uarm": -138, "r_farm": -104,
        "l_thigh": 68, "l_shin": 84,
        "r_thigh": 52, "r_shin": 78,
        "weapon_ang": 124, "hip_dy": 112,
    },
    "chief_overhead_chop": {
        "torso": 36, "head": 22,
        "l_uarm": -52, "l_farm": -72,
        "r_uarm": 152, "r_farm": 172,
        "l_thigh": -58, "l_shin": -86,
        "r_thigh": 56, "r_shin": 10,
        "weapon_ang": 202, "hip_dy": 36,
    },
    "shock_lean_back": {
        "torso": -30, "head": -20,
        "l_uarm": -128, "l_farm": -172,
        "r_uarm": -104, "r_farm": -160,
        "l_thigh": 34, "l_shin": 22,
        "r_thigh": -30, "r_shin": -40,
        "weapon_ang": 90, "hip_dy": 10,
    },
    "knockback_seated": {
        "torso": -50, "head": -62,
        "l_uarm": -120, "l_farm": -150,
        "r_uarm": -140, "r_farm": -125,
        "l_thigh": 80, "l_shin": 98,
        "r_thigh": 66, "r_shin": 92,
        "weapon_ang": 118, "hip_dy": 118,
    },
    # ---- Episode-1 story poses ----
    "kneel_both": {
        "torso": 10, "head": 26,
        "l_uarm": 24, "l_farm": 42,
        "r_uarm": 30, "r_farm": 48,
        "l_thigh": -16, "l_shin": -96,
        "r_thigh": -8, "r_shin": -92,
        "weapon_ang": 0, "hip_dy": 84,
    },
    "seated_master": {
        "torso": 4, "head": 2,
        "l_uarm": 42, "l_farm": 78,
        "r_uarm": 48, "r_farm": 84,
        "l_thigh": 82, "l_shin": 6,
        "r_thigh": 88, "r_shin": 10,
        "weapon_ang": 0, "hip_dy": 0,
    },
    "seated_raise": {
        "torso": -4, "head": -4,
        "l_uarm": 42, "l_farm": 78,
        "r_uarm": 128, "r_farm": 150,
        "l_thigh": 82, "l_shin": 6,
        "r_thigh": 88, "r_shin": 10,
        "weapon_ang": 0, "hip_dy": 0,
    },
    "seated_slam": {
        "torso": 16, "head": 10,
        "l_uarm": 42, "l_farm": 78,
        "r_uarm": 74, "r_farm": 72,
        "l_thigh": 82, "l_shin": 6,
        "r_thigh": 88, "r_shin": 10,
        "weapon_ang": 0, "hip_dy": 0,
    },
    "stomp_raise": {
        "torso": -6, "head": 6,
        "l_uarm": -30, "l_farm": -44,
        "r_uarm": 40, "r_farm": 70,
        "l_thigh": -14, "l_shin": -16,
        "r_thigh": 74, "r_shin": -38,
        "weapon_ang": -40, "hip_dy": 6,
    },
    "stomp_down": {
        "torso": 14, "head": 18,
        "l_uarm": -36, "l_farm": -50,
        "r_uarm": 46, "r_farm": 76,
        "l_thigh": -18, "l_shin": -20,
        "r_thigh": 52, "r_shin": 30,
        "weapon_ang": -40, "hip_dy": 14,
    },
    "walk_a": {
        "torso": 8, "head": 2,
        "l_uarm": 34, "l_farm": 52,
        "r_uarm": -30, "r_farm": -18,
        "l_thigh": 40, "l_shin": 18,
        "r_thigh": -36, "r_shin": -52,
        "weapon_ang": -60, "hip_dy": 8,
    },
    "walk_b": {
        "torso": 8, "head": 2,
        "l_uarm": -30, "l_farm": -18,
        "r_uarm": 34, "r_farm": 52,
        "l_thigh": -36, "l_shin": -52,
        "r_thigh": 40, "r_shin": 18,
        "weapon_ang": -60, "hip_dy": 8,
    },
    "carry_walk_a": {
        "torso": 10, "head": 2,
        "l_uarm": 30, "l_farm": 48,
        "r_uarm": 50, "r_farm": 84,
        "l_thigh": 40, "l_shin": 18,
        "r_thigh": -36, "r_shin": -52,
        "weapon_ang": -104, "hip_dy": 8,
    },
    "carry_walk_b": {
        "torso": 10, "head": 2,
        "l_uarm": -26, "l_farm": -14,
        "r_uarm": 50, "r_farm": 84,
        "l_thigh": -36, "l_shin": -52,
        "r_thigh": 40, "r_shin": 18,
        "weapon_ang": -104, "hip_dy": 8,
    },
    "carry_stand": {
        "torso": 6, "head": 0,
        "l_uarm": -12, "l_farm": 6,
        "r_uarm": 50, "r_farm": 84,
        "l_thigh": -12, "l_shin": -14,
        "r_thigh": 14, "r_shin": 10,
        "weapon_ang": -104, "hip_dy": 0,
    },
    "old_hunch": {
        "torso": 30, "head": 34,
        "l_uarm": 36, "l_farm": 58,
        "r_uarm": 44, "r_farm": 40,
        "l_thigh": -16, "l_shin": -20,
        "r_thigh": 18, "r_shin": 12,
        "weapon_ang": 6, "hip_dy": 20,
    },
    "laugh_back": {
        "torso": -14, "head": -22,
        "l_uarm": -34, "l_farm": -52,
        "r_uarm": 58, "r_farm": 34,
        "l_thigh": -20, "l_shin": -22,
        "r_thigh": 22, "r_shin": 16,
        "weapon_ang": -120, "hip_dy": 4,
    },
    "help_bend": {
        "torso": 38, "head": 26,
        "l_uarm": 58, "l_farm": 74,
        "r_uarm": 64, "r_farm": 80,
        "l_thigh": -22, "l_shin": -26,
        "r_thigh": 26, "r_shin": 16,
        "weapon_ang": 0, "hip_dy": 26,
    },
    "insert_bend": {
        "torso": 52, "head": 40,
        "l_uarm": 62, "l_farm": 70,
        "r_uarm": 70, "r_farm": 66,
        "l_thigh": -30, "l_shin": -38,
        "r_thigh": 34, "r_shin": 18,
        "weapon_ang": 4, "hip_dy": 40,
    },
    "branch_point": {
        "torso": 14, "head": 6,
        "l_uarm": -18, "l_farm": -8,
        "r_uarm": 52, "r_farm": 66,
        "l_thigh": -24, "l_shin": -28,
        "r_thigh": 28, "r_shin": 14,
        "weapon_ang": 18, "hip_dy": 12,
    },
}


def apply_easing(t: float, mode: str = "ease_in_out") -> float:
    t = max(0.0, min(1.0, t))
    if mode == "linear":
        return t
    if mode == "ease_in":
        return t * t * t
    if mode == "ease_out":
        return 1.0 - (1.0 - t) ** 3
    if mode == "dash":
        return 1.0 - (1.0 - t) ** 4
    if mode == "snappy":
        # Fast out with slight martial overshoot
        c1 = 1.15
        c3 = c1 + 1.0
        return 1.0 + c3 * ((t - 1.0) ** 3) + c1 * ((t - 1.0) ** 2)
    # Default ease_in_out
    return 3.0 * t * t - 2.0 * t * t * t


def interpolate_pose(pose_a: Dict[str, float], pose_b: Dict[str, float], u: float) -> Dict[str, float]:
    out = {}
    for k in pose_a:
        va = pose_a[k]
        vb = pose_b.get(k, va)
        out[k] = va + (vb - va) * u
    return out


def compute_joints(
    x: float,
    ground_y: float,
    y_air: float,
    facing: int,
    pose: Dict[str, float],
    scale: float = 1.0,
    grounded: bool = True,
    weapon_len: float = 152.0,
) -> Dict[str, Tuple[float, float]]:
    """Compute world-space joint coordinates from pose dict."""
    f = 1.0 if facing >= 0 else -1.0

    def bone_end(p, length, deg_from_down):
        rad = math.radians(deg_from_down)
        return (
            p[0] + f * math.sin(rad) * length * scale,
            p[1] + math.cos(rad) * length * scale,
        )

    # First compute relative to provisional hip at (x, 0)
    hip0 = (x, 0.0)
    # Legs
    l_knee0 = bone_end(hip0, THIGH_LEN, pose["l_thigh"])
    l_foot0 = bone_end(l_knee0, SHIN_LEN, pose["l_shin"])
    r_knee0 = bone_end(hip0, THIGH_LEN, pose["r_thigh"])
    r_foot0 = bone_end(r_knee0, SHIN_LEN, pose["r_shin"])

    # Torso goes upward: 0 deg = straight up (-Y), +deg = forward (+X)
    t_rad = math.radians(pose["torso"])
    shoulder0 = (
        hip0[0] + f * math.sin(t_rad) * TORSO_LEN * scale,
        hip0[1] - math.cos(t_rad) * TORSO_LEN * scale,
    )
    h_rad = math.radians(pose["head"])
    head_c0 = (
        shoulder0[0] + f * math.sin(h_rad) * (NECK_LEN + HEAD_RADIUS) * scale,
        shoulder0[1] - math.cos(h_rad) * (NECK_LEN + HEAD_RADIUS) * scale,
    )

    # Arms
    l_elbow0 = bone_end(shoulder0, UPPER_ARM, pose["l_uarm"])
    l_hand0 = bone_end(l_elbow0, FORE_ARM, pose["l_farm"])
    r_elbow0 = bone_end(shoulder0, UPPER_ARM, pose["r_uarm"])
    r_hand0 = bone_end(r_elbow0, FORE_ARM, pose["r_farm"])

    # Weapon attached to right hand
    w_rad = math.radians(pose["weapon_ang"])
    w_tip0 = (
        r_hand0[0] + f * math.sin(w_rad) * weapon_len * scale,
        r_hand0[1] + math.cos(w_rad) * weapon_len * scale,
    )
    w_pommel0 = (
        r_hand0[0] - f * math.sin(w_rad) * 28.0 * scale,
        r_hand0[1] - math.cos(w_rad) * 28.0 * scale,
    )

    # Shift Y so lowest body/foot point rests exactly on ground_y - y_air when grounded
    if grounded:
        lowest_y = max(l_foot0[1], r_foot0[1], hip0[1] + 8.0 * scale, head_c0[1] + HEAD_RADIUS * scale)
        shift_y = (ground_y - y_air) - lowest_y
    else:
        shift_y = (ground_y - 150.0 * scale - y_air) + pose.get("hip_dy", 0.0) * scale

    def sh(p):
        return (p[0], p[1] + shift_y)

    return {
        "hip": sh(hip0),
        "shoulder": sh(shoulder0),
        "head": sh(head_c0),
        "l_elbow": sh(l_elbow0),
        "l_hand": sh(l_hand0),
        "r_elbow": sh(r_elbow0),
        "r_hand": sh(r_hand0),
        "l_knee": sh(l_knee0),
        "l_foot": sh(l_foot0),
        "r_knee": sh(r_knee0),
        "r_foot": sh(r_foot0),
        "w_pommel": sh(w_pommel0),
        "w_tip": sh(w_tip0),
    }


def _draw_capsule(draw: ImageDraw.ImageDraw, p0, p1, width: float, color):
    """Draw a rounded-cap anti-aliased-ready line segment."""
    r = max(1.0, width * 0.5)
    draw.line([p0, p1], fill=color, width=max(1, int(round(width))))
    draw.ellipse([p0[0] - r, p0[1] - r, p0[0] + r, p0[1] + r], fill=color)
    draw.ellipse([p1[0] - r, p1[1] - r, p1[0] + r, p1[1] + r], fill=color)

def draw_stickman(
    draw: ImageDraw.ImageDraw,
    joints: Dict[str, Tuple[float, float]],
    world_to_screen,
    zoom: float,
    color: Tuple[int, int, int, int],
    weapon_color: Optional[Tuple[int, int, int, int]] = None,
    weapon_glow: Optional[Tuple[int, int, int, int]] = None,
    has_weapon: bool = True,
    headband: bool = False,
    bamboo_hat: bool = False,
    facing: int = 1,
    t: float = 0.0,
    scale: float = 1.0,
    weapon_type: str = "katana",
    headband_color: Optional[Tuple[int, int, int, int]] = None,
    crimson_sash: bool = False,
    sash_color: Tuple[int, int, int, int] = CRIMSON,
    beard: bool = False,
    topknot: bool = False,
):
    """Draw an articulated minimalist stickman (hollow circle head + clean uniform strokes).

    weapon_type: "katana" (legacy default), "branch" (ink tree branch held as spear),
    or "dadao" (broad curved bandit broadsword with ring pommel).
    crimson_sash: short crimson bandana with two stubby tails (bandit chief marker).
    """
    sw = max(2.5, STROKE_W * zoom * scale)
    pts = {k: world_to_screen(v[0], v[1]) for k, v in joints.items()}

    # Draw limbs: back leg, back arm, torso, front leg, front arm
    bones = [
        ("hip", "l_knee"), ("l_knee", "l_foot"),
        ("shoulder", "l_elbow"), ("l_elbow", "l_hand"),
        ("hip", "shoulder"),
        ("hip", "r_knee"), ("r_knee", "r_foot"),
        ("shoulder", "r_elbow"), ("r_elbow", "r_hand"),
    ]
    for a, b in bones:
        _draw_capsule(draw, pts[a], pts[b], sw, color)

    # Hollow circle head
    hx, hy = pts["head"]
    hr = HEAD_RADIUS * zoom * scale
    head_w = max(2, int(round(sw * 0.92)))
    draw.ellipse([hx - hr, hy - hr, hx + hr, hy + hr], outline=color, width=head_w)

    # Optional fluttering minimalist headband (2 ribbons behind head)
    if headband:
        f = 1.0 if facing >= 0 else -1.0
        bx = hx - f * hr * 0.88
        by = hy - hr * 0.18
        for idx, (rlen, amp, phase) in enumerate([(44, 7, 0.0), (32, 6, 1.4)]):
            r_pts = [(bx, by + idx * 3 * zoom)]
            for s in range(1, 5):
                frac = s / 4.0
                rx = bx - f * frac * rlen * zoom * scale
                ry = by + idx * 4 * zoom + math.sin(t * 9.5 + phase - frac * 3.0) * amp * zoom * frac
                r_pts.append((rx, ry))
            draw.line(r_pts, fill=headband_color if headband_color is not None else color, width=max(2, int(round(sw * 0.48))))

    # Optional short crimson bandana / scarf (bandit chief): knot + two short tails
    if crimson_sash:
        f = 1.0 if facing >= 0 else -1.0
        kx = hx - f * hr * 0.92
        ky = hy - hr * 0.12
        kr = sw * 0.62
        draw.ellipse([kx - kr, ky - kr, kx + kr, ky + kr], fill=sash_color)
        # bandana strap across the back of the head
        draw.arc([hx - hr * 1.02, hy - hr * 1.02, hx + hr * 1.02, hy + hr * 1.02],
                 start=(150 if f > 0 else -80), end=(215 if f > 0 else -15),
                 fill=sash_color, width=max(2, int(round(sw * 0.55))))
        for idx, (rlen, drop, amp, phase) in enumerate([(30, 20, 4.0, 0.0), (24, 30, 3.5, 1.7)]):
            r_pts = [(kx, ky)]
            for sidx in range(1, 5):
                frac = sidx / 4.0
                rx = kx - f * frac * rlen * zoom * scale
                ry = ky + frac * drop * zoom * scale + math.sin(t * 8.0 + phase - frac * 2.4) * amp * zoom * frac
                r_pts.append((rx, ry))
            draw.line(r_pts, fill=sash_color, width=max(2, int(round(sw * 0.62))), joint="curve")

    # Optional conical bamboo hat (斗笠)
    if bamboo_hat:
        hat_w = hr * 2.5
        hat_h = hr * 0.95
        hat_y = hy - hr * 0.65
        draw.polygon(
            [(hx - hat_w, hat_y + hat_h * 0.35), (hx, hat_y - hat_h), (hx + hat_w, hat_y + hat_h * 0.35)],
            fill=(235, 226, 200, 240),
            outline=(30, 30, 32, 255),
        )
        draw.line([(hx - hat_w, hat_y + hat_h * 0.35), (hx + hat_w, hat_y + hat_h * 0.35)], fill=(30, 30, 32, 255), width=max(2, int(round(sw * 0.45))))


    # Optional long beard (sect master) + topknot with hairpin (senior disciple)
    if beard:
        f = 1.0 if facing >= 0 else -1.0
        for i, (off, ln) in enumerate([(0.42, 1.55), (0.18, 1.85), (-0.08, 1.6)]):
            bx = hx + f * hr * off
            by = hy + hr * 0.62
            pts_b = [(bx, by),
                     (bx + f * hr * 0.16, by + hr * ln * 0.55),
                     (bx - f * hr * 0.05, by + hr * ln)]
            draw.line(pts_b, fill=(120, 124, 122, 235), width=max(2, int(round(sw * 0.42))), joint="curve")
    if topknot:
        kx, ky = hx, hy - hr * 1.08
        kr = hr * 0.34
        draw.ellipse([kx - kr, ky - kr, kx + kr, ky + kr], outline=color, width=max(2, int(round(sw * 0.7))))
        draw.line([(kx - kr * 1.7, ky - kr * 0.2), (kx + kr * 1.7, ky + kr * 0.2)],
                  fill=(150, 110, 40, 255), width=max(2, int(round(sw * 0.34))))

    # Weapon (katana with slight curved feel, guard/tsuba, optional energy edge)
    if has_weapon and weapon_color is not None and weapon_type in ("broken_spear", "wooden_spear"):
        _draw_spear(draw, pts, zoom, scale, sw, tuple(weapon_color), facing)
    elif has_weapon and weapon_color is not None and weapon_type == "branch":
        _draw_branch(draw, pts, zoom, scale, sw, tuple(weapon_color))
    elif has_weapon and weapon_color is not None and weapon_type == "dadao":
        _draw_dadao(draw, pts, zoom, scale, sw, tuple(weapon_color), weapon_glow)
    elif has_weapon and weapon_color is not None:
        wp = pts["w_pommel"]
        wh = pts["r_hand"]
        wt = pts["w_tip"]
        dx, dy = wt[0] - wh[0], wt[1] - wh[1]
        d = math.hypot(dx, dy)
        if d > 1e-3:
            ux, uy = dx / d, dy / d
            nx, ny = -uy, ux
            # Subtle katana curvature midpoint
            mid = (wh[0] + dx * 0.55 + nx * d * 0.045, wh[1] + dy * 0.55 + ny * d * 0.045)
            # Optional glow aura on Boss weapon
            if weapon_glow is not None:
                draw.line([wh, mid, wt], fill=weapon_glow, width=max(4, int(round(sw * 1.15))), joint="curve")
            # Blade
            blade_w = max(2, int(round(sw * 0.58)))
            draw.line([wh, mid, wt], fill=weapon_color, width=blade_w, joint="curve")
            # Handle
            draw.line([wp, wh], fill=(28, 28, 30, 255), width=max(2, int(round(sw * 0.62))))
            # Tsuba (crossguard)
            gx0 = wh[0] - nx * sw * 1.15
            gy0 = wh[1] - ny * sw * 1.15
            gx1 = wh[0] + nx * sw * 1.15
            gy1 = wh[1] + ny * sw * 1.15
            draw.line([(gx0, gy0), (gx1, gy1)], fill=(28, 28, 30, 255), width=max(2, int(round(sw * 0.45))))


def sample_character_state(char_cfg: dict, sim_t: float) -> Optional[dict]:
    """Evaluate a character's interpolated x, y_air, facing, pose, visible at sim_t."""
    kfs = char_cfg["keyframes"]
    if not kfs:
        return None
    if sim_t < kfs[0]["t"]:
        return None
    # Check disappear/shatter time
    shatter_t = char_cfg.get("shatter_time")
    if shatter_t is not None and sim_t >= shatter_t:
        return None

    # Find surrounding keyframes
    prev_kf = kfs[0]
    next_kf = kfs[-1]
    for i in range(len(kfs) - 1):
        if kfs[i]["t"] <= sim_t <= kfs[i + 1]["t"]:
            prev_kf = kfs[i]
            next_kf = kfs[i + 1]
            break
    else:
        if sim_t >= kfs[-1]["t"]:
            prev_kf = kfs[-1]
            next_kf = kfs[-1]

    dt = next_kf["t"] - prev_kf["t"]
    if dt <= 1e-6:
        u = 1.0
    else:
        raw_u = (sim_t - prev_kf["t"]) / dt
        u = apply_easing(raw_u, next_kf.get("ease", "ease_in_out"))

    x = prev_kf["x"] + (next_kf["x"] - prev_kf["x"]) * u
    y_air = prev_kf.get("y_air", 0.0) + (next_kf.get("y_air", 0.0) - prev_kf.get("y_air", 0.0)) * u
    # Parabolic jump arc if specified on next_kf
    arc_h = next_kf.get("jump_arc", 0.0)
    if arc_h > 0 and dt > 1e-6:
        raw_u = max(0.0, min(1.0, (sim_t - prev_kf["t"]) / dt))
        y_air += 4.0 * arc_h * raw_u * (1.0 - raw_u)

    facing = prev_kf.get("facing", 1) if u < 0.5 else next_kf.get("facing", prev_kf.get("facing", 1))
    pose_a = dict(POSE_LIBRARY[prev_kf["pose"]])
    pose_b = dict(POSE_LIBRARY[next_kf["pose"]])
    # Optional per-keyframe joint overrides: {"pose_override": {"weapon_ang": 90, ...}}
    pose_a.update(prev_kf.get("pose_override", {}))
    pose_b.update(next_kf.get("pose_override", prev_kf.get("pose_override", {})))
    pose = interpolate_pose(pose_a, pose_b, u)
    grounded = (y_air <= 1.0) and next_kf.get("grounded", True)

    return {
        "x": x,
        "y_air": y_air,
        "facing": facing,
        "pose": pose,
        "grounded": grounded,
        "has_weapon": next_kf.get("has_weapon", char_cfg.get("has_weapon", True)),
    }


def _weapon_axes(pts):
    wh = pts["r_hand"]
    wt = pts["w_tip"]
    dx, dy = wt[0] - wh[0], wt[1] - wh[1]
    d = math.hypot(dx, dy)
    if d < 1e-3:
        return None
    ux, uy = dx / d, dy / d
    return wh, wt, d, ux, uy, -uy, ux


def _draw_spear(draw, pts, zoom, scale, sw, color, facing=1):
    """Wooden spear (or broken half): straight shaft, triangular head, red tassel."""
    wh, wt, wp = pts["r_hand"], pts["w_tip"], pts["w_pommel"]
    dx, dy = wt[0] - wh[0], wt[1] - wh[1]
    d = math.hypot(dx, dy)
    if d < 1e-3:
        return
    ux, uy = dx / d, dy / d
    nx, ny = -uy, ux
    head_len = 44 * zoom * scale
    base = (wt[0] - ux * head_len, wt[1] - uy * head_len)
    draw.line([wp, base], fill=color, width=max(2, int(round(sw * 0.55))))
    draw.polygon([(base[0] + nx * sw * 0.85, base[1] + ny * sw * 0.85),
                  (base[0] - nx * sw * 0.85, base[1] - ny * sw * 0.85), wt], fill=(52, 54, 58, 255))
    for i, spread in enumerate((-0.5, 0.0, 0.5)):
        tx = base[0] - ux * 34 * zoom * scale + nx * spread * sw * 1.6
        ty = base[1] - uy * 34 * zoom * scale + ny * spread * sw * 1.6 + 16 * zoom * scale
        draw.line([base, (tx, ty)], fill=(196, 32, 44, 235), width=max(2, int(round(sw * 0.4))))

def _draw_branch(draw, pts, zoom, scale, sw, color):
    """Slender, slightly gnarled black-ink branch held like a spear, 2-3 tiny ink leaves near tip."""
    ax = _weapon_axes(pts)
    if ax is None:
        return
    wh, wt, d, ux, uy, nx, ny = ax
    butt_len = BRANCH_BUTT_LEN * zoom * scale
    total = d + butt_len
    n = 14
    line = []
    for i in range(n + 1):
        s = i / n  # 0 at butt, 1 at tip
        along = -butt_len + s * total
        # gentle gnarl: two low-amplitude bends, zero at the grip so the hand stays on the shaft
        g = math.sin(s * math.pi * 2.3 + 0.6) * 0.022 * total * math.sin(s * math.pi) ** 0.5
        if abs(along) < 1e-6:
            g = 0.0
        line.append((wh[0] + ux * along + nx * g, wh[1] + uy * along + ny * g))
    shaft_w = max(2, int(round(sw * 0.56)))
    draw.line(line, fill=color, width=shaft_w, joint="curve")
    # butt end knob
    bx, by = line[0]
    r = shaft_w * 0.62
    draw.ellipse([bx - r, by - r, bx + r, by + r], fill=color)
    # tiny side twig near the butt third
    k = 3
    px, py = line[k]
    tw = 0.075 * total
    draw.line([(px, py), (px - ux * tw * 0.55 - nx * tw * 0.8, py - uy * tw * 0.55 - ny * tw * 0.8)], fill=color, width=max(1, int(round(shaft_w * 0.6))))
    # tapered tip
    tx, ty = line[-1]
    tipx, tipy = tx + ux * 0.03 * total, ty + uy * 0.03 * total
    _draw_taper(draw, (tx, ty), (tipx, tipy), shaft_w, 1.0, color)
    # 2-3 tiny crisp ink leaves near the tip
    leaf_col = color
    for frac, side, ang_off, ln in [(0.79, 1, -55, 0.125), (0.875, -1, 60, 0.115), (0.945, 1, -38, 0.10)]:
        idx = frac * n
        i0 = int(idx)
        lx, ly = line[min(i0, n)]
        base_ang = math.degrees(math.atan2(uy, ux))
        _leaf(draw, lx, ly, base_ang + ang_off, ln * total, ln * total * 0.34, leaf_col)


def _draw_taper(draw, p0, p1, w0, w1, color):
    x0, y0 = p0
    x1, y1 = p1
    dx, dy = x1 - x0, y1 - y0
    dist = math.hypot(dx, dy)
    if dist < 1e-3:
        return
    nx, ny = -dy / dist, dx / dist
    draw.polygon([
        (x0 + nx * w0 * 0.5, y0 + ny * w0 * 0.5), (x1 + nx * w1 * 0.5, y1 + ny * w1 * 0.5),
        (x1 - nx * w1 * 0.5, y1 - ny * w1 * 0.5), (x0 - nx * w0 * 0.5, y0 - ny * w0 * 0.5),
    ], fill=color)


def _leaf(draw, x, y, angle_deg, length, width, color):
    ang = math.radians(angle_deg)
    ca, sa = math.cos(ang), math.sin(ang)
    nx, ny = -sa, ca
    p1 = (x + ca * length * 0.4 + nx * width * 0.5, y + sa * length * 0.4 + ny * width * 0.5)
    p2 = (x + ca * length, y + sa * length)
    p3 = (x + ca * length * 0.4 - nx * width * 0.5, y + sa * length * 0.4 - ny * width * 0.5)
    draw.polygon([(x, y), p1, p2, p3], fill=color)


def _draw_dadao(draw, pts, zoom, scale, sw, color, glow=None):
    """Broad, curved Chinese bandit broadsword (da dao) with a ring pommel."""
    ax = _weapon_axes(pts)
    if ax is None:
        return
    wh, wt, d, ux, uy, nx, ny = ax
    # Choose the normal side so the blade belly curves consistently (screen-up side preferred)
    if ny > 0 or (abs(ny) < 1e-6 and nx < 0):
        nx, ny = -nx, -ny
    handle_len = 44.0 * zoom * scale
    steps = 14
    curve = 0.14
    spine, edge = [], []
    for i in range(steps + 1):
        s = i / steps
        along = s * d
        bend = curve * d * (s ** 1.7)
        cx, cy = wh[0] + ux * along + nx * bend, wh[1] + uy * along + ny * bend
        w_spine = sw * (0.30 + 0.10 * s)            # spine side (convex back)
        w_edge = sw * (0.45 + 1.75 * s ** 1.2)      # cutting edge side, widens to the tip
        spine.append((cx + nx * w_spine, cy + ny * w_spine))
        edge.append((cx - nx * w_edge, cy - ny * w_edge))
    # clipped angled tip: extend spine side forward, cut back to edge
    tip_base_x = wt[0] + nx * curve * d
    tip_base_y = wt[1] + ny * curve * d
    tip_spine = (tip_base_x + ux * d * 0.10 + nx * sw * 0.27, tip_base_y + uy * d * 0.10 + ny * sw * 0.27)
    tip_edge = (tip_base_x - ux * d * 0.02 - nx * sw * 2.2, tip_base_y - uy * d * 0.02 - ny * sw * 2.2)
    poly = spine + [tip_spine, tip_edge] + edge[::-1]
    if glow is not None:
        draw.line([wh, wt], fill=glow, width=max(4, int(round(sw * 1.8))))
    draw.polygon(poly, fill=color)
    # guard between handle and blade
    gw = sw * 1.05
    draw.line([(wh[0] - nx * gw - ux * sw * 0.2, wh[1] - ny * gw - uy * sw * 0.2),
               (wh[0] + nx * gw - ux * sw * 0.2, wh[1] + ny * gw - uy * sw * 0.2)],
              fill=color, width=max(2, int(round(sw * 0.5))))
    # long handle backward from the hand
    hx2, hy2 = wh[0] - ux * handle_len, wh[1] - uy * handle_len
    draw.line([(wh[0], wh[1]), (hx2, hy2)], fill=color, width=max(2, int(round(sw * 0.62))))
    # ring pommel
    rr = sw * 0.85
    rx, ry = hx2 - ux * rr * 0.95, hy2 - uy * rr * 0.95
    draw.ellipse([rx - rr, ry - rr, rx + rr, ry + rr], outline=color, width=max(2, int(round(sw * 0.38))))
