#!/usr/bin/env python3
"""
moderngl_limitbreaker_v2_6.py — Limit-Breaker v2.6 EEVEE-Parity ModernGL Master Renderer
Closes all major animation, pivot, lighting, alpha, framing, FX & color-grade gaps vs Blender v8:
  1. Exact Joint Keys ("Torso"/"Head"/"Right Arm"/...) + Real Shoulder/Hip/Neck Pivots from rig_meta["joints"]
  2. Moving Per-Character HERO_RIMS & HERO_KEYS (12-light PBR shader matching blender_render_v8.py L670-729)
  3. Exact Blender shift_x/shift_y Projection Offset + 3D World Sky Dome (tilts with camera pitch/roll)
  4. Alpha Cutout Discard (kills stray black cubes) + Linear sRGB baseColorFactor + MetallicRoughness Maps
  5. Monitor Emissive Clamp (stops PC screen washout) + Inverse-Transpose Normal Matrix
  6. Scene-Lit sv5 Face Quad (eyes dim naturally in dark scenes) + Soft Grounding Foot Contact Shadows
  7. Exact Blender Standard Piecewise sRGB + Exposure/Sat/Contrast/Lift Grade + 16-tap Soft Sun PCF
  8. Procedural Upward-Facing Roblox Studs + Camera-Facing Billboard Weather + Actor Cut Guard
  9. Full static_props (kind/rot) + Eye Glint Star / Bug Kit FX + Sinkers
"""
import argparse
import json
import struct
import math
import os
import queue
import random
import subprocess
import threading
import sys
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import moderngl
import numpy as np
from PIL import Image, ImageDraw

try:
    import trimesh
except Exception:
    trimesh = None


# v5.6: Direct FFmpeg / NVENC Segment Pipe (async writer + GPU vflip + Rec.709 faststart)
class _AsyncPipeWriter:
    """Bounded-queue background writer to keep GPU rendering decoupled from FFmpeg stdin I/O."""

    def __init__(self, proc, max_queue=4):
        self._proc = proc
        self._q = queue.Queue(maxsize=max(1, int(max_queue)))
        self._err = None
        self._closed = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        try:
            while True:
                item = self._q.get()
                if item is None:
                    break
                self._proc.stdin.write(item)
        except Exception as exc:
            self._err = exc

    def write(self, data):
        if self._err is not None:
            raise self._err
        if self._closed:
            raise RuntimeError("_AsyncPipeWriter is already closed")
        while True:
            if self._err is not None:
                raise self._err
            try:
                self._q.put(data, timeout=0.25)
                return
            except queue.Full:
                continue

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            self._q.put(None, timeout=10.0)
        except Exception:
            pass
        self._thread.join()
        err_bytes = b""
        try:
            if self._proc.stdin is not None and not self._proc.stdin.closed:
                self._proc.stdin.close()
        except Exception as exc:
            if self._err is None:
                self._err = exc
        try:
            if self._proc.stderr is not None:
                err_bytes = self._proc.stderr.read() or b""
        except Exception:
            pass
        rc = self._proc.wait()
        if self._err is not None:
            msg = err_bytes.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"FFmpeg pipe writer error: {self._err}" + (f" | stderr={msg}" if msg else "")) from self._err
        if rc != 0:
            msg = err_bytes.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"FFmpeg exited with code {rc}" + (f" | stderr={msg}" if msg else ""))


def _build_ffmpeg_pipe_cmd(out_path, width, height, fps, vo_wav=None, gpu_vflip=True):
    """Build FFmpeg rawvideo->MP4 command with h264_nvenc auto-probe, Rec.709 tags, and faststart."""
    req_codec = os.environ.get("AXLGL_CODEC", "auto").strip().lower()
    nvenc_cq = os.environ.get("AXLGL_NVENC_CQ", "14").strip()
    nvenc_preset = os.environ.get("AXLGL_NVENC_PRESET", "p4").strip()
    x264_crf = os.environ.get("AXLGL_X264_CRF", "12").strip()
    x264_preset = os.environ.get("AXLGL_X264_PRESET", "veryfast").strip()

    nvenc_args = ["-preset", nvenc_preset, "-rc", "vbr", "-cq", nvenc_cq, "-b:v", "0", "-pix_fmt", "yuv420p"]
    x264_args = ["-preset", x264_preset, "-crf", x264_crf, "-pix_fmt", "yuv420p"]

    if req_codec in ("h264_nvenc", "nvenc"):
        codec = "h264_nvenc"
    elif req_codec in ("libx264", "x264", "cpu"):
        codec = "libx264"
    else:
        _probe = subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-f", "lavfi", "-i", "color=c=black:s=256x256:d=0.1",
                "-c:v", "h264_nvenc", *nvenc_args,
                "-f", "null", "-",
            ],
            capture_output=True,
        )
        if _probe.returncode == 0:
            codec = "h264_nvenc"
        else:
            _p_lines = (_probe.stderr or b"").decode("utf-8", errors="replace").strip().splitlines()
            _p_msg = _p_lines[-1] if _p_lines else "unknown error"
            print(f"[PIPE v5.6] h264_nvenc probe failed (rc={_probe.returncode}): {_p_msg} -> falling back to libx264")
            codec = "libx264"

    ff_cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{width}x{height}", "-pix_fmt", "rgb24", "-r", str(fps), "-i", "-",
    ]
    if vo_wav and os.path.isfile(vo_wav):
        ff_cmd += ["-i", vo_wav, "-c:a", "aac", "-b:a", "192k", "-shortest"]
    if not gpu_vflip:
        ff_cmd += ["-vf", "vflip"]
    ff_cmd += [
        "-c:v", codec,
        *(nvenc_args if codec == "h264_nvenc" else x264_args),
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-movflags", "+faststart",
        out_path,
    ]
    return ff_cmd, codec


FALLBACK_LOOKS = {
    "daylight": {
        "sky_top": (0.28, 0.56, 0.94), "sky_bot": (0.72, 0.86, 0.98),
        "sun_dir": (0.45, 0.55, 0.70), "sun_col": (1.00, 0.96, 0.88), "sun_int": 1.05,
        "amb_col": (0.26, 0.30, 0.42), "haze_col": (0.70, 0.82, 0.95),
        "bloom": 0.16, "exposure": 0.0, "sat": 1.08, "contrast": 0.04, "lift": (0.0, 0.0, 0.0),
    },
    "pink_sunset": {
        "sky_top": (0.34, 0.14, 0.42), "sky_bot": (0.95, 0.42, 0.36),
        "sun_dir": (-0.55, 0.50, 0.40), "sun_col": (1.00, 0.66, 0.48), "sun_int": 1.10,
        "amb_col": (0.26, 0.15, 0.24), "haze_col": (0.64, 0.28, 0.40),
        "bloom": 0.26, "exposure": 0.05, "sat": 1.14, "contrast": 0.06, "lift": (0.015, 0.005, 0.01),
    },
    "warm_studio": {
        "sky_top": (0.14, 0.09, 0.06), "sky_bot": (0.36, 0.24, 0.15),
        "sun_dir": (0.35, 0.65, 0.65), "sun_col": (1.00, 0.78, 0.52), "sun_int": 0.85,
        "amb_col": (0.22, 0.17, 0.12), "haze_col": (0.26, 0.18, 0.13),
        "bloom": 0.18, "exposure": 0.0, "sat": 1.08, "contrast": 0.05, "lift": (0.008, 0.004, 0.0),
    },
    "midnight": {
        "sky_top": (0.02, 0.03, 0.12), "sky_bot": (0.08, 0.10, 0.26),
        "sun_dir": (-0.35, 0.50, 0.75), "sun_col": (0.50, 0.64, 1.00), "sun_int": 0.42,
        "amb_col": (0.08, 0.09, 0.22), "haze_col": (0.06, 0.08, 0.20),
        "bloom": 0.24, "exposure": 0.0, "sat": 1.10, "contrast": 0.06, "lift": (0.0, 0.004, 0.015),
    },
    "blue_bedroom": {
        "sky_top": (0.03, 0.05, 0.18), "sky_bot": (0.09, 0.12, 0.30),
        "sun_dir": (0.50, 0.50, 0.65), "sun_col": (0.56, 0.68, 1.00), "sun_int": 0.30,
        "amb_col": (0.08, 0.09, 0.22), "haze_col": (0.08, 0.10, 0.24),
        "bloom": 0.22, "exposure": 0.0, "sat": 1.10, "contrast": 0.06, "lift": (0.0, 0.005, 0.018),
    },
}

# Exact Saitama Cinema 3-Point Rig presets from blender_render_v8.py L670-691
RIM_PRESETS = {
    "daylight":     ("#fff4dc", 180.0),
    "day":          ("#fff4dc", 180.0),
    "warm_studio":  ("#ffbe70", 290.0),
    "pink_sunset":  ("#ff7eb6", 360.0),
    "dusk":         ("#ff9860", 330.0),
    "midnight":     ("#7cc4ff", 540.0),
    "night":        ("#7cc0ff", 390.0),
    "blue_bedroom": ("#66c2ff", 370.0),
    "lamp_night":   ("#ffb866", 320.0),
}
KEY_PRESETS = {
    "daylight":     ("#fffaf2", 95.0),
    "day":          ("#fffaf2", 95.0),
    "warm_studio":  ("#ffe4c4", 145.0),
    "pink_sunset":  ("#ffd4e0", 140.0),
    "dusk":         ("#ffd6bc", 130.0),
    "midnight":     ("#dce8ff", 220.0),
    "night":        ("#d4e4ff", 120.0),
    "blue_bedroom": ("#d8ecff", 190.0),
    "lamp_night":   ("#ffe0b8", 130.0),
}

WEATHER_PRESETS = {
    "rain":      dict(count=64, size=(0.03, 0.03, 0.75),  speed=24.0, color=(0.72, 0.86, 1.00), alpha=0.32, sway=0.0),
    "snow":      dict(count=56, size=(0.10, 0.10, 0.10),  speed=3.2,  color=(0.95, 0.97, 1.00), alpha=0.45, sway=1.1),
    "petals":    dict(count=36, size=(0.12, 0.08, 0.03),  speed=1.8,  color=(1.00, 0.68, 0.80), alpha=0.48, sway=1.6),
    "fireflies": dict(count=28, size=(0.08, 0.08, 0.08),  speed=-0.35, color=(1.00, 0.86, 0.46), alpha=0.50, sway=1.2),
    "motes":     dict(count=22, size=(0.05, 0.05, 0.05),  speed=-0.20, color=(1.00, 0.92, 0.76), alpha=0.22, sway=0.6),
}

INDOOR_SET_KEYS = ("room", "bedroom", "studio", "hall", "kitchen", "office", "cafe", "interior", "class", "shop", "den")
DARK_LOOK_KEYS = ("midnight", "blue_bedroom", "night", "hall_night", "pc_den")
TWILIGHT_LOOK_KEYS = ("pink_sunset", "dusk", "sunset", "balcony")

def load_eevee_calib(calib_path=None, calib_dict=None):
    """Load optional EEVEE auto-calibration profile (CLI --calib, AXLGL_CALIB, or sidecar axlgl_eevee_calib.json)."""
    if isinstance(calib_dict, dict):
        return calib_dict
    cands = []
    if calib_path:
        cands.append(calib_path)
    env_p = os.environ.get("AXLGL_CALIB", "").strip()
    if env_p:
        cands.append(env_p)
    cands.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "axlgl_eevee_calib.json"))
    for p in cands:
        if p and os.path.isfile(p):
            try:
                return json.loads(Path(p).read_text(encoding="utf-8"))
            except Exception:
                pass
    return {}

def _get_calib_params(calib, look_key, set_name):
    if not isinstance(calib, dict):
        return {}
    out = dict(calib.get("global", {}))
    looks_map = calib.get("looks", {})
    sets_map = calib.get("sets", {})
    if look_key and look_key in looks_map:
        out.update(looks_map[look_key])
    if set_name and set_name in sets_map:
        out.update(sets_map[set_name])
    pair_key = f"{set_name}:{look_key}" if (set_name and look_key) else ""
    if pair_key and pair_key in sets_map:
        out.update(sets_map[pair_key])
    return out
ACCESSORY_KEYS = ("accessory", "hair", "hat", "beanie", "headphone", "glass", "chain", "neck", "ear", "hood", "cap", "mask", "scarf")

RIG_SOCKETS = {
    "socket_hand_R":         ("Right Arm", (-0.12, 0.08, -1.02), (-84.0, 0.0, 12.0)),
    "socket_hand_L":         ("Left Arm",  ( 0.12, 0.08, -1.02), (-84.0, 0.0, -12.0)),
    "socket_two_hand":       ("Torso",     ( 0.00, 0.55,  0.05), (  0.0, 0.0,  0.0)),
    "socket_chest_diagonal": ("Torso",     ( 0.00, 0.00, -0.05), (  0.0, 25.0, 0.0)),
    "socket_head":           ("Head",      ( 0.00, 0.00,  0.00), (  0.0, 0.0,  0.0)),
    "surface":               (None,        ( 0.00, 0.00,  0.00), (  0.0, 0.0,  0.0)),
}

# Real R6 joint pivot locations (neck, shoulders, hips, torso center)
DEFAULT_R6_PIVOTS = {
    "Torso":     (0.0, 0.0, 3.0),
    "Head":      (0.0, 0.0, 4.0),
    "Right Arm": (1.5, 0.0, 3.5),
    "Left Arm":  (-1.5, 0.0, 3.5),
    "Right Leg": (0.5, 0.0, 2.0),
    "Left Leg":  (-0.5, 0.0, 2.0),
}

JOINT_ALIASES = {
    "Torso":     ("Torso", "torso"),
    "Head":      ("Head", "head"),
    "Right Arm": ("Right Arm", "rarm", "right_arm"),
    "Left Arm":  ("Left Arm", "larm", "left_arm"),
    "Right Leg": ("Right Leg", "rleg", "right_leg"),
    "Left Leg":  ("Left Leg", "lleg", "left_leg"),
}

SKIN_SRGB_255 = (236, 178, 138)
SKIN_LIN = ((236 / 255.0) ** 2.2, (178 / 255.0) ** 2.2, (138 / 255.0) ** 2.2)


def _srgb_to_lin(rgb):
    return tuple(max(0.0, float(c)) ** 2.2 for c in rgb[:3])


def _hex_to_srgb(h, default=(0.8, 0.8, 0.8)):
    if isinstance(h, (list, tuple)) and len(h) >= 3:
        return tuple(float(x) for x in h[:3])
    if isinstance(h, str) and h.startswith("#") and len(h) in (7, 9):
        return (int(h[1:3], 16) / 255.0, int(h[3:5], 16) / 255.0, int(h[5:7], 16) / 255.0)
    return default


def _lookup_joint(d, pname, default):
    for k in JOINT_ALIASES.get(pname, (pname,)):
        if k in d:
            return d[k]
    return default


def extract_joint_pivots(meta):
    """Extract REAL shoulder/hip/neck/torso joint pivots from rig_meta['joints'] (falling back to part_rest_pos)."""
    pivs = {}
    jdict = (meta or {}).get("joints") or {}
    rdict = (meta or {}).get("part_rest_pos") or {}
    for pname, fallback in DEFAULT_R6_PIVOTS.items():
        val = None
        for k in JOINT_ALIASES.get(pname, (pname,)):
            if k in jdict and isinstance(jdict[k], dict) and jdict[k].get("loc"):
                val = jdict[k]["loc"]
                break
        if val is None and pname in rdict:
            val = rdict[pname]
        pivs[pname] = [float(v) for v in (val if val is not None else fallback)[:3]]
    return pivs


def compute_bone_transforms(root_m, joints, joint_order, pivot_map):
    """Exact Blender bone hierarchy using real joint keys & shoulder/hip/neck pivots!"""
    rp = {k: np.array(pivot_map.get(k) or DEFAULT_R6_PIVOTS[k], dtype="f4") for k in DEFAULT_R6_PIVOTS}
    p_tor = rp["Torso"]
    p_head = rp["Head"] - p_tor
    p_rarm = rp["Right Arm"] - p_tor
    p_larm = rp["Left Arm"] - p_tor
    p_rleg = rp["Right Leg"]
    p_lleg = rp["Left Leg"]

    e_tor  = _lookup_joint(joints, "Torso", [0.0, 0.0, 0.0])
    e_head = _lookup_joint(joints, "Head", [0.0, 0.0, 0.0])
    e_rarm = _lookup_joint(joints, "Right Arm", [0.0, 0.0, 0.0])
    e_larm = _lookup_joint(joints, "Left Arm", [0.0, 0.0, 0.0])
    e_rleg = _lookup_joint(joints, "Right Leg", [0.0, 0.0, 0.0])
    e_lleg = _lookup_joint(joints, "Left Leg", [0.0, 0.0, 0.0])

    o_tor  = _lookup_joint(joint_order, "Torso", "XYZ")
    o_head = _lookup_joint(joint_order, "Head", "XYZ")
    o_rarm = _lookup_joint(joint_order, "Right Arm", "XZY")
    o_larm = _lookup_joint(joint_order, "Left Arm", "XZY")
    o_rleg = _lookup_joint(joint_order, "Right Leg", "XZY")
    o_lleg = _lookup_joint(joint_order, "Left Leg", "XZY")

    tor_m  = root_m @ mat4_translate(*p_tor.tolist())  @ mat4_euler(*e_tor,  o_tor)
    head_m = tor_m  @ mat4_translate(*p_head.tolist()) @ mat4_euler(*e_head, o_head)
    rarm_m = tor_m  @ mat4_translate(*p_rarm.tolist()) @ mat4_euler(*e_rarm, o_rarm)
    larm_m = tor_m  @ mat4_translate(*p_larm.tolist()) @ mat4_euler(*e_larm, o_larm)
    rleg_m = root_m @ mat4_translate(*p_rleg.tolist()) @ mat4_euler(*e_rleg, o_rleg)
    lleg_m = root_m @ mat4_translate(*p_lleg.tolist()) @ mat4_euler(*e_lleg, o_lleg)
    return {"Torso": tor_m, "Head": head_m, "Right Arm": rarm_m, "Left Arm": larm_m, "Right Leg": rleg_m, "Left Leg": lleg_m}


def create_context():
    """Cross-platform ModernGL standalone context (Windows WGL, macOS CGL, Linux/Colab EGL -> GLX)."""
    if sys.platform in ("win32", "darwin"):
        return moderngl.create_standalone_context()
    try:
        return moderngl.create_standalone_context(backend="egl")
    except Exception:
        return moderngl.create_standalone_context()


def _validate_sh_l2(arr):
    if not isinstance(arr, list) or len(arr) != 9:
        return False
    for row in arr:
        if not isinstance(row, (list, tuple)) or len(row) < 3:
            return False
        for c in row[:3]:
            if not isinstance(c, (int, float)) or not math.isfinite(float(c)):
                return False
    l0 = arr[0]
    dc_lum = (0.2126 * float(l0[0]) + 0.7152 * float(l0[1]) + 0.0722 * float(l0[2])) * 0.28209479
    return dc_lum > 1e-5


def resolve_look_and_lights(set_name, look_name, glb_cache_dir, engine_dir=".", calib=None):
    base = dict(FALLBACK_LOOKS.get(look_name, FALLBACK_LOOKS["daylight"]))
    for k in ("sky_top", "sky_bot", "sun_col", "amb_col", "haze_col"):
        base[k] = _srgb_to_lin(base[k])
    point_lights = []
    is_indoor = any(k in (set_name or "").lower() for k in INDOOR_SET_KEYS)
    _lk_low = (look_name or "").strip().lower()
    _is_explicit_warm = any(k in _lk_low for k in ("warm", "studio", "daylight", "golden", "sunset"))
    is_dark = (not _is_explicit_warm) and any(k in _lk_low or k in (set_name or "").lower() for k in DARK_LOOK_KEYS)
    is_twilight = (not is_dark) and any(k in _lk_low or k in (set_name or "").lower() for k in TWILIGHT_LOOK_KEYS)
    resolved_look_key = look_name or "daylight"

    base["sh_l2"] = None
    base["sh_source"] = None
    _lj_loaded = None
    lj_path = os.path.join(glb_cache_dir, "sets", f"{set_name}_lights.json")
    if os.path.isfile(lj_path):
        try:
            lj = json.loads(Path(lj_path).read_text(encoding="utf-8"))
            _lj_loaded = lj
            has_sun = False
            for lt in lj.get("lights", []):
                ltype = str(lt.get("type", "")).upper()
                col_lin = tuple(float(c) for c in lt.get("color", [1.0, 1.0, 1.0])[:3])
                energy = float(lt.get("energy", 1.0))
                if ltype == "SUN" and not has_sun:
                    has_sun = True
                    d = np.array(lt.get("dir", [0.4, 0.5, 0.7]), dtype="f4")
                    if np.linalg.norm(d) > 1e-4:
                        base["sun_dir"] = tuple((-d / np.linalg.norm(d)).tolist())
                    base["sun_col"] = col_lin
                    base["sun_int"] = max(0.04, min(2.2, energy * (0.24 if is_dark else (0.20 if is_twilight else 0.42))))
                elif ltype in ("POINT", "AREA", "SPOT"):
                    pos = tuple(float(v) for v in lt.get("pos", [0.0, 0.0, 4.0])[:3])
                    # Scale point lights relative to whether an active daylight SUN is present
                    # (Open-top sets like charity_shop in daylight are lit by SUN + cool sky, with point lights as warm fill)
                    # v2.8.0: Top 4 point lights cast real 360-deg omni shadows -> restore true physical energy
                    scale = 0.025 if (has_sun and not is_dark) else (0.048 if ltype == "AREA" else 0.056)
                    if is_dark:
                        scale *= 0.72
                    # Preserve cool sky-fill lamps (like glow.004) at full physical energy
                    if (not is_dark) and col_lin[2] > col_lin[0] * 1.25:
                        scale = 0.105
                    point_lights.append((pos, col_lin, max(0.10, min(28.0, energy * scale))))
            if is_indoor and point_lights and (not has_sun or is_dark):
                # Only crush sun when no sun exists or look is dark/night (preserve real sun + sun shadows on daylight sets!)
                base["sun_int"] = 0.12
            indoor_bg = None
            if "world_bg" in lj and "world_strength" in lj:
                wb = lj["world_bg"]
                if is_indoor and point_lights:
                    # v2.8.7: Exact EEVEE warm-mahogany/peach-skin tone match (removes cool-grey wash on shelves & hair)
                    ws = 0.065 if is_dark else 0.175
                    base["amb_col"] = (
                        max(0.016, min(0.32, float(wb[0]) * ws * 0.94)),
                        max(0.018, min(0.34, float(wb[1]) * ws * 0.88)),
                        max(0.022, min(0.44, float(wb[2]) * ws * 1.06)),
                    )
                    indoor_bg = tuple(max(0.008, min(0.08, float(wb[i]) * 0.08)) for i in range(3))
                else:
                    ws = max(0.03, min(0.75, float(lj["world_strength"]) * (0.26 if is_dark else (0.24 if is_twilight else 0.62))))
                    base["amb_col"] = tuple(max(0.018, float(wb[i]) * ws) for i in range(3))
                    if is_indoor:
                        indoor_bg = tuple(max(0.008, min(0.14, float(wb[i]) * max(0.18, float(lj["world_strength"]) * 0.35))) for i in range(3))
            lk = lj.get("look") or {}
            explicit_lk = (look_name or "").strip().lower()
            has_explicit_look = explicit_lk in FALLBACK_LOOKS
            if (not has_explicit_look) and lk.get("name"):
                resolved_look_key = str(lk["name"])
            if not has_explicit_look:
                if "sky_top" in lk: base["sky_top"] = _srgb_to_lin(_hex_to_srgb(lk["sky_top"]))
                if "sky_bot" in lk or "sky_horizon" in lk:
                    base["sky_bot"] = _srgb_to_lin(_hex_to_srgb(lk.get("sky_bot", lk.get("sky_horizon"))))
            elif is_dark and explicit_lk in ("blue_bedroom", "midnight", "night", "dark", "rain"):
                # v4.7: Only cool-tint room lamps when bake.json explicitly requests blue/midnight/dark (never warm_studio!)
                cool_t = (0.42, 0.56, 1.25)
                point_lights = [
                    (p, (col[0] * cool_t[0], col[1] * cool_t[1], min(1.0, col[2] * cool_t[2])), max(0.04, pw * 0.48))
                    for (p, col, pw) in point_lights
                ]
                base["amb_col"] = _srgb_to_lin(FALLBACK_LOOKS[explicit_lk]["amb_col"])
                indoor_bg = tuple(c * 0.35 for c in base["amb_col"])
            elif is_twilight:
                # v4.2: Preserve EEVEE cool purple-violet twilight bounce on neon_balcony
                violet_amb = _srgb_to_lin((0.26, 0.13, 0.40))
                base["amb_col"] = tuple(base["amb_col"][i] * 0.20 + violet_amb[i] * 0.80 for i in range(3))
                base["sun_col"] = tuple(base["sun_col"][i] * 0.50 + _srgb_to_lin((0.96, 0.66, 0.84))[i] * 0.50 for i in range(3))
            if is_indoor:
                # Apply indoor world_bg AFTER look sky overrides so outdoor daylight sky never bleeds through indoor gaps
                bg_use = indoor_bg if indoor_bg is not None else (0.014, 0.022, 0.028)
                if "den" in (set_name or "").lower():
                    # v4.9: Dark charcoal-teal sky backdrop + disciplined dark-slate indoor ambient (keeps back wall ~0.13 sRGB like EEVEE)
                    teal_bg = (0.0025, 0.0042, 0.0048)
                    bg_use = teal_bg
                    den_amb = (0.026, 0.030, 0.036)
                    base["amb_col"] = tuple(base["amb_col"][i] * 0.12 + den_amb[i] * 0.88 for i in range(3))
                base["sky_top"] = tuple(c * 0.78 for c in bg_use)
                base["sky_bot"] = bg_use
            if "haze_color" in lk: base["haze_col"] = _srgb_to_lin(_hex_to_srgb(lk["haze_color"]))
            if is_twilight:
                # v4.2: Apply violet twilight haze AFTER lk["haze_color"] so balcony floor/fog never washes warm brown
                base["haze_col"] = _srgb_to_lin((0.30, 0.13, 0.38))
            if "bloom" in lk: base["bloom"] = max(0.08, min(0.36, float(lk["bloom"])))
            if "exposure" in lk: base["exposure"] = float(lk["exposure"])
            if "sat" in lk: base["sat"] = float(lk["sat"])
            if "contrast" in lk: base["contrast"] = float(lk["contrast"])
            if "lift" in lk and isinstance(lk["lift"], (list, tuple)) and len(lk["lift"]) >= 3:
                base["lift"] = tuple(float(v) for v in lk["lift"][:3])
        except Exception:
            pass
    elif is_indoor:
        base["sun_int"] = 0.14 if is_dark else 0.35
        base["amb_col"] = tuple(c * (0.45 if is_dark else 0.65) for c in base["amb_col"])

    if is_dark:
        base["amb_col"] = (
            min(base["amb_col"][0], 0.028),
            min(base["amb_col"][1], 0.026),
            max(0.045, min(base["amb_col"][2], 0.085)),
        )
    elif is_twilight:
        base["amb_col"] = tuple(c * 0.62 for c in base["amb_col"])

    base["look_key"] = resolved_look_key
    if _lj_loaded is not None:
        _probes = _lj_loaded.get("sh_probes") or {}
        _sh_cands = [
            (resolved_look_key, _probes.get(resolved_look_key)),
            (str(look_name or ""), _probes.get(str(look_name or ""))),
            ("default", _lj_loaded.get("sh_l2")),
        ]
        for _sk, _sc in _sh_cands:
            if _validate_sh_l2(_sc):
                base["sh_l2"] = [[float(c) for c in row[:3]] for row in _sc]
                base["sh_source"] = _sk
                break
    cp = _get_calib_params(calib, resolved_look_key, set_name)
    if cp:
        base["sun_int"] = max(0.01, base["sun_int"] * float(cp.get("sun_mult", 1.0)))
        am = float(cp.get("amb_mult", 1.0))
        tr = float(cp.get("amb_r", 1.0))
        tg = float(cp.get("amb_g", 1.0))
        tb = float(cp.get("amb_b", 1.0))
        tint = (tr, tg, tb)
        base["amb_col"] = tuple(max(0.003, base["amb_col"][i] * am * tint[i]) for i in range(3))
        base["haze_col"] = tuple(max(0.003, base["haze_col"][i] * tint[i]) for i in range(3))
        if not is_indoor:
            base["sun_col"] = tuple(max(0.02, min(1.5, base["sun_col"][i] * (0.45 + 0.55 * tint[i]))) for i in range(3))
        pm = float(cp.get("pt_mult", 1.0))
        if abs(pm - 1.0) > 1e-4:
            point_lights = [(p, col, max(0.02, pw * pm)) for (p, col, pw) in point_lights]
    if is_indoor and "den" in (set_name or "").lower():
        # v4.8: Kill outdoor sun bleed + keep dark haze_col without crushing real EEVEE world_bg ambient
        base["sun_int"] = min(float(base.get("sun_int", 0.04)), 0.04)
        base["haze_col"] = (0.0025, 0.0042, 0.0048)
    point_lights.sort(key=lambda x: x[2], reverse=True)
    return base, point_lights[:8], is_indoor


def resolve_weather(weather_mode, set_name, look_name, is_indoor):
    w = (weather_mode or "auto").strip().lower()
    if w in ("off", "none", "0", "false"):
        return None
    if w in WEATHER_PRESETS:
        return w
    if is_indoor:
        return None
    lk = (look_name or "").lower()
    if "night" in lk or "midnight" in lk: return "fireflies"
    if "sunset" in lk or "pink" in lk: return "petals"
    if "winter" in lk or "snow" in lk: return "snow"
    if "rain" in lk or "storm" in lk: return "rain"
    return "motes"


# ---- Math Helpers ----
def mat4_identity(): return np.eye(4, dtype="f4")
def mat4_translate(x, y, z):
    m = np.eye(4, dtype="f4"); m[0, 3], m[1, 3], m[2, 3] = x, y, z; return m
def mat4_scale(x, y, z):
    m = np.eye(4, dtype="f4"); m[0, 0], m[1, 1], m[2, 2] = x, y, z; return m
def mat4_rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1,0,0,0],[0,c,-s,0],[0,s,c,0],[0,0,0,1]], dtype="f4")
def mat4_rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c,0,s,0],[0,1,0,0],[-s,0,c,0],[0,0,0,1]], dtype="f4")
def mat4_rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c,-s,0,0],[s,c,0,0],[0,0,1,0],[0,0,0,1]], dtype="f4")
def mat4_euler(rx, ry, rz, order="XYZ"):
    mats = {"X": mat4_rot_x(rx), "Y": mat4_rot_y(ry), "Z": mat4_rot_z(rz)}
    m = mat4_identity()
    for axis in reversed(order):
        m = m @ mats[axis]
    return m
def mat4_perspective(fov_y_deg, aspect, near=0.1, far=5000.0, sx=0.0, sy=0.0):
    """Exact Blender camera projection: shift_y < 0 lifts subject upward cleanly above captions."""
    f = 1.0 / math.tan(math.radians(fov_y_deg) * 0.5)
    m = np.zeros((4, 4), dtype="f4")
    m[0, 0] = f / aspect; m[1, 1] = f
    # Blender AUTO sensor_fit on 9:16 portrait scales shift by largest dim (height):
    # shift_y in NDC = -2.0 * sy, shift_x in NDC = -2.0 * sx / aspect
    m[0, 2] = 2.0 * sx / max(aspect, 1e-4)
    m[1, 2] = 2.0 * sy
    m[2, 2] = (far + near) / (near - far); m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m
def mat4_ortho(l, r, b, t, n, f):
    m = np.eye(4, dtype="f4")
    m[0, 0] = 2.0 / (r - l); m[1, 1] = 2.0 / (t - b); m[2, 2] = -2.0 / (f - n)
    m[0, 3] = -(r + l) / (r - l); m[1, 3] = -(t + b) / (t - b); m[2, 3] = -(f + n) / (f - n)
    return m
def mat4_look_at(eye, target, roll_deg=0.0):
    eye = np.asarray(eye, dtype="f4"); target = np.asarray(target, dtype="f4")
    fwd = target - eye; fwd = fwd / max(1e-6, np.linalg.norm(fwd))
    up_w = np.array([0.0, 0.0, 1.0], dtype="f4")
    if abs(float(fwd[2])) > 0.98:
        up_w = np.array([0.0, 1.0, 0.0], dtype="f4")
    right = np.cross(fwd, up_w); right = right / max(1e-6, np.linalg.norm(right))
    up = np.cross(right, fwd)
    if abs(roll_deg) > 1e-4:
        rad = math.radians(roll_deg); c, s = math.cos(rad), math.sin(rad)
        right, up = right * c + up * s, -right * s + up * c
    m = np.eye(4, dtype="f4")
    m[0, :3] = right; m[1, :3] = up; m[2, :3] = -fwd
    m[0, 3] = -np.dot(right, eye); m[1, 3] = -np.dot(up, eye); m[2, 3] = np.dot(fwd, eye)
    return m


# ---- Frame Substep Interpolation (with Camera AND Actor Cut Guards) ----
def _lerp(a, b, t): return a + (b - a) * t
def _lerp_vec(a, b, t): return [a[i] + (b[i] - a[i]) * t for i in range(len(a))]
def _lerp_angle(a, b, t):
    diff = ((b - a + math.pi) % (2.0 * math.pi)) - math.pi
    return a + diff * t

def interpolate_frame(frames, f_float):
    n = len(frames)
    f_clamped = max(0.0, min(float(n - 1), float(f_float)))
    i0 = int(math.floor(f_clamped)); i1 = min(n - 1, i0 + 1); t = f_clamped - i0
    if i0 == i1 or t < 1e-4: return frames[i0]
    f0, f1 = frames[i0], frames[i1]; c0, c1 = f0["cam"], f1["cam"]
    if f0.get("cut") != f1.get("cut") or np.linalg.norm(np.array(c1["pos"]) - np.array(c0["pos"])) > 3.5:
        return f0 if t < 0.5 else f1
    cam = {
        "pos": _lerp_vec(c0["pos"], c1["pos"], t),
        "target": _lerp_vec(c0["target"], c1["target"], t),
        "roll": _lerp(c0.get("roll", 0.0), c1.get("roll", 0.0), t),
        "fov": _lerp(c0.get("fov", 36.0), c1.get("fov", 36.0), t),
        "sx": _lerp(c0.get("sx", 0.0), c1.get("sx", 0.0), t),
        "sy": _lerp(c0.get("sy", 0.0), c1.get("sy", 0.0), t),
    }
    actors = {}
    for aname, s0 in f0.get("actors", {}).items():
        s1 = f1.get("actors", {}).get(aname, s0)
        # Actor teleport / cut guard
        if np.linalg.norm(np.array(s1["loc"]) - np.array(s0["loc"])) > 2.5 or s0.get("vis", True) != s1.get("vis", True):
            actors[aname] = s0 if t < 0.5 else s1
            continue
        j0, j1 = s0.get("joints", {}), s1.get("joints", {})
        joints = {k: _lerp_vec(j0[k], j1.get(k, j0[k]), t) for k in j0}
        actors[aname] = {
            **s0, "loc": _lerp_vec(s0["loc"], s1["loc"], t),
            "yaw": _lerp_angle(float(s0.get("yaw", 0.0)), float(s1.get("yaw", 0.0)), t),
            "joints": joints,
        }
    out = {"cam": cam, "actors": actors}
    if "props" in f0: out["props"] = f0["props"]
    if "effects" in f0: out["effects"] = f0["effects"]
    if "cut" in f0: out["cut"] = f0["cut"]
    return out


# ---- Unit Geometry (CCW Box, Face Quad, Contact Shadow Disc) ----
def make_ccw_box():
    faces = [
        ((0, 1, 0),  [( 0.5,  0.5, -0.5, 0, 0), (-0.5,  0.5, -0.5, 1, 0), (-0.5,  0.5,  0.5, 1, 1), ( 0.5,  0.5,  0.5, 0, 1)]),
        ((0, -1, 0), [(-0.5, -0.5, -0.5, 0, 0), ( 0.5, -0.5, -0.5, 1, 0), ( 0.5, -0.5,  0.5, 1, 1), (-0.5, -0.5,  0.5, 0, 1)]),
        ((1, 0, 0),  [( 0.5, -0.5, -0.5, 0, 0), ( 0.5,  0.5, -0.5, 1, 0), ( 0.5,  0.5,  0.5, 1, 1), ( 0.5, -0.5,  0.5, 0, 1)]),
        ((-1, 0, 0), [(-0.5,  0.5, -0.5, 0, 0), (-0.5, -0.5, -0.5, 1, 0), (-0.5, -0.5,  0.5, 1, 1), (-0.5,  0.5,  0.5, 0, 1)]),
        ((0, 0, 1),  [(-0.5, -0.5,  0.5, 0, 0), ( 0.5, -0.5,  0.5, 1, 0), ( 0.5,  0.5,  0.5, 1, 1), (-0.5,  0.5,  0.5, 0, 1)]),
        ((0, 0, -1), [(-0.5,  0.5, -0.5, 0, 0), ( 0.5,  0.5, -0.5, 1, 0), ( 0.5, -0.5, -0.5, 1, 1), (-0.5, -0.5, -0.5, 0, 1)]),
    ]
    verts = []
    for (nx, ny, nz), q in faces:
        for idx in (0, 1, 2, 0, 2, 3):
            x, y, z, u, v = q[idx]
            verts.extend([x, y, z, nx, ny, nz, u, v])
    return np.array(verts, dtype="f4")


def make_face_quad():
    return np.array([
        (-0.5, 0.0, -0.5, 0.0, 1.0), (0.5, 0.0, -0.5, 1.0, 1.0), (0.5, 0.0, 0.5, 1.0, 0.0),
        (-0.5, 0.0, -0.5, 0.0, 1.0), (0.5, 0.0, 0.5, 1.0, 0.0), (-0.5, 0.0, 0.5, 0.0, 0.0),
    ], dtype="f4")

def make_curved_face_mesh():
    """Subdivided curved cylindrical face mesh hugging the bevelled Roblox Head cylinder
    so 3D hair bangs naturally occlude eyebrows just like Blender UV-mapped head_material."""
    nx, nz = 12, 12
    verts = []
    for iz in range(nz):
        v0, v1 = iz / nz, (iz + 1) / nz
        for ix in range(nx):
            u0, u1 = ix / nx, (ix + 1) / nx
            def _pt(u, v):
                x = u - 0.5
                z = v - 0.5
                # Roblox head front curves back slightly at left/right sides & top/bottom forehead
                y = -0.15 * (x * 2.0) ** 2 - 0.055 * (z * 2.0) ** 2
                return (x, y, z, u, 1.0 - v)
            p00 = _pt(u0, v0); p10 = _pt(u1, v0); p11 = _pt(u1, v1); p01 = _pt(u0, v1)
            verts.extend([p00, p10, p11, p00, p11, p01])
    return np.array(verts, dtype="f4")

def make_floor_quad():
    q = [(-0.5, -0.5, 0.0, 0, 0), (0.5, -0.5, 0.0, 1, 0), (0.5, 0.5, 0.0, 1, 1), (-0.5, 0.5, 0.0, 0, 1)]
    verts = []
    for idx in (0, 1, 2, 0, 2, 3):
        x, y, z, u, v = q[idx]
        verts.extend([x, y, z, u, v])
    return np.array(verts, dtype="f4")


# ---- Exact 4x-Supersampled sv5 Face Engine ----
def load_vo_envelope(vo_wav_path, fps_val=30.0):
    if not vo_wav_path or not os.path.isfile(vo_wav_path):
        return []
    try:
        with wave.open(vo_wav_path, "rb") as wf:
            sr, ch = wf.getframerate(), wf.getnchannels()
            raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
            if ch > 1: raw = raw.reshape(-1, ch).mean(axis=1)
        hop = max(1, int(round(sr / float(fps_val))))
        n_fr = max(1, len(raw) // hop)
        rms = np.array([float(np.sqrt(np.mean(raw[i * hop:(i + 1) * hop] ** 2))) for i in range(n_fr)], dtype=np.float32)
        p95 = float(np.percentile(rms[rms > 0.005], 95)) if np.any(rms > 0.005) else 0.1
        norm = np.clip((rms - 0.008) / max(0.02, p95 - 0.008), 0.0, 1.0)
        if len(norm) >= 3:
            norm = np.convolve(norm, np.array([0.25, 0.5, 0.25]), mode="same")
        return [round(float(v), 3) for v in norm]
    except Exception:
        return []


def render_sv5_face_rgba(emotion, blink_q, mouth_q, px_q, py_q, transparent_bg=True):
    S, SS = 512, 4
    W = S * SS
    bg = (0, 0, 0, 0) if transparent_bg else (*SKIN_SRGB_255, 255)
    img = Image.new("RGBA", (W, W), bg)
    d = ImageDraw.Draw(img)
    emo = (emotion or "neutral").lower()
    blink = max(0.0, min(1.0, float(blink_q)))
    mouth = max(0.0, min(1.0, float(mouth_q)))
    pdx = max(-22.0, min(22.0, float(px_q) * 520.0)) * SS
    pdy = max(-16.0, min(16.0, float(py_q) * 400.0)) * SS

    ink, white, brow_col = (20, 18, 22, 255), (248, 250, 253, 255), (22, 20, 24, 255)
    ex_l, ex_r, ey = 170 * SS, 342 * SS, 248 * SS
    rx, ry = 76 * SS, 70 * SS
    if emo in ("shock", "surprised"): rx, ry = 80 * SS, 74 * SS
    elif emo in ("sad", "sad_smile", "worried", "cry", "sob"): rx, ry = 74 * SS, 66 * SS

    droop_map = {"sad": 0.10, "sad_smile": 0.10, "worried": 0.08, "tired": 0.08, "cry": 0.14, "sob": 0.14, "angry": 0.18, "mad": 0.18}
    base_droop = droop_map.get(emo, 0.0)
    eff_blink = max(blink, base_droop * (1.0 - blink) + blink)
    eye_w = 14 * SS

    for _side, cx in ((-1, ex_l), (1, ex_r)):
        if blink >= 0.85 or emo == "sleep":
            y_c = ey + 10 * SS
            d.arc([cx - rx + 6 * SS, y_c - 24 * SS, cx + rx - 6 * SS, y_c + 30 * SS], start=15, end=165, fill=ink, width=eye_w)
            continue
        open_h = max(14 * SS, int(round(ry * (1.0 - 0.80 * eff_blink))))
        y_top = ey - open_h + int(round(ry * 0.42 * eff_blink))
        y_bot = ey + ry - int(round(ry * 0.12 * eff_blink))
        if y_bot <= y_top + 14 * SS:
            d.arc([cx - rx + 6 * SS, ey - 8 * SS, cx + rx - 6 * SS, ey + 26 * SS], start=15, end=165, fill=ink, width=eye_w)
            continue
        d.ellipse([cx - rx, y_top, cx + rx, y_bot], fill=white, outline=ink, width=eye_w)
        pr = (18 if emo not in ("shock", "surprised") else 13) * SS
        pcx = cx + pdx
        pcy = max(y_top + pr + 11 * SS, min(y_bot - pr - 11 * SS, ey + 2 * SS + pdy))
        d.ellipse([pcx - pr, pcy - pr, pcx + pr, pcy + pr], fill=ink)

    brow_lift = int(round(mouth * 9.0)) * SS
    by, brow_w = 152 * SS - brow_lift, 13 * SS
    for side, cx in ((-1, ex_l), (1, ex_r)):
        if emo in ("sad", "sad_smile", "worried", "cry", "sob"):
            d.line([(cx - side * 34 * SS, by - 10 * SS), (cx + side * 38 * SS, by + 12 * SS)], fill=brow_col, width=brow_w)
        elif emo in ("angry", "mad"):
            d.line([(cx - side * 34 * SS, by + 12 * SS), (cx + side * 38 * SS, by - 10 * SS)], fill=brow_col, width=14 * SS)
        elif emo in ("shock", "surprised"):
            d.arc([cx - 38 * SS, by - 24 * SS, cx + 38 * SS, by + 18 * SS], start=205, end=335, fill=brow_col, width=brow_w)
        else:
            d.arc([cx - 34 * SS, by - 12 * SS, cx + 34 * SS, by + 22 * SS], start=205, end=335, fill=brow_col, width=brow_w)

    mx, my, mouth_w = 256 * SS, 374 * SS, 13 * SS
    if mouth >= 0.14:
        mw, mh = int(round((34 + mouth * 46) * SS)), int(round((16 + mouth * 38) * SS))
        y1 = min(W - 16 * SS, my + mh)
        d.rounded_rectangle([mx - mw, my - mh // 2, mx + mw, y1], radius=min(mw, mh), fill=(68, 22, 32, 255), outline=ink, width=mouth_w)
        if mh >= 24 * SS:
            d.rectangle([mx - mw + 11 * SS, my - mh // 2 + 8 * SS, mx + mw - 11 * SS, my - mh // 2 + 19 * SS], fill=white)
            d.pieslice([mx - mw + 14 * SS, my + 3 * SS, mx + mw - 14 * SS, min(W - 10 * SS, y1 + 8 * SS)], start=180, end=360, fill=(212, 94, 110, 255))
    else:
        if emo in ("happy", "smile", "joy"):
            d.arc([mx - 62 * SS, my - 38 * SS, mx + 62 * SS, my + 32 * SS], start=15, end=165, fill=ink, width=mouth_w)
        elif emo == "sad_smile":
            d.arc([mx - 58 * SS, my - 24 * SS, mx + 58 * SS, my + 30 * SS], start=20, end=155, fill=ink, width=mouth_w)
        elif emo == "worried":
            pts = [(mx - 60*SS, my + 7*SS), (mx - 36*SS, my - 8*SS), (mx - 12*SS, my + 8*SS), (mx + 12*SS, my - 8*SS), (mx + 36*SS, my + 8*SS), (mx + 60*SS, my - 4*SS)]
            d.line(pts, fill=ink, width=mouth_w, joint="curve")
        elif emo in ("sad", "cry", "sob"):
            d.arc([mx - 56 * SS, my - 5 * SS, mx + 56 * SS, my + 44 * SS], start=200, end=340, fill=ink, width=mouth_w)
        elif emo in ("shock", "surprised"):
            d.ellipse([mx - 28 * SS, my - 20 * SS, mx + 28 * SS, my + 32 * SS], fill=(68, 22, 32, 255), outline=ink, width=mouth_w)
        else:
            d.arc([mx - 58 * SS, my - 28 * SS, mx + 58 * SS, my + 26 * SS], start=18, end=162, fill=ink, width=mouth_w)

    return img.resize((S, S), Image.Resampling.LANCZOS).transpose(Image.FLIP_TOP_BOTTOM)


# ---- GLB Loader (Real Pivot Subtraction + Linear sRGB + MetallicRoughness + Alpha Cutout) ----
def _upload_pil_tex(ctx, img, composite_skin=False):
    if img is None:
        return None
    im = img.convert("RGBA")
    if composite_skin:
        alpha_min = im.getchannel("A").getextrema()[0]
        if alpha_min < 250:
            bg = Image.new("RGBA", im.size, (*SKIN_SRGB_255, 255))
            im = Image.alpha_composite(bg, im)
    im = im.transpose(Image.FLIP_TOP_BOTTOM)
    tex = ctx.texture(im.size, 4, im.tobytes())
    tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
    try:
        tex.anisotropy = 8.0
    except Exception:
        pass
    tex.build_mipmaps()
    return tex


def load_glb_primitives(ctx, prog_main, prog_sh, glb_path, pivot_offset=None, part_name=None):
    if trimesh is None or not os.path.isfile(glb_path):
        return [], None
    scene = trimesh.load(glb_path, force="scene")
    off = np.array(pivot_offset, dtype="f4") if pivot_offset is not None else np.zeros(3, dtype="f4")
    prims = []
    head_bounds = None

    for node_name in scene.graph.nodes_geometry:
        xf, geom_name = scene.graph[node_name]
        mesh = scene.geometry[geom_name]
        if not hasattr(mesh, "faces") or len(mesh.faces) == 0:
            continue
        m = mesh.copy()
        m.apply_transform(xf)
        verts = m.vertices[m.faces].reshape(-1, 3).astype("f4") - off
        lbl_pre = f"{node_name} {geom_name}".lower()
        if any(k in lbl_pre for k in ("beanie", "hat", "hair", "hood", "cap", "pom", "accessory")):
            # Weld coincident split-UV vertices for smooth organic shading (fixes faceted beanie pom-pom)
            v_q = np.round(verts * 1000.0).astype(np.int64)
            _, inv = np.unique(v_q, axis=0, return_inverse=True)
            fn = m.vertex_normals[m.faces].reshape(-1, 3).astype("f4")
            acc_n = np.zeros((inv.max() + 1, 3), dtype="f4")
            np.add.at(acc_n, inv, fn)
            nl = np.linalg.norm(acc_n, axis=1, keepdims=True)
            acc_n = acc_n / np.maximum(nl, 1e-6)
            norms = acc_n[inv]
        else:
            norms = m.vertex_normals[m.faces].reshape(-1, 3).astype("f4")
        if hasattr(m.visual, "uv") and m.visual.uv is not None and len(m.visual.uv) == len(m.vertices):
            uvs = m.visual.uv[m.faces].reshape(-1, 2).astype("f4")
        else:
            uvs = np.zeros((len(verts), 2), dtype="f4")
        interleaved = np.hstack([verts, norms, uvs]).astype("f4")
        vbo = ctx.buffer(interleaved.tobytes())
        vao_m = ctx.vertex_array(prog_main, [(vbo, "3f 3f 2f", "in_pos", "in_norm", "in_uv")])
        vao_s = ctx.vertex_array(prog_sh, [(vbo, "3f 20x", "in_pos")])

        lbl = f"{node_name} {geom_name}".lower()
        is_acc = any(k in lbl for k in ACCESSORY_KEYS)
        is_base_head = (part_name == "Head" and not is_acc)
        if is_base_head:
            vmin, vmax = verts.min(axis=0), verts.max(axis=0)
            cx = float(0.5 * (vmin[0] + vmax[0]))
            cz = float(0.5 * (vmin[2] + vmax[2]))
            fy = float(vmax[1])
            wx = float(vmax[0] - vmin[0])
            hz = float(vmax[2] - vmin[2])
            head_bounds = (cx, fy, cz, wx, hz)

        col, rough, metal, emit_col = (0.60, 0.60, 0.62), 0.55, 0.0, (0.0, 0.0, 0.0)
        tex_albedo = tex_norm = tex_emit = tex_mr = None
        mat = getattr(m.visual, "material", None)
        if is_base_head:
            col, rough, metal = SKIN_LIN, 0.62, 0.0
        elif mat is not None:
            bcf = getattr(mat, "baseColorFactor", None)
            if bcf is not None and len(bcf) >= 3:
                c_arr = np.array(bcf[:3], dtype="f4")
                if c_arr.max() > 1.0:
                    # v2.8.2: glTF baseColorFactor is ALREADY linear; trimesh scales [0..1] -> uint8 [0..255] without sRGB encoding!
                    c_arr = np.clip(c_arr / 255.0, 0.0, 1.0)
                col = tuple(c_arr.tolist())
            rough = float(getattr(mat, "roughnessFactor", 0.55) or 0.55)
            metal = float(getattr(mat, "metallicFactor", 0.0) or 0.0)
            ef = getattr(mat, "emissiveFactor", None)
            if ef is not None and len(ef) >= 3:
                # v4.5: Physical EEVEE emission strength (1.15x instead of 2.65x -> stops CD & screen blowout)
                emit_col = tuple(float(x) * 1.15 for x in ef[:3])
            comp_skin = (part_name in ("Torso", "Right Arm", "Left Arm", "Right Leg", "Left Leg") and not is_acc)
            tex_albedo = _upload_pil_tex(ctx, getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None), composite_skin=comp_skin)
            tex_norm = _upload_pil_tex(ctx, getattr(mat, "normalTexture", None))
            tex_emit = _upload_pil_tex(ctx, getattr(mat, "emissiveTexture", None))
            tex_mr = _upload_pil_tex(ctx, getattr(mat, "metallicRoughnessTexture", None))
        prims.append({
            "vao_main": vao_m, "vao_sh": vao_s, "sh_verts": verts, "color": col, "rough": rough,
            "metal": metal, "emit_col": emit_col, "tex": tex_albedo,
            "norm_tex": tex_norm, "emit_tex": tex_emit, "mr_tex": tex_mr,
            "is_base_head": is_base_head,
        })
    return prims, head_bounds


def _build_merged_shadow_vao(ctx, prog_sh, prims, prog_vel=None):
    """Merge all shadow-pass triangle positions into 1 shared VBO (optionally also creating a velocity VAO)."""
    chunks = []
    for p in prims:
        v = p.pop("sh_verts", None)
        if v is not None and len(v) > 0:
            chunks.append(v)
    if not chunks:
        return (None, None) if prog_vel is not None else None
    merged = np.vstack(chunks) if len(chunks) > 1 else chunks[0]
    merged = np.ascontiguousarray(merged, dtype="f4")
    vbo_m = ctx.buffer(merged.tobytes())
    vao_s = ctx.vertex_array(prog_sh, [(vbo_m, "3f", "in_pos")])
    if prog_vel is not None:
        vao_v = ctx.vertex_array(prog_vel, [(vbo_m, "3f", "in_pos")])
        return vao_s, vao_v
    return vao_s


# ---- Shaders ----
SHADOW_VS = "#version 330\nin vec3 in_pos;\nuniform mat4 u_light_vp;\nuniform mat4 u_model;\nvoid main(){gl_Position=u_light_vp*u_model*vec4(in_pos,1.0);}\n"
SHADOW_FS = "#version 330\nvoid main(){}\n"

# v5.5: Velocity Buffer (RG16F) + Neighborhood-Clamped Real TAA + 16-Tap Per-Pixel Motion Blur
VEL_VS = """
#version 330
in vec3 in_pos;
uniform mat4 u_vp;
uniform mat4 u_prev_vp;
uniform mat4 u_model;
uniform mat4 u_prev_model;
out vec4 v_curr_clip;
out vec4 v_prev_clip;
void main() {
    v_curr_clip = u_vp * u_model * vec4(in_pos, 1.0);
    v_prev_clip = u_prev_vp * u_prev_model * vec4(in_pos, 1.0);
    gl_Position = v_curr_clip;
}
"""

VEL_FS = """
#version 330
in vec4 v_curr_clip;
in vec4 v_prev_clip;
out vec2 f_vel;
void main() {
    vec2 curr_uv = v_curr_clip.xy / max(abs(v_curr_clip.w), 1e-5) * 0.5 + 0.5;
    vec2 prev_uv = v_prev_clip.xy / max(abs(v_prev_clip.w), 1e-5) * 0.5 + 0.5;
    vec2 vel = curr_uv - prev_uv;
    if (any(isnan(vel)) || any(isinf(vel))) vel = vec2(0.0);
    f_vel = clamp(vel, vec2(-0.25), vec2(0.25));
}
"""

VEL_BG_FS = """
#version 330
in vec2 v_uv;
out vec2 f_vel;
uniform mat4 u_inv_vp;
uniform mat4 u_prev_vp;
void main() {
    vec4 ndc = vec4(v_uv * 2.0 - 1.0, 0.999, 1.0);
    vec4 wp = u_inv_vp * ndc;
    vec3 w = wp.xyz / max(abs(wp.w), 1e-5);
    vec4 pclip = u_prev_vp * vec4(w, 1.0);
    vec2 prev_uv = pclip.xy / max(abs(pclip.w), 1e-5) * 0.5 + 0.5;
    vec2 vel = v_uv - prev_uv;
    if (any(isnan(vel)) || any(isinf(vel))) vel = vec2(0.0);
    f_vel = clamp(vel, vec2(-0.25), vec2(0.25));
}
"""

TAA_RESOLVE_FS = """
#version 330
in vec2 v_uv;
out vec4 f_color;
uniform sampler2D u_curr;
uniform sampler2D u_hist;
uniform sampler2D u_vel;
uniform vec2 u_texel;

vec3 _rgb_to_ycocg(vec3 c) {
    return vec3(
        0.25 * c.r + 0.50 * c.g + 0.25 * c.b,
        0.50 * c.r - 0.50 * c.b,
       -0.25 * c.r + 0.50 * c.g - 0.25 * c.b
    );
}
vec3 _ycocg_to_rgb(vec3 y) {
    return vec3(
        y.x + y.y - y.z,
        y.x + y.z,
        y.x - y.y - y.z
    );
}

void main() {
    // 3x3 max-velocity dilation so moving silhouettes never ghost
    vec2 best_vel = texture(u_vel, v_uv).rg;
    float best_l2 = dot(best_vel, best_vel);
    vec3 m1 = vec3(0.0);
    vec3 m2 = vec3(0.0);
    vec3 curr = texture(u_curr, v_uv).rgb;
    if (any(isnan(curr)) || any(isinf(curr))) curr = vec3(0.0);
    for (int oy = -1; oy <= 1; oy++) {
        for (int ox = -1; ox <= 1; ox++) {
            vec2 suv = clamp(v_uv + vec2(float(ox), float(oy)) * u_texel, vec2(0.0005), vec2(0.9995));
            vec3 s = texture(u_curr, suv).rgb;
            if (any(isnan(s)) || any(isinf(s))) s = vec3(0.0);
            vec3 yc = _rgb_to_ycocg(s);
            m1 += yc;
            m2 += yc * yc;
            vec2 vv = texture(u_vel, suv).rg;
            float vl2 = dot(vv, vv);
            if (vl2 > best_l2) { best_l2 = vl2; best_vel = vv; }
        }
    }
    m1 /= 9.0;
    vec3 sigma = sqrt(max(m2 / 9.0 - m1 * m1, vec3(0.0)));
    vec3 bmin = m1 - 1.25 * sigma;
    vec3 bmax = m1 + 1.25 * sigma;

    vec2 prev_uv = v_uv - best_vel;
    float speed = sqrt(best_l2);
    float alpha = 1.0;
    vec3 hist = curr;
    if (prev_uv.x >= 0.001 && prev_uv.x <= 0.999 && prev_uv.y >= 0.001 && prev_uv.y <= 0.999) {
        vec3 h_raw = texture(u_hist, prev_uv).rgb;
        if (any(isnan(h_raw)) || any(isinf(h_raw))) h_raw = curr;
        vec3 h_yc = clamp(_rgb_to_ycocg(h_raw), bmin, bmax);
        hist = max(_ycocg_to_rgb(h_yc), vec3(0.0));
        alpha = mix(0.14, 0.55, smoothstep(0.0, 0.02, speed));
    }
    vec3 out_c = mix(hist, curr, alpha);
    if (any(isnan(out_c)) || any(isinf(out_c))) out_c = curr;
    f_color = vec4(clamp(out_c, vec3(0.0), vec3(64.0)), 1.0);
}
"""

VEL_MB_FS = """
#version 330
in vec2 v_uv;
out vec4 f_color;
uniform sampler2D u_tex;
uniform sampler2D u_vel;
uniform sampler2D u_depth;
uniform float u_mb_scale;
uniform float u_jitter_seed;

float _mb_ign(vec2 p) {
    return fract(52.9829189 * fract(dot(p + vec2(u_jitter_seed * 13.7, u_jitter_seed * 27.3), vec2(0.06711056, 0.00583715))));
}

void main() {
    vec3 center = texture(u_tex, v_uv).rgb;
    vec2 vel = texture(u_vel, v_uv).rg * u_mb_scale;
    float vlen = length(vel);
    if (vlen < 0.0004) {
        f_color = vec4(center, 1.0);
        return;
    }
    if (vlen > 0.045) {
        vel *= (0.045 / vlen);
        vlen = 0.045;
    }
    float d0 = texture(u_depth, v_uv).r;
    float jit = _mb_ign(gl_FragCoord.xy) - 0.5;
    const int TAPS = 16;
    vec3 acc = center;
    float wsum = 1.0;
    for (int i = 0; i < TAPS; i++) {
        float t = ((float(i) + 0.5 + jit * 0.65) / float(TAPS)) - 0.5;
        vec2 suv = clamp(v_uv + vel * t, vec2(0.0005), vec2(0.9995));
        float dt = texture(u_depth, suv).r;
        float tvel = length(texture(u_vel, suv).rg * u_mb_scale);
        // Prevent stationary foreground hero from being smeared by fast-moving background
        float w = (dt <= d0 + 0.015 || tvel >= vlen * 0.5) ? 1.0 : 0.15;
        vec3 sc = texture(u_tex, suv).rgb;
        if (any(isnan(sc)) || any(isinf(sc))) sc = center;
        acc += sc * w;
        wsum += w;
    }
    vec3 out_m = acc / max(wsum, 1e-4);
    if (any(isnan(out_m)) || any(isinf(out_m))) out_m = center;
    f_color = vec4(clamp(out_m, vec3(0.0), vec3(64.0)), 1.0);
}
"""


QUAD_VS = """
#version 330
in vec3 in_pos;
in vec2 in_uv;
uniform mat4 u_vp;
uniform mat4 u_model;
out vec2 v_uv;
void main() {
    v_uv = in_uv;
    gl_Position = u_vp * u_model * vec4(in_pos, 1.0);
}
"""
FACE_VS = """
#version 330
in vec3 in_pos;
in vec2 in_uv;
uniform mat4 u_vp;
uniform mat4 u_model;
uniform mat4 u_light_vp;
out vec2 v_uv;
out vec3 v_world;
out vec3 v_norm;
out vec4 v_light_pos;
void main() {
    v_uv = in_uv;
    vec4 wp = u_model * vec4(in_pos, 1.0);
    v_world = wp.xyz;
    // Curved cylindrical outward normal matching Roblox head curvature
    vec3 local_n = normalize(vec3(in_pos.x * 0.55, 1.0, in_pos.z * 0.28));
    v_norm = normalize(transpose(inverse(mat3(u_model))) * local_n);
    v_light_pos = u_light_vp * vec4(wp.xyz + v_norm * 0.015, 1.0);
    vec4 clip = u_vp * wp;
    clip.z -= 0.00003 * clip.w;
    gl_Position = clip;
}
"""
FACE_FS = """
#version 330
in vec2 v_uv;
in vec3 v_world;
in vec3 v_norm;
in vec4 v_light_pos;
out vec4 f_color;
uniform sampler2D u_face_tex;
uniform sampler2D u_shadow_map;
uniform vec3 u_face_tint;
uniform vec3 u_sun_dir;
uniform vec3 u_sun_col;
uniform float u_sun_int;
uniform vec3 u_amb_sky;
uniform vec3 u_amb_gnd;
uniform int u_n_lights;
uniform vec3 u_lpos[12];
uniform vec3 u_lcol[12];
uniform float u_lpow[12];
const float PI = 3.14159265;
void main() {
    vec4 t = texture(u_face_tex, v_uv);
    if (t.a < 0.02) discard;
    vec3 straight_srgb = clamp(t.rgb / max(t.a, 1e-4), 0.0, 1.0);
    vec3 albedo = pow(max(straight_srgb, vec3(0.0)), vec3(2.2));
    vec3 N = (length(v_norm) > 1e-6) ? normalize(v_norm) : vec3(0.0, 1.0, 0.0);
    vec3 Ls = (length(u_sun_dir) > 1e-6) ? normalize(u_sun_dir) : vec3(0.0, 0.0, 1.0);
    float ndl = max(dot(N, Ls), 0.0);
    vec3 proj = v_light_pos.xyz / v_light_pos.w * 0.5 + 0.5;
    float sh = 1.0;
    if (proj.z <= 1.0 && proj.x >= 0.0 && proj.x <= 1.0 && proj.y >= 0.0 && proj.y <= 1.0) {
        sh = (texture(u_shadow_map, proj.xy).r >= proj.z - 0.0006) ? 1.0 : 0.0;
    }
    vec3 direct = (albedo / PI) * u_sun_col * u_sun_int * ndl * sh;
    vec3 gi_b = vec3(0.0);
    for (int i = 0; i < 12; i++) {
        if (i >= u_n_lights) break;
        vec3 lv = u_lpos[i] - v_world;
        float d2 = dot(lv, lv) + 3.2;
        vec3 L = normalize(lv);
        vec3 rad = u_lcol[i] * (u_lpow[i] / d2);
        direct += (albedo / PI) * rad * max(dot(N, L), 0.0);
        float wrap = clamp((dot(N, L) + 0.45) / 1.45, 0.0, 1.0);
        gi_b += albedo * rad * (0.045 * wrap + 0.020);
    }
    float hemi = N.z * 0.5 + 0.5;
    vec3 amb = albedo * mix(u_amb_gnd, u_amb_sky, hemi) + gi_b;
    amb += albedo * u_sun_col * u_sun_int * (0.05 + 0.04 * hemi) * mix(0.35, 1.0, sh);
    // Keep subtle u_face_tint floor so dark inks never crush completely while white sclera matches head PBR shading 1:1
    vec3 out_lin = direct + amb + albedo * u_face_tint * 0.04;
    f_color = vec4(out_lin * t.a, t.a);
}
"""

WEATHER_FS = """
#version 330
in vec2 v_uv;
out vec4 f_color;
uniform vec3 u_color;
uniform float u_alpha;
void main() {
    vec2 d = v_uv * 2.0 - 1.0;
    float r = dot(d, d);
    if (r > 1.0) discard;
    float soft = pow(max(1.0 - r, 0.0), 2.0);
    f_color = vec4(u_color, soft * u_alpha);
}
"""

GLINT_FS = """
#version 330
in vec2 v_uv;
out vec4 f_color;
uniform vec3 u_color;
uniform float u_alpha;
void main() {
    vec2 p = abs(v_uv * 2.0 - 1.0);
    float cross_star = exp(-p.x * 14.0) * exp(-p.y * 2.2) + exp(-p.y * 14.0) * exp(-p.x * 2.2);
    float core = exp(-dot(p, p) * 18.0);
    float a = clamp((cross_star + core) * u_alpha, 0.0, 1.0);
    if (a < 0.02) discard;
    f_color = vec4(u_color * 2.4, a);
}
"""

CONTACT_FS = """
#version 330
in vec2 v_uv;
out vec4 f_color;
uniform float u_alpha;
void main() {
    vec2 d = v_uv * 2.0 - 1.0;
    float r = dot(d, d);
    if (r > 1.0) discard;
    float a = pow(max(1.0 - r, 0.0), 1.45) * u_alpha;
    f_color = vec4(0.0, 0.0, 0.0, a);
}
"""

MAIN_VS = """
#version 330
in vec3 in_pos;
in vec3 in_norm;
in vec2 in_uv;
uniform mat4 u_vp;
uniform mat4 u_light_vp;
uniform mat4 u_model;
uniform vec3 u_sun_dir;
out vec3 v_world;
out vec3 v_norm;
out vec2 v_uv;
out vec4 v_light_pos;
void main() {
    vec4 wp = u_model * vec4(in_pos, 1.0);
    v_world = wp.xyz;
    vec3 _wn = transpose(inverse(mat3(u_model))) * in_norm;
    v_norm = (length(_wn) > 1e-6) ? normalize(_wn) : vec3(0.0, 0.0, 1.0);
    v_uv = in_uv;
    // World-space normal-offset shadow bias: eliminates shadow acne & peter-panning
    float ndl = max(dot(v_norm, normalize(u_sun_dir)), 0.0);
    vec3 wp_biased = wp.xyz + v_norm * (0.016 + 0.032 * (1.0 - ndl));
    v_light_pos = u_light_vp * vec4(wp_biased, 1.0);
    gl_Position = u_vp * wp;
}
"""

MAIN_FS = """
#version 330
in vec3 v_world;
in vec3 v_norm;
in vec2 v_uv;
in vec4 v_light_pos;
out vec4 f_color;

uniform vec3 u_color;
uniform float u_rough;
uniform float u_metal;
uniform vec3 u_emit_col;
uniform int u_use_tex;
uniform int u_use_norm;
uniform int u_use_emit;
uniform int u_use_mr;
uniform int u_is_set;
uniform sampler2D u_shadow_map;
uniform sampler2D u_albedo_tex;
uniform sampler2D u_norm_tex;
uniform sampler2D u_emit_tex;
uniform sampler2D u_mr_tex;

uniform vec3 u_cam_pos;
uniform vec3 u_sun_dir;
uniform vec3 u_sun_col;
uniform float u_sun_int;
uniform vec3 u_amb_sky;
uniform vec3 u_amb_gnd;
uniform int u_use_sh;
uniform float u_sh_blend;
uniform float u_sh_scale;
uniform vec3 u_sh[9];
uniform vec3 u_haze_col;

vec3 eval_sh_diffuse(vec3 n) {
    float x = n.x, y = n.y, z = n.z;
    // Ramamoorthi & Hanrahan L2 cosine-convolved irradiance / PI with 0.88 L2 ringing window
    const float A0 = 1.00000000;
    const float A1 = 0.66666667;
    const float A2 = 0.22000000;
    vec3 c = u_sh[0] * (0.28209479 * A0);
    c += u_sh[1] * (0.48860251 * y * A1);
    c += u_sh[2] * (0.48860251 * z * A1);
    c += u_sh[3] * (0.48860251 * x * A1);
    c += u_sh[4] * (1.09254843 * x * y * A2);
    c += u_sh[5] * (1.09254843 * y * z * A2);
    c += u_sh[6] * (0.31539157 * (3.0 * z * z - 1.0) * A2);
    c += u_sh[7] * (1.09254843 * x * z * A2);
    c += u_sh[8] * (0.54627422 * (x * x - y * y) * A2);
    return max(c, vec3(0.0));
}

vec3 eval_sh_env(vec3 d) {
    float x = d.x, y = d.y, z = d.z;
    const float B0 = 1.00;
    const float B1 = 0.78;
    const float B2 = 0.45;
    vec3 c = u_sh[0] * (0.28209479 * B0);
    c += u_sh[1] * (0.48860251 * y * B1);
    c += u_sh[2] * (0.48860251 * z * B1);
    c += u_sh[3] * (0.48860251 * x * B1);
    c += u_sh[4] * (1.09254843 * x * y * B2);
    c += u_sh[5] * (1.09254843 * y * z * B2);
    c += u_sh[6] * (0.31539157 * (3.0 * z * z - 1.0) * B2);
    c += u_sh[7] * (1.09254843 * x * z * B2);
    c += u_sh[8] * (0.54627422 * (x * x - y * y) * B2);
    return max(c, vec3(0.0));
}
uniform float u_stud_str;
uniform vec3 u_fog_params;
uniform vec3 u_hero_rim_col;
uniform float u_hero_rim_str;
uniform vec3 u_hero_rim_dir;

uniform int u_n_lights;
uniform int u_n_static_lights;
uniform vec3 u_lpos[12];
uniform vec3 u_lcol[12];
uniform float u_lpow[12];
uniform int u_n_pt_sh;
uniform mat4 u_pt_vp[24];
uniform sampler2D u_pt_shadow_atlas;

uniform float u_jitter_seed;
float ign(vec2 p) {
    return fract(52.9829189 * fract(dot(p + vec2(u_jitter_seed * 17.31, u_jitter_seed * 29.73), vec2(0.06711056, 0.00583715))));
}

float _lin_pt_depth(float z_ndc) {
    // Matches pt_proj_90 = mat4_perspective(90.0, 1.0, 0.22, 42.0)
    return (0.22 * 42.0) / max(0.001, 42.0 - z_ndc * (42.0 - 0.22));
}

float calc_point_shadow(int li, vec3 wp, vec3 N, vec3 lp) {
    vec3 d = wp - lp;
    vec3 ad = abs(d);
    int face = 0;
    if (ad.x >= ad.y && ad.x >= ad.z) {
        face = (d.x >= 0.0) ? 0 : 1;
    } else if (ad.y >= ad.x && ad.y >= ad.z) {
        face = (d.y >= 0.0) ? 2 : 3;
    } else {
        face = (d.z >= 0.0) ? 4 : 5;
    }
    vec4 clip = u_pt_vp[li * 6 + face] * vec4(wp + N * 0.045, 1.0);
    if (clip.w <= 0.001) return 1.0;
    vec3 proj = clip.xyz / clip.w * 0.5 + 0.5;
    if (proj.z >= 1.0) return 1.0;
    // v5.2 PCSS: Contact-hardening omni point-light shadows (blocker search + variable-radius 12-tap IGN-TAA Poisson)
    float ang = ign(gl_FragCoord.xy + vec2(float(li) * 17.0 + u_jitter_seed * 13.7, u_jitter_seed * 29.3)) * 6.2831853;
    float ca = cos(ang), sa = sin(ang);
    mat2 rot = mat2(ca, -sa, sa, ca);
    vec2 disk12[12] = vec2[12](
        vec2(-0.707,  0.707), vec2( 0.707,  0.707), vec2(-0.707, -0.707), vec2( 0.707, -0.707),
        vec2(-0.35,   0.12),  vec2( 0.38,  -0.18),  vec2( 0.14,   0.42),  vec2(-0.18,  -0.44),
        vec2( 0.92,   0.18),  vec2(-0.91,  -0.21),  vec2( 0.19,  -0.93),  vec2(-0.22,   0.91)
    );
    float bias = 0.0018;
    float z_ref = proj.z - bias;
    float search_r = 3.2 / 384.0;
    float blk_sum = 0.0;
    float blk_cnt = 0.0;
    for (int i = 0; i < 8; i++) {
        vec2 pxy = clamp(proj.xy + (rot * disk12[i]) * search_r, vec2(0.004), vec2(0.996));
        vec2 uv_s = vec2((float(face) + pxy.x) / 6.0, (float(li) + pxy.y) / 4.0);
        float d_occ = texture(u_pt_shadow_atlas, uv_s).r;
        if (d_occ < z_ref) {
            blk_sum += _lin_pt_depth(d_occ);
            blk_cnt += 1.0;
        }
    }
    if (blk_cnt < 0.5) return 1.0;
    float z_rec = _lin_pt_depth(proj.z);
    float avg_blk = blk_sum / blk_cnt;
    float pen = clamp(16.0 * max(0.0, z_rec - avg_blk) / max(avg_blk, 0.25), 0.70, 4.8);
    float s = 0.0;
    for (int i = 0; i < 12; i++) {
        vec2 pxy = clamp(proj.xy + (rot * disk12[i]) * (pen / 384.0), vec2(0.004), vec2(0.996));
        vec2 uv_s = vec2((float(face) + pxy.x) / 6.0, (float(li) + pxy.y) / 4.0);
        s += (texture(u_pt_shadow_atlas, uv_s).r >= z_ref) ? 1.0 : 0.0;
    }
    return s / 12.0;
}

const float PI = 3.14159265;

float calc_shadow(vec4 lp, vec3 N, vec3 L) {
    vec3 proj = lp.xyz / lp.w * 0.5 + 0.5;
    if (proj.z > 1.0 || proj.x < 0.0 || proj.x > 1.0 || proj.y < 0.0 || proj.y > 1.0) return 1.0;
    float bias = max(0.00035, 0.0010 * (1.0 - max(dot(N, L), 0.0)));
    float z_ref = proj.z - bias;
    vec2 texel = vec2(1.0 / 2048.0);
    // v5.2 PCSS: Contact-hardening sun shadows (8-tap blocker search + variable-radius 16-tap IGN-TAA Poisson)
    float ang = ign(gl_FragCoord.xy + vec2(u_jitter_seed * 19.1, u_jitter_seed * 37.3)) * 6.2831853;
    float ca = cos(ang), sa = sin(ang);
    mat2 rot = mat2(ca, -sa, sa, ca);
    vec2 poisson[16] = vec2[16](
        vec2(-0.94, -0.39), vec2( 0.94, -0.76), vec2(-0.09, -0.92), vec2( 0.34,  0.29),
        vec2(-0.91,  0.45), vec2(-0.81, -0.87), vec2(-0.38, -0.27), vec2( 0.97,  0.75),
        vec2( 0.44, -0.97), vec2( 0.53,  0.04), vec2(-0.65,  0.19), vec2( 0.19,  0.86),
        vec2(-0.24,  0.54), vec2( 0.72, -0.31), vec2(-0.49,  0.84), vec2( 0.12, -0.45)
    );
    float blk_sum = 0.0;
    float blk_cnt = 0.0;
    for (int i = 0; i < 8; i++) {
        float d_occ = texture(u_shadow_map, proj.xy + (rot * poisson[i]) * texel * 5.5).r;
        if (d_occ < z_ref) {
            blk_sum += d_occ;
            blk_cnt += 1.0;
        }
    }
    if (blk_cnt < 0.5) return 1.0;
    float avg_blk = blk_sum / blk_cnt;
    float pen = clamp((proj.z - avg_blk) * 160.0, 0.75, 7.5);
    float s = 0.0;
    for (int i = 0; i < 16; i++) {
        vec2 off = (rot * poisson[i]) * texel * pen;
        s += (texture(u_shadow_map, proj.xy + off).r >= z_ref) ? 1.0 : 0.0;
    }
    return s / 16.0;
}

vec3 perturb_normal(vec3 N, vec3 wp, vec2 uv) {
    vec3 mapN = texture(u_norm_tex, uv).xyz * 2.0 - 1.0;
    vec3 Q1 = dFdx(wp);
    vec3 Q2 = dFdy(wp);
    vec2 st1 = dFdx(uv);
    vec2 st2 = dFdy(uv);
    float det = st1.x * st2.y - st2.x * st1.y;
    if (abs(det) < 1e-6) return N;
    vec3 Tv = (Q1 * st2.y - Q2 * st1.y) / det;
    if (length(Tv) < 1e-6) return N;
    vec3 T = normalize(Tv);
    vec3 Bv = cross(N, T);
    if (length(Bv) < 1e-6) return N;
    vec3 B = normalize(Bv);
    vec3 resN = mat3(T, B, N) * mapN;
    return (length(resN) > 1e-6) ? normalize(resN) : N;
}

vec3 ggx_direct(vec3 N, vec3 V, vec3 L, vec3 radiance, vec3 albedo, float rough, float metal) {
    vec3 hv = L + V;
    vec3 H = (length(hv) > 1e-6) ? normalize(hv) : N;
    float a = rough * rough;
    float a2 = a * a;
    float ndl = clamp(dot(N, L), 0.0, 1.0);
    float ndv = clamp(dot(N, V), 0.001, 1.0);
    float ndh = clamp(dot(N, H), 0.0, 1.0);
    float hdv = clamp(dot(H, V), 0.0, 1.0);
    vec3 F0 = mix(vec3(0.04), albedo, metal);
    vec3 F = F0 + (1.0 - F0) * pow(max(1.0 - hdv, 0.0), 5.0);
    float denom = (ndh * ndh * (a2 - 1.0) + 1.0);
    float D = a2 / max(PI * denom * denom, 0.0001);
    float k = (rough + 1.0) * (rough + 1.0) / 8.0;
    float G = (ndl / (ndl * (1.0 - k) + k)) * (ndv / (ndv * (1.0 - k) + k));
    vec3 spec = (D * G * F) / max(4.0 * ndv * ndl, 0.001);
    vec3 kD = (1.0 - F) * (1.0 - metal);
    return (kD * albedo / PI + spec) * radiance * ndl;
}

void main() {
    vec3 N = (length(v_norm) > 1e-6) ? normalize(v_norm) : vec3(0.0, 0.0, 1.0);
    if (!gl_FrontFacing) N = -N;
    if (u_use_norm == 1) N = perturb_normal(N, v_world, v_uv);
    vec3 vv = u_cam_pos - v_world;
    vec3 V = (length(vv) > 1e-6) ? normalize(vv) : vec3(0.0, 1.0, 0.0);
    vec3 Ls = (length(u_sun_dir) > 1e-6) ? normalize(u_sun_dir) : vec3(0.0, 0.0, 1.0);

    vec3 albedo = u_color;
    if (u_use_tex == 1) {
        vec4 t = texture(u_albedo_tex, v_uv);
        if (t.a < 0.12) discard;
        albedo = pow(max(t.rgb, vec3(0.0)), vec3(2.2)) * u_color;
    }

    // Subtle classic 1-stud Roblox circular shade on upward-facing set surfaces
    // v2.8.9: Use dr*dr instead of pow(negative, 2.0) — pow(neg, 2.0) is UB/NaN on NVIDIA GPUs!
    if (u_stud_str > 0.01 && u_is_set == 1 && N.z > 0.92) {
        vec2 cell = fract(v_world.xy) - 0.5;
        float r = length(cell);
        float stud = smoothstep(0.30, 0.26, r);
        float dr = (r - 0.285) / 0.028;
        float ring = exp(-(dr * dr));
        albedo *= mix(1.0, clamp(1.0 + 0.04 * stud - 0.10 * ring, 0.84, 1.06), u_stud_str);
    }

    vec3 emission = u_emit_col;
    if (u_use_emit == 1) {
        vec3 et = pow(max(texture(u_emit_tex, v_uv).rgb, vec3(0.0)), vec3(2.2));
        emission = et * max(u_emit_col, vec3(1.0));
    }

    float rough = clamp(u_rough, 0.06, 1.0);
    float metal = clamp(u_metal, 0.0, 1.0);
    if (u_use_mr == 1) {
        vec4 mr = texture(u_mr_tex, v_uv);
        rough = clamp(rough * mr.g, 0.06, 1.0);
        metal = clamp(metal * mr.b, 0.0, 1.0);
    }
    // v4.1: Matte Roblox fabric/beanie/hair/character floor (kills wet plastic specular streaks)
    float max_alb_pre = max(albedo.r, max(albedo.g, albedo.b));
    if (metal < 0.15) {
        rough = clamp(mix(rough, 0.66, 0.22), 0.24, 1.0);
        if (u_is_set >= 2) {
            float dark_mat = 1.0 - smoothstep(0.05, 0.18, max_alb_pre);
            rough = max(rough, mix(0.58, 0.82, dark_mat));
        }
    }

    float sh = calc_shadow(v_light_pos, N, Ls);
    vec3 direct = ggx_direct(N, V, Ls, u_sun_col * u_sun_int, albedo, rough, metal) * sh;

    vec3 gi_bounce = vec3(0.0);
    float pt_sh_num = 0.0;
    float pt_sh_den = 0.0;
    for (int i = 0; i < 12; i++) {
        if (i >= u_n_lights) break;
        vec3 lv = u_lpos[i] - v_world;
        float d2 = dot(lv, lv) + 2.8;
        vec3 L = normalize(lv);
        float psh = (i < u_n_pt_sh) ? calc_point_shadow(i, v_world, N, u_lpos[i]) : 1.0;
        // v4.5: Flag dynamic hero fill off set backdrops (0.14x) & soften on head (0.52x) so beanie-brim shadows stay sculpted
        float l_set_mask = (i >= u_n_static_lights && u_is_set == 1) ? 0.14 : ((i >= u_n_static_lights && u_is_set == 3) ? 0.52 : 1.0);
        vec3 rad = u_lcol[i] * (u_lpow[i] / d2) * l_set_mask;
        direct += ggx_direct(N, V, L, rad, albedo, rough, metal) * psh;
        if (i < u_n_pt_sh) {
            float lw = (u_lpow[i] / d2) * max(dot(N, L), 0.15);
            pt_sh_num += psh * lw;
            pt_sh_den += lw;
        }
        // Shadow-modulated soft bounce GI (prevents unshadowed orange bleed through shelves/torso!)
        float wrap = clamp((dot(N, L) + 0.45) / 1.45, 0.0, 1.0);
        gi_bounce += albedo * rad * (0.032 * wrap + 0.012) * mix(0.18, 1.0, psh);
    }

    float pt_vis = (pt_sh_den > 1e-4) ? (pt_sh_num / pt_sh_den) : 1.0;
    float sun_w = clamp(u_sun_int * 1.4, 0.0, 1.0);
    float combined_vis = mix(pt_vis, min(sh, pt_vis * 0.5 + 0.5), sun_w);
    // v4.5: Real EEVEE shadow depth on hero face (0.46 floor under beanie brim & chin) and grounded cloth/set shadows
    float sh_amb_floor = (u_is_set == 3) ? 0.46 : ((u_is_set == 2) ? 0.54 : 0.50);

    float hemi = N.z * 0.5 + 0.5;
    vec3 amb_hemi = mix(u_amb_gnd, u_amb_sky, hemi);
    float _hemi_lum = max(dot(amb_hemi, vec3(0.2126, 0.7152, 0.0722)), 0.004);
    float _sh_dc_lum = max(dot(max(u_sh[0] * 0.28209479, vec3(0.0)), vec3(0.2126, 0.7152, 0.0722)), 0.004);
    float _sh_norm = clamp(_hemi_lum / _sh_dc_lum, 0.08, 1.25) * u_sh_scale;
    vec3 sh_diff = (u_use_sh == 1) ? (eval_sh_diffuse(N) * _sh_norm) : amb_hemi;
    vec3 amb_env = (u_use_sh == 1) ? mix(amb_hemi, sh_diff, u_sh_blend) : amb_hemi;
    float gi_w = (u_use_sh == 1) ? mix(1.0, 0.72, u_sh_blend) : 1.0;
    vec3 amb = albedo * amb_env * mix(sh_amb_floor, 1.0, combined_vis) + gi_bounce * gi_w;
    // Add gentle sun sky-bounce into shadowed areas so dark wood & clothes never crush to black
    // Modulate sun bounce & grazing rim by shadow factor so occluded waist/hip seams & armpits stay grounded
    amb += albedo * u_sun_col * u_sun_int * (0.042 + 0.038 * hemi) * mix(0.28, 1.0, sh);
    float ndv = clamp(dot(N, V), 0.001, 1.0);
    float fres = pow(max(1.0 - ndv, 0.0), 4.0);
    // Hemisphere / L2 SH IBL specular reflection (v4.1: physical dielectric F0=0.04, no wet-plastic 1.55x boost)
    vec3 R = reflect(-V, N);
    float r_hemi = smoothstep(-0.20, 0.85, R.z);
    vec3 env_hemi = mix(u_amb_gnd * 0.52, u_amb_sky * 1.25, r_hemi);
    vec3 env_col = (u_use_sh == 1) ? mix(env_hemi, eval_sh_env(R) * _sh_norm, u_sh_blend) : env_hemi;
    vec3 F0_ibl = mix(vec3(0.04), albedo, metal);
    vec3 F_ibl = F0_ibl + (max(vec3(1.0 - rough), F0_ibl) - F0_ibl) * pow(max(1.0 - ndv, 0.0), 5.0);
    float smoothness = clamp(1.0 - rough, 0.0, 1.0);
    float spec_atten = smoothness * smoothness * mix(0.42, 1.15, metal);
    vec3 env_spec = env_col * F_ibl * spec_atten * mix(0.45, 1.0, sh);
    if (u_is_set == 1 && metal < 0.15 && smoothness > 0.32) {
        // v4.9: Physical EEVEE studio-world dielectric sheen on smooth dark furniture/hardware (pc_tower rough=0.38, desk rough=0.55)
        float studio_sm = smoothstep(0.32, 0.65, smoothness);
        vec3 studio_env = max(env_col, vec3(0.28, 0.29, 0.31));
        env_spec += studio_env * F_ibl * (0.48 * studio_sm * smoothness) * mix(0.55, 1.0, combined_vis);
    }
    // v4.5: Avatar-only ambient-tinted knit/cloth readability (zero constant grey offset; keeps beanie cables readable in dark rooms)
    if (u_is_set == 2) {
        float max_alb = max(albedo.r, max(albedo.g, albedo.b));
        float dark_cloth = (1.0 - smoothstep(0.04, 0.22, max_alb)) * (1.0 - metal) * smoothstep(0.48, 0.82, rough);
        vec3 cloth_hemi = mix(u_amb_gnd * 0.50, u_amb_sky * 0.90, hemi);
        vec3 cloth_env = (u_use_sh == 1) ? mix(cloth_hemi, sh_diff * 0.85, u_sh_blend) : cloth_hemi;
        amb += (cloth_env * 0.058) * dark_cloth * mix(0.30, 1.0, combined_vis);
    }

    // v4.2: Tamed Twilight Sky-Dome Grazing Bounce on upward-facing set floors (keeps neon_balcony floor deep purple-violet)
    if (u_is_set == 1 && N.z > 0.85) {
        float fl_fres = pow(max(1.0 - ndv, 0.0), 2.8);
        vec3 sky_floor_bounce = mix(u_amb_sky, u_haze_col, 0.35) * (0.035 + 0.11 * fl_fres) * mix(0.40, 1.0, combined_vis);
        env_spec += sky_floor_bounce * (0.30 + 0.70 * smoothness);
    }

    vec3 rim = mix(albedo, vec3(1.0), 0.25) * u_sun_col * u_sun_int * fres * 0.04 * mix(0.25, 1.0, sh) + env_spec;

    // v2.9.2: Room-Lamp-Matched Tight Avatar Rim + Natural Bevel Catchlights + Warm Skin SSS Wrap
    // u_is_set == 2: avatar body/clothes/hair | u_is_set == 3: avatar base head/skin (NEVER leaks onto set=1 or props=0)
    if (u_is_set >= 2) {
        vec3 rdir = (length(u_hero_rim_dir) > 1e-6) ? normalize(u_hero_rim_dir) : vec3(0.0, 0.0, 1.0);
        // Tight Fresnel (4.0) hugs ONLY hair tips & beveled silhouette edges — never paints flat sleeve faces
        float rim_fres = pow(max(1.0 - ndv, 0.0), 4.0);
        float rim_dir_m = smoothstep(-0.05, 0.80, dot(N, rdir));
        float rim_top_m = smoothstep(0.35, 0.92, N.z) * 0.30;
        float rim_mask = clamp(rim_dir_m + rim_top_m, 0.0, 1.0);
        float head_damp = (u_is_set == 3) ? 0.40 : 1.0;
        vec3 hero_rim = u_hero_rim_col * u_hero_rim_str * rim_fres * rim_mask * head_damp * mix(0.65, 1.0, sh) * 0.28;
        rim += hero_rim;

        if (u_is_set == 2) {
            // v4.1: Tamed bevel catchlight (zero white plastic edge glare on dark hoodie/beanie/hair)
            float bevel_fres = pow(max(1.0 - ndv, 0.0), 4.0);
            float top_bevel = smoothstep(-0.05, 0.85, R.z);
            vec3 bevel_tint = mix(u_hero_rim_col * 0.65, u_amb_sky * 0.85, 0.25);
            rim += bevel_tint * (0.018 * bevel_fres + 0.006 * top_bevel * pow(max(1.0 - ndv, 0.0), 2.0)) * mix(0.45, 1.0, sh);
            // v4.2: Cool-room-gated warm skin chroma preservation on hands/skin parts (never over-oranges pink_sunset/daylight)
            float cool_room = smoothstep(0.008, 0.14, u_amb_sky.b - u_amb_sky.r);
            float is_skin_body = smoothstep(0.08, 0.22, albedo.r - albedo.b) * smoothstep(0.22, 0.45, albedo.r) * (1.0 - metal);
            if (is_skin_body > 0.01 && cool_room > 0.01) {
                amb = mix(amb, amb * vec3(1.16, 0.97, 0.84) + albedo * vec3(0.018, 0.010, 0.006), is_skin_body * cool_room * 0.48);
            }
        } else {
            // v4.5: Shadow-preserving warm Principled SSS on avatar head (zero flat additive shadow fill -> preserves beanie-brim depth)
            float cool_room = smoothstep(0.008, 0.14, u_amb_sky.b - u_amb_sky.r);
            float ndl_s = dot(N, Ls);
            float sss_wrap = clamp((ndl_s + 0.50) / 1.50, 0.0, 1.0) * (1.0 - clamp(ndl_s, 0.0, 1.0));
            float warm_w = mix(0.18, 0.52, cool_room);
            amb = mix(amb, amb * vec3(1.26, 0.95, 0.72), warm_w);
            amb += albedo * vec3(1.0, 0.68, 0.48) * u_sun_col * u_sun_int * sss_wrap * 0.10 * mix(0.25, 1.0, combined_vis);
        }
    }

    vec3 lit = amb + direct + rim + emission;
    float dist = length(u_cam_pos - v_world);
    float fog = clamp((dist - u_fog_params.x) / max(u_fog_params.y, 1.0), 0.0, u_fog_params.z);
    lit = mix(lit, u_haze_col, fog);
    if (any(isnan(lit)) || any(isinf(lit))) lit = vec3(0.0);
    lit = clamp(lit, vec3(0.0), vec3(64.0));
    f_color = vec4(lit, 1.0);
}
"""

FS_VS = "#version 330\nin vec2 in_pos;\nout vec2 v_uv;\nvoid main(){v_uv=in_pos*0.5+0.5;gl_Position=vec4(in_pos,0.999,1.0);}\n"

# True 3D World Sky Dome (horizon tilts with camera pitch & roll!)
SKY_FS = """
#version 330
in vec2 v_uv;
out vec4 f_color;
uniform vec3 u_top;
uniform vec3 u_bot;
uniform mat4 u_inv_vp;
uniform vec3 u_cam_pos;
void main() {
    vec4 ndc = vec4(v_uv * 2.0 - 1.0, 1.0, 1.0);
    vec4 w = u_inv_vp * ndc;
    vec3 ray = normalize(w.xyz / max(abs(w.w), 1e-5) - u_cam_pos);
    float h = clamp(ray.z * 1.45 + 0.18, 0.0, 1.0);
    f_color = vec4(mix(u_bot, u_top, h), 1.0);
}
"""

ACCUM_FS = "#version 330\nin vec2 v_uv;\nout vec4 f_color;\nuniform sampler2D u_tex0;\nuniform sampler2D u_tex1;\nvoid main(){f_color=0.5*(texture(u_tex0,v_uv)+texture(u_tex1,v_uv));}\n"

KAWASE_DOWN_FS = """
#version 330
in vec2 v_uv;
out vec4 f_color;
uniform sampler2D u_tex;
uniform vec2 u_halfpixel;
uniform int u_threshold;
vec3 sample_t(vec2 uv) {
    vec3 c = texture(u_tex, uv).rgb;
    if (any(isnan(c)) || any(isinf(c))) c = vec3(0.0);
    c = clamp(c, vec3(0.0), vec3(64.0));
    if (u_threshold == 1) {
        float l = dot(c, vec3(0.2126, 0.7152, 0.0722));
        // v4.5: Physical EEVEE HDR bloom threshold (0.85+ luma only -> stops CD & screen blowout)
        float knee = smoothstep(0.85, 1.45, l);
        vec3 glare_col = mix(c, vec3(l), 0.14);
        return glare_col * knee * max(0.0, l - 0.80) * 1.15;
    }
    return c;
}
void main() {
    vec3 sum = sample_t(v_uv) * 4.0;
    sum += sample_t(v_uv - u_halfpixel.xy) + sample_t(v_uv + u_halfpixel.xy);
    sum += sample_t(v_uv + vec2(u_halfpixel.x, -u_halfpixel.y)) + sample_t(v_uv - vec2(u_halfpixel.x, -u_halfpixel.y));
    f_color = vec4(sum / 8.0, 1.0);
}
"""

KAWASE_UP_FS = """
#version 330
in vec2 v_uv;
out vec4 f_color;
uniform sampler2D u_tex;
uniform vec2 u_halfpixel;
void main() {
    vec3 sum = texture(u_tex, v_uv + vec2(-u_halfpixel.x * 2.0, 0.0)).rgb;
    sum += texture(u_tex, v_uv + vec2(-u_halfpixel.x, u_halfpixel.y)).rgb * 2.0;
    sum += texture(u_tex, v_uv + vec2(0.0, u_halfpixel.y * 2.0)).rgb;
    sum += texture(u_tex, v_uv + vec2(u_halfpixel.x, u_halfpixel.y)).rgb * 2.0;
    sum += texture(u_tex, v_uv + vec2(u_halfpixel.x * 2.0, 0.0)).rgb;
    sum += texture(u_tex, v_uv + vec2(u_halfpixel.x, -u_halfpixel.y)).rgb * 2.0;
    sum += texture(u_tex, v_uv + vec2(0.0, -u_halfpixel.y * 2.0)).rgb;
    sum += texture(u_tex, v_uv + vec2(-u_halfpixel.x, -u_halfpixel.y)).rgb * 2.0;
    vec3 out_b = (sum / 12.0) * 0.52;
    if (any(isnan(out_b)) || any(isinf(out_b))) out_b = vec3(0.0);
    f_color = vec4(clamp(out_b, vec3(0.0), vec3(64.0)), 1.0);
}
"""


# v5.4: Half-Res Shadow-Mapped Volumetric Light Beams (omni point-light cones + directional sun shafts)
VOLUMETRIC_FS = """
#version 330
in vec2 v_uv;
out vec4 f_color;
uniform sampler2D u_depth;
uniform sampler2D u_shadow_map;
uniform sampler2D u_pt_shadow_atlas;
uniform mat4 u_inv_vp;
uniform mat4 u_light_vp;
uniform vec3 u_cam_pos;
uniform vec3 u_sun_dir;
uniform vec3 u_sun_col;
uniform float u_sun_int;
uniform int u_n_pt_sh;
uniform int u_n_static_lights;
uniform vec3 u_lpos[12];
uniform vec3 u_lcol[12];
uniform float u_lpow[12];
uniform mat4 u_pt_vp[24];
uniform float u_vol_density;
uniform float u_jitter_seed;

vec3 _vol_world_from_uv(vec2 uv, float depth_raw) {
    vec4 clip = vec4(uv * 2.0 - 1.0, depth_raw * 2.0 - 1.0, 1.0);
    vec4 wp = u_inv_vp * clip;
    return wp.xyz / max(abs(wp.w), 1e-5);
}

float _hg_phase(float cos_theta, float g) {
    float g2 = g * g;
    float denom = max(1.0 + g2 - 2.0 * g * cos_theta, 0.05);
    return (1.0 - g2) / (4.0 * 3.14159265 * pow(denom, 1.5));
}

float _vol_ign(vec2 p) {
    return fract(52.9829189 * fract(dot(p + vec2(u_jitter_seed * 17.31, u_jitter_seed * 29.73), vec2(0.06711056, 0.00583715))));
}

void main() {
    float raw_d = texture(u_depth, v_uv).r;
    vec3 wp_end = _vol_world_from_uv(v_uv, raw_d);
    vec3 ray_v = wp_end - u_cam_pos;
    float scene_dist = length(ray_v);
    vec3 ray_dir = ray_v / max(scene_dist, 1e-5);
    float march_dist = (raw_d >= 0.9999) ? 24.0 : min(scene_dist, 24.0);
    const int STEPS = 16;
    float step_len = march_dist / float(STEPS);
    float jit = _vol_ign(gl_FragCoord.xy);
    int n_vol_pt = min(min(u_n_pt_sh, u_n_static_lights), 4);
    vec3 sdir = (length(u_sun_dir) > 1e-5) ? normalize(u_sun_dir) : vec3(0.0, 0.0, 1.0);
    float s_phase = _hg_phase(dot(ray_dir, -sdir), 0.68);
    vec3 vol = vec3(0.0);

    for (int s = 0; s < STEPS; s++) {
        float t = (float(s) + jit) * step_len;
        vec3 p = u_cam_pos + ray_dir * t;
        float near_fade = smoothstep(0.65, 2.2, t);
        if (near_fade <= 0.001) continue;
        float h_dens = exp(-max(p.z - 2.0, 0.0) * 0.08);

        for (int li = 0; li < 4; li++) {
            if (li >= n_vol_pt) break;
            vec3 lv = p - u_lpos[li];
            float d2 = dot(lv, lv);
            if (d2 > 225.0) continue;
            vec3 ad = abs(lv);
            int face = 0;
            if (ad.x >= ad.y && ad.x >= ad.z) {
                face = (lv.x >= 0.0) ? 0 : 1;
            } else if (ad.y >= ad.x && ad.y >= ad.z) {
                face = (lv.y >= 0.0) ? 2 : 3;
            } else {
                face = (lv.z >= 0.0) ? 4 : 5;
            }
            vec4 clip = u_pt_vp[li * 6 + face] * vec4(p, 1.0);
            if (clip.w <= 0.001) continue;
            vec3 proj = clip.xyz / clip.w * 0.5 + 0.5;
            if (proj.z >= 1.0) continue;
            vec2 pxy = clamp(proj.xy, vec2(0.004), vec2(0.996));
            vec2 uv_s = vec2((float(face) + pxy.x) / 6.0, (float(li) + pxy.y) / 4.0);
            float vis = (texture(u_pt_shadow_atlas, uv_s).r >= proj.z - 0.0025) ? 1.0 : 0.0;
            if (vis > 0.5) {
                vec3 ldir = lv / max(sqrt(d2), 1e-4);
                float phase = _hg_phase(dot(ray_dir, ldir), 0.58);
                float cone = 0.55 + 0.45 * smoothstep(-0.25, 0.75, -ldir.z);
                float att = u_lpow[li] / (d2 + 1.6);
                vol += u_lcol[li] * att * phase * cone * h_dens * near_fade * step_len * 0.055;
            }
        }

        if (u_sun_int > 0.08) {
            vec4 sclip = u_light_vp * vec4(p, 1.0);
            if (sclip.w > 0.001) {
                vec3 sproj = sclip.xyz / sclip.w * 0.5 + 0.5;
                if (sproj.z <= 1.0 && sproj.x >= 0.0 && sproj.x <= 1.0 && sproj.y >= 0.0 && sproj.y <= 1.0) {
                    float svis = (texture(u_shadow_map, sproj.xy).r >= sproj.z - 0.0012) ? 1.0 : 0.0;
                    vol += u_sun_col * u_sun_int * svis * s_phase * h_dens * near_fade * step_len * 0.042;
                }
            }
        }
    }

    vol *= u_vol_density;
    if (any(isnan(vol)) || any(isinf(vol))) vol = vec3(0.0);
    f_color = vec4(clamp(vol, vec3(0.0), vec3(2.5)), 1.0);
}
"""

# Depth-aware separable 5-tap bilateral denoise (smooths IGN ray-march dither without bleeding over character edges)
VOL_DENOISE_FS = """
#version 330
in vec2 v_uv;
out vec4 f_color;
uniform sampler2D u_vol_tex;
uniform sampler2D u_depth;
uniform vec2 u_dir;

float _dn_lin_depth(float d) {
    float z = d * 2.0 - 1.0;
    return (2.0 * 0.1 * 5000.0) / (5000.0 + 0.1 - z * (5000.0 - 0.1));
}

void main() {
    float d0 = _dn_lin_depth(texture(u_depth, v_uv).r);
    float d_scale = max(0.35, d0 * 0.08);
    float wts[3] = float[3](0.28, 0.22, 0.14);
    vec3 acc = texture(u_vol_tex, v_uv).rgb * wts[0];
    float wsum = wts[0];
    for (int i = 1; i <= 2; i++) {
        for (int s = -1; s <= 1; s += 2) {
            vec2 uv_t = clamp(v_uv + u_dir * float(i * s), vec2(0.001), vec2(0.999));
            float dt = _dn_lin_depth(texture(u_depth, uv_t).r);
            float w = wts[i] * exp(-abs(dt - d0) / d_scale);
            acc += texture(u_vol_tex, uv_t).rgb * w;
            wsum += w;
        }
    }
    vec3 out_v = acc / max(wsum, 1e-4);
    if (any(isnan(out_v)) || any(isinf(out_v))) out_v = vec3(0.0);
    f_color = vec4(clamp(out_v, vec3(0.0), vec3(2.5)), 1.0);
}
"""

# Linear HDR -> Always-On Range-Checked SSAO -> Bokeh DoF -> Volumetric Beams -> Bloom -> AgX/ACES Filmic Tone Mapping -> sRGB Grade + Vignette
FINAL_COMP_FS = """
#version 330
in vec2 v_uv;
out vec4 f_color;
uniform sampler2D u_scene;
uniform sampler2D u_depth;
uniform sampler2D u_bloom;
uniform sampler2D u_vol;
uniform float u_vol_str;
uniform float u_bloom_str;
uniform float u_focus_dist;
uniform float u_dof_strength;
uniform float u_exposure;
uniform float u_sat;
uniform float u_contrast;
uniform vec3 u_lift;
uniform int u_tonemap_mode; // 0 = AgX Filmic, 1 = ACES Filmic, 2 = Blender Standard (soft shoulder)
uniform float u_vignette;
uniform vec2 u_texel;
uniform mat4 u_vp;
uniform mat4 u_inv_vp;
uniform vec3 u_cam_pos;
uniform vec2 u_sun_uv;
uniform float u_godrays_str;
uniform vec3 u_sky_top;
uniform vec3 u_sky_bot;
uniform float u_ssgi_str;
uniform vec3 u_sun_dir;

vec3 world_from_uv(vec2 uv, float depth_raw) {
    vec4 clip = vec4(uv * 2.0 - 1.0, depth_raw * 2.0 - 1.0, 1.0);
    vec4 wp = u_inv_vp * clip;
    return wp.xyz / max(abs(wp.w), 1e-5);
}

vec3 reconstruct_normal(vec2 uv, vec3 wp0, vec3 V) {
    vec3 wL = world_from_uv(uv - vec2(u_texel.x, 0.0), texture(u_depth, uv - vec2(u_texel.x, 0.0)).r);
    vec3 wR = world_from_uv(uv + vec2(u_texel.x, 0.0), texture(u_depth, uv + vec2(u_texel.x, 0.0)).r);
    vec3 wD = world_from_uv(uv - vec2(0.0, u_texel.y), texture(u_depth, uv - vec2(0.0, u_texel.y)).r);
    vec3 wU = world_from_uv(uv + vec2(0.0, u_texel.y), texture(u_depth, uv + vec2(0.0, u_texel.y)).r);
    vec3 dx = (length(wR - wp0) < length(wp0 - wL)) ? (wR - wp0) : (wp0 - wL);
    vec3 dy = (length(wU - wp0) < length(wp0 - wD)) ? (wU - wp0) : (wp0 - wD);
    vec3 n = cross(dx, dy);
    float nl = length(n);
    n = (nl > 1e-6) ? (n / nl) : V;
    if (dot(n, V) < 0.0) n = -n;
    return n;
}

float lin_depth(float d) {
    float z = d * 2.0 - 1.0;
    return (2.0 * 0.1 * 5000.0) / (5000.0 + 0.1 - z * (5000.0 - 0.1));
}

vec3 lin_to_srgb(vec3 c) {
    c = clamp(c, 0.0, 1.0);
    vec3 lo = c * 12.92;
    vec3 hi = 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055;
    return mix(lo, hi, step(vec3(0.0031308), c));
}

vec3 tonemap_aces(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

// Troy Sobotka AgX approximation calibrated to Blender EEVEE mid-grey exposure
vec3 tonemap_agx(vec3 val) {
    // Pre-gain +0.24 EV aligns linear mid-grey with Blender EEVEE AgX without over-brightening skin
    val = max(val * 1.32, vec3(0.0));
    const mat3 agx_in = mat3(
        0.842479062253094, 0.0423282422610123, 0.0423756549057051,
        0.0784335999999992, 0.878468636469772, 0.0784336,
        0.0792237451477643, 0.0791661274605434, 0.879142973793104
    );
    const mat3 agx_out = mat3(
        1.19687900512017, -0.0528968517574562, -0.0529716355144438,
        -0.0980208811401368, 1.15190312990417, -0.0980434501171241,
        -0.0990297440797205, -0.0989611768448433, 1.15107367264116
    );
    val = agx_in * val;
    val = clamp(log2(max(val, vec3(1e-6))), -12.47393, 4.026069);
    val = (val - (-12.47393)) / (4.026069 - (-12.47393));
    vec3 x2 = val * val;
    vec3 x4 = x2 * x2;
    val = + 15.5     * x4 * x2
          - 40.14    * x4 * val
          + 31.96    * x4
          - 6.868    * x2 * val
          + 0.4298   * x2
          + 0.1191   * val
          - 0.00232;
    val = agx_out * val;
    val = clamp(val, 0.0, 1.0);
    // AgX - Punchy look curve (matches blender_render.py L217)
    val = pow(val, vec3(1.07));
    float l_p = dot(val, vec3(0.2126, 0.7152, 0.0722));
    val = mix(vec3(l_p), val, 1.10);
    return clamp(val, 0.0, 1.0);
}

void main() {
    float raw_d0 = texture(u_depth, v_uv).r;
    float d0 = lin_depth(raw_d0);
    float ao = 1.0;
    vec3 ssr_col = vec3(0.0);
    vec3 ssgi_col = vec3(0.0);
    vec2 dirs[12] = vec2[12](
        vec2(1.0, 0.0), vec2(-1.0, 0.0), vec2(0.0, 1.0), vec2(0.0, -1.0),
        vec2(0.707, 0.707), vec2(-0.707, 0.707), vec2(0.707, -0.707), vec2(-0.707, -0.707),
        vec2(0.866, 0.5), vec2(-0.866, 0.5), vec2(0.5, -0.866), vec2(-0.5, -0.866)
    );
    // v2.8.0: Normal-aware Dual-Radius HBAO + 16-Step Screen-Space Reflections (SSR)
    if (d0 < 200.0) {
        vec3 wp0 = world_from_uv(v_uv, raw_d0);
        vec3 V = normalize(u_cam_pos - wp0);
        vec3 N = reconstruct_normal(v_uv, wp0, V);
        float r_scale = clamp(6.5 / max(d0, 2.5), 1.0, 2.2);

        // Dual-radius HBAO (tight crease + wider contact pocket, normal-gated to prevent flat self-occlusion)
        float occ_tight = 0.0;
        float occ_wide = 0.0;
        for (int i = 0; i < 6; i++) {
            vec2 uv1 = v_uv + dirs[i] * u_texel * (3.2 * r_scale);
            float ds1 = texture(u_depth, uv1).r;
            vec3 ws1 = world_from_uv(uv1, ds1);
            vec3 v1 = ws1 - wp0;
            float dist1 = length(v1);
            if (dist1 > 0.015 && dist1 < 0.45) {
                float nd = max(dot(N, v1 / dist1) - 0.12, 0.0);
                occ_tight += nd * (1.0 - smoothstep(0.18, 0.45, dist1));
            }
            vec2 uv2 = v_uv + dirs[i + 6] * u_texel * (10.5 * r_scale);
            float ds2 = texture(u_depth, uv2).r;
            vec3 ws2 = world_from_uv(uv2, ds2);
            vec3 v2 = ws2 - wp0;
            float dist2 = length(v2);
            if (dist2 > 0.05 && dist2 < 1.25) {
                float nd2 = max(dot(N, v2 / dist2) - 0.14, 0.0);
                occ_wide += nd2 * (1.0 - smoothstep(0.55, 1.25, dist2));
            }
        }
        ao = clamp(1.0 - (occ_tight / 6.0) * 0.92 - (occ_wide / 6.0) * 0.66, 0.22, 1.0);
        // v3.5: 6-step Screen-Space Contact Shadows along u_sun_dir (micro shadows under shoes, chin, railing, held props)
        if (d0 < 35.0) {
            vec3 cs_dir = (length(u_sun_dir) > 1e-5) ? normalize(u_sun_dir) : vec3(0.0, 0.0, 1.0);
            float cs_occ = 0.0;
            float cs_jitter = 0.5 + 0.5 * fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
            for (int ci = 1; ci <= 6; ci++) {
                float step_t = (float(ci) - 0.35 + 0.35 * cs_jitter) * 0.11;
                vec3 p_cs = wp0 + cs_dir * step_t + N * 0.025;
                vec4 clip_cs = u_vp * vec4(p_cs, 1.0);
                if (clip_cs.w <= 0.05) break;
                vec2 uv_cs = clip_cs.xy / clip_cs.w * 0.5 + 0.5;
                if (uv_cs.x < 0.01 || uv_cs.x > 0.99 || uv_cs.y < 0.01 || uv_cs.y > 0.99) break;
                float d_scene = lin_depth(texture(u_depth, uv_cs).r);
                float d_ray = clip_cs.w;
                float delta = d_ray - d_scene;
                if (delta > 0.045 && delta < 0.55) {
                    cs_occ = max(cs_occ, 1.0 - smoothstep(0.32, 0.55, delta));
                }
            }
            ao *= (1.0 - 0.42 * cs_occ);
        }

        // v3.1: 8-Ray IGN-Rotated Screen-Space Global Illumination (real colored wall/floor/emissive bounce!)
        if (u_ssgi_str > 0.005 && d0 < 75.0) {
            float gi_ang0 = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))) * 6.2831853;
            vec3 gi_acc = vec3(0.0);
            float gi_w = 0.0;
            for (int gi = 0; gi < 8; gi++) {
                float a_g = gi_ang0 + float(gi) * 2.39996323;
                float rad_px = (14.0 + float(gi) * 5.2) * r_scale;
                vec2 guv = v_uv + vec2(cos(a_g), sin(a_g)) * u_texel * rad_px;
                if (guv.x < 0.01 || guv.x > 0.99 || guv.y < 0.01 || guv.y > 0.99) continue;
                float g_raw = texture(u_depth, guv).r;
                if (g_raw >= 0.999) continue;
                vec3 ws_g = world_from_uv(guv, g_raw);
                vec3 vg = ws_g - wp0;
                float dist_g = length(vg);
                if (dist_g > 0.14 && dist_g < 4.8) {
                    float nd_g = max(dot(N, vg / dist_g) - 0.05, 0.0);
                    float fall = 1.0 - smoothstep(1.1, 4.8, dist_g);
                    float w_g = nd_g * fall;
                    if (w_g > 0.01) {
                        vec3 sc_g = texture(u_scene, guv).rgb;
                        if (any(isnan(sc_g)) || any(isinf(sc_g))) sc_g = vec3(0.0);
                        sc_g = clamp(sc_g, vec3(0.0), vec3(3.5));
                        gi_acc += sc_g * w_g;
                        gi_w += w_g;
                    }
                }
            }
            if (gi_w > 0.01) {
                ssgi_col = (gi_acc / max(gi_w, 1.0)) * u_ssgi_str * min(gi_w * 0.55, 1.0);
            }
        }

        // 16-step Screen-Space Reflections (SSR) + Analytical Off-Screen Environment Probe Fallback
        float ndv = clamp(dot(N, V), 0.001, 1.0);
        float ssr_fres = 0.03 + 0.97 * pow(max(1.0 - ndv, 0.0), 4.0);
        if (d0 < 60.0 && ssr_fres > 0.045) {
            vec3 R = reflect(-V, N);
            float step_len = 0.14;
            vec3 p_ray = wp0 + N * 0.03 + R * 0.08;
            float hit_fade = 0.0;
            for (int st = 0; st < 16; st++) {
                p_ray += R * step_len;
                step_len *= 1.12;
                vec4 clip = u_vp * vec4(p_ray, 1.0);
                if (clip.w <= 0.01) break;
                vec3 ndc = clip.xyz / clip.w;
                vec2 suv = ndc.xy * 0.5 + 0.5;
                if (suv.x < 0.01 || suv.x > 0.99 || suv.y < 0.01 || suv.y > 0.99) break;
                float ray_z = lin_depth(ndc.z * 0.5 + 0.5);
                float buf_z = lin_depth(texture(u_depth, suv).r);
                float dz = ray_z - buf_z;
                if (dz > 0.02 && dz < 0.42) {
                    vec2 edge = smoothstep(vec2(0.01), vec2(0.10), suv) * smoothstep(vec2(0.01), vec2(0.10), 1.0 - suv);
                    hit_fade = edge.x * edge.y * (1.0 - float(st) / 16.0);
                    vec3 hit = min(texture(u_scene, suv).rgb, vec3(2.2));
                    ssr_col = hit * ssr_fres * 0.36 * hit_fade;
                    break;
                }
            }
            // Off-screen reflection probe fallback so glossy edges never clip at screen borders
            float miss = 1.0 - clamp(hit_fade, 0.0, 1.0);
            if (miss > 0.02) {
                vec3 env_probe = mix(u_sky_bot * 0.48, u_sky_top * 1.10, smoothstep(-0.15, 0.85, R.z));
                ssr_col += env_probe * ssr_fres * 0.16 * miss;
            }
        }
    }

    vec3 raw_scene = texture(u_scene, v_uv).rgb;
    vec3 surf_tint = clamp(raw_scene / max(max(raw_scene.r, max(raw_scene.g, raw_scene.b)), 0.38), vec3(0.22), vec3(1.0));
    vec3 base = raw_scene + ssgi_col * surf_tint + ssr_col;
    if (u_dof_strength > 0.05) {
        // v2.9.2: Strictly Background-Only 24-Tap Vogel Bokeh DoF (hero face/eyes/CD ALWAYS 100% razor sharp!)
        float bg_delta = d0 - (u_focus_dist + max(2.2, u_focus_dist * 0.22));
        float coc = 0.0;
        if (bg_delta > 0.0) {
            coc = clamp(bg_delta / max(u_focus_dist * 1.05, 5.0), 0.0, 1.0) * u_dof_strength;
        }
        if (coc > 0.55) {
            vec3 acc = base;
            float wsum = 1.0;
            bool is_bg = true;
            float fg_guard = u_focus_dist + max(1.4, u_focus_dist * 0.14);
            const float GOLDEN = 2.39996323;
            for (int i = 0; i < 24; i++) {
                float fi = float(i);
                float r = sqrt((fi + 0.5) / 24.0) * coc;
                float ang = fi * GOLDEN;
                vec2 off = vec2(cos(ang), sin(ang)) * u_texel * r;
                vec2 suv = clamp(v_uv + off, vec2(0.001), vec2(0.999));
                float d_tap = lin_depth(texture(u_depth, suv).r);
                // Reject sharp foreground hero taps when blurring background so dark hoodies never smear halos
                float w = 1.0;
                if (is_bg && d_tap < d0 - 1.2) {
                    w = smoothstep(fg_guard - 0.6, fg_guard + 1.2, d_tap);
                }
                if (w > 0.01) {
                    vec3 tap_col = texture(u_scene, suv).rgb;
                    if (any(isnan(tap_col)) || any(isinf(tap_col))) tap_col = vec3(0.0);
                    tap_col = clamp(tap_col, vec3(0.0), vec3(64.0));
                    // Subtle bokeh highlight boost so distant lamps/windows melt into glowing bokeh orbs
                    float tl = dot(tap_col, vec3(0.2126, 0.7152, 0.0722));
                    float bw = w * (1.0 + 1.05 * smoothstep(0.75, 2.2, tl));
                    acc += tap_col * bw;
                    wsum += bw;
                }
            }
            base = acc / max(wsum, 1.0);
        }
    }

    if (any(isnan(base)) || any(isinf(base))) base = vec3(0.0);
    vec3 bloom = texture(u_bloom, v_uv).rgb;
    if (any(isnan(bloom)) || any(isinf(bloom))) bloom = vec3(0.0);
    // v3.0: Screen-space volumetric sun god-rays (16-step radial sky-occluded light shafts)
    vec3 godrays = vec3(0.0);
    if (u_godrays_str > 0.005) {
        vec2 delta = (v_uv - u_sun_uv) * (0.92 / 16.0);
        vec2 guv = v_uv;
        float decay = 1.0;
        for (int gi = 0; gi < 16; gi++) {
            guv -= delta;
            if (guv.x < 0.0 || guv.x > 1.0 || guv.y < 0.0 || guv.y > 1.0) break;
            float gd = texture(u_depth, guv).r;
            if (gd >= 0.999) {
                vec3 gc = clamp(texture(u_scene, guv).rgb, vec3(0.0), vec3(8.0));
                godrays += gc * decay;
            }
            decay *= 0.88;
        }
        godrays *= (u_godrays_str / 16.0);
    }
    vec3 vol_col = (u_vol_str > 0.0005) ? clamp(texture(u_vol, v_uv).rgb, vec3(0.0), vec3(4.0)) * u_vol_str : vec3(0.0);
    if (any(isnan(vol_col)) || any(isinf(vol_col))) vol_col = vec3(0.0);
    vec3 col = max((base * ao + vol_col + bloom * u_bloom_str + godrays) * exp2(u_exposure), vec3(0.0));

    // HDR Tone Mapping -> sRGB
    if (u_tonemap_mode == 0) {
        col = tonemap_agx(col);
    } else if (u_tonemap_mode == 1) {
        col = lin_to_srgb(tonemap_aces(col));
    } else {
        // Exact Blender Standard view transform (linear Rec.709 -> sRGB with gentle >1.0 highlight shoulder)
        vec3 knee = col / (1.0 + max(col - 0.96, vec3(0.0)) * 0.25);
        col = lin_to_srgb(knee);
    }

    // Display-space Saturation -> Contrast (pivot 0.5) -> Lift (matches blender_render.py L1413-1434)
    float l = dot(col, vec3(0.2126, 0.7152, 0.0722));
    float eff_sat = (u_tonemap_mode == 2) ? mix(1.0, u_sat, 0.62) : u_sat;
    col = mix(vec3(l), col, eff_sat);
    col = (col - 0.5) * (1.0 + u_contrast) + 0.5;
    col = clamp(col + u_lift, 0.0, 1.0);

    // Subtle color-world vignette (keeps center 60% safe zone bright & readable)
    if (u_vignette > 0.001) {
        vec2 vc = v_uv - 0.5;
        float vr = dot(vc, vc) * 2.2;
        float vig = clamp(1.0 - smoothstep(0.22, 1.05, vr) * u_vignette, 0.75, 1.0);
        col *= vig;
    }
    f_color = vec4(col, 1.0);
}
"""



FXAA_FS = """
#version 330
in vec2 v_uv;
out vec4 f_color;
uniform sampler2D u_tex;
uniform vec2 u_texel;
uniform int u_vflip;

float luma(vec3 c) { return dot(c, vec3(0.299, 0.587, 0.114)); }

void main() {
    vec2 uv = (u_vflip != 0) ? vec2(v_uv.x, 1.0 - v_uv.y) : v_uv;
    vec3 rgbM  = texture(u_tex, uv).rgb;
    vec3 rgbNW = texture(u_tex, uv + vec2(-1.0, -1.0) * u_texel).rgb;
    vec3 rgbNE = texture(u_tex, uv + vec2( 1.0, -1.0) * u_texel).rgb;
    vec3 rgbSW = texture(u_tex, uv + vec2(-1.0,  1.0) * u_texel).rgb;
    vec3 rgbSE = texture(u_tex, uv + vec2( 1.0,  1.0) * u_texel).rgb;

    float lM  = luma(rgbM);
    float lNW = luma(rgbNW);
    float lNE = luma(rgbNE);
    float lSW = luma(rgbSW);
    float lSE = luma(rgbSE);

    float lMin = min(lM, min(min(lNW, lNE), min(lSW, lSE)));
    float lMax = max(lM, max(max(lNW, lNE), max(lSW, lSE)));
    float lRange = lMax - lMin;
    if (lRange < max(0.0312, lMax * 0.125)) {
        f_color = vec4(rgbM, 1.0);
        return;
    }

    vec2 dir;
    dir.x = -((lNW + lNE) - (lSW + lSE));
    dir.y =  ((lNW + lSW) - (lNE + lSE));
    float dirReduce = max((lNW + lNE + lSW + lSE) * (0.25 * 0.125), 1.0 / 128.0);
    float rcpDirMin = 1.0 / (min(abs(dir.x), abs(dir.y)) + dirReduce);
    dir = clamp(dir * rcpDirMin, vec2(-8.0), vec2(8.0)) * u_texel;

    vec3 rgbA = 0.5 * (
        texture(u_tex, uv + dir * (1.0 / 3.0 - 0.5)).rgb +
        texture(u_tex, uv + dir * (2.0 / 3.0 - 0.5)).rgb
    );
    vec3 rgbB = rgbA * 0.5 + 0.25 * (
        texture(u_tex, uv + dir * -0.5).rgb +
        texture(u_tex, uv + dir *  0.5).rgb
    );
    float lB = luma(rgbB);
    f_color = vec4((lB < lMin || lB > lMax) ? rgbA : rgbB, 1.0);
}
"""

def _build_inline_phone_draws(vao_m, vao_s, rarm_m):
    # v4.5: Extended forward/outward on palm exterior so phone is clearly visible in hero's hand
    pm = rarm_m @ mat4_translate(0.04, 0.42, -1.08) @ mat4_euler(math.radians(32.0), math.radians(-10.0), math.radians(-14.0))
    parts = [
        ((0.36, 0.055, 0.68), (0.0, 0.0, 0.0),      (0.09, 0.10, 0.13), (0.0, 0.0, 0.0)),
        ((0.38, 0.035, 0.70), (0.0, 0.022, 0.0),    (0.15, 0.16, 0.21), (0.0, 0.0, 0.0)),
        ((0.31, 0.015, 0.61), (0.0, -0.028, 0.0),   (0.49, 0.83, 0.99), (0.56, 0.95, 1.14)),
        ((0.20, 0.012, 0.07), (-0.03, -0.036, 0.14), (0.88, 0.95, 1.00), (1.32, 1.42, 1.50)),
        ((0.18, 0.012, 0.07), ( 0.04, -0.036, 0.02), (0.75, 0.52, 0.99), (1.05, 0.72, 1.38)),
    ]
    return [(vao_m, vao_s, pm @ mat4_translate(*loc) @ mat4_scale(*sz), col, 0.35, 0.1, em, None, None, None, None, 0) for sz, loc, col, em in parts]


def _build_inline_camera_draws(vao_m, vao_s, rarm_m):
    parts = [
        ((1.0, 0.6, 0.65), (-0.3, 0.45, -1.15), (0.17, 0.18, 0.20), (0.0, 0.0, 0.0)),
        ((0.45, 0.45, 0.45), (-0.3, 0.9, -1.15), (0.07, 0.07, 0.07), (0.0, 0.0, 0.0)),
        ((0.3, 0.1, 0.18), (-0.55, 0.78, -0.8), (0.97, 0.98, 0.99), (0.58, 0.59, 0.60)),
    ]
    return [(vao_m, vao_s, rarm_m @ mat4_translate(*loc) @ mat4_scale(*sz), col, 0.35, 0.2, em, None, None, None, None, 0) for sz, loc, col, em in parts]


_PROPINFO_MOD = None
def _resolve_default_socket(kind, engine_dir="."):
    global _PROPINFO_MOD
    if _PROPINFO_MOD is None:
        _PROPINFO_MOD = False
        for rel in ("bounce/core", "core", "bounce"):
            p = os.path.join(engine_dir, rel)
            if os.path.isdir(p) and p not in sys.path:
                sys.path.insert(0, p)
        try:
            import propinfo as _pi
            _PROPINFO_MOD = _pi
        except Exception:
            _PROPINFO_MOD = False
    if _PROPINFO_MOD:
        try:
            meta = _PROPINFO_MOD.prop_meta(kind)
            if meta and meta.get("default_socket"):
                return str(meta["default_socket"])
        except Exception:
            pass
    kl = str(kind or "").lower()
    if any(w in kl for w in ("cd", "vinyl", "album", "record", "book", "laptop", "notebook", "box", "crate", "tray", "letter", "poster", "newspaper")):
        return "socket_two_hand"
    if any(w in kl for w in ("guitar", "bass", "ukulele")):
        return "socket_chest_diagonal"
    if any(w in kl for w in ("headphone", "mask", "hat", "crown")):
        return "socket_head"
    return "socket_hand_R"

def _measure_glb_bounds(glb_path):
    """Exact transformed (mins, maxs) of a GLB mesh via trimesh scene.bounds (matches proplib.measure_local_bbox)."""
    try:
        if trimesh is not None and os.path.isfile(glb_path):
            sc = trimesh.load(glb_path, force="scene")
            b = sc.bounds
            if b is not None and len(b) == 2:
                return ([float(b[0][0]), float(b[0][1]), float(b[0][2])],
                        [float(b[1][0]), float(b[1][1]), float(b[1][2])])
    except Exception:
        pass
    return None

def compute_socket_clearance(sock_name, prop_bbox, body_depth=1.0):
    pd = float(prop_bbox[1]) if (prop_bbox and len(prop_bbox) >= 2) else 0.35
    if sock_name in ("socket_two_hand", "socket_chest_diagonal"):
        return (0.0, body_depth * 0.5 + pd * 0.5 + 0.06, 0.0)
    if sock_name in ("socket_hand_R", "socket_hand_L"):
        sign = -1.0 if sock_name == "socket_hand_R" else 1.0
        return (sign * 0.08, pd * 0.5 + 0.06, 0.0)
    return (0.0, 0.0, 0.0)


def render_limitbreaker_v2(
    bake_path, out_path, glb_cache_dir, width=1080, height=1920,
    look_override=None, vo_wav=None, sheet_out=None,
    blur=0.5, dof=0.0, weather_mode="auto", frames_range=None, engine_dir=".", calib_path=None, calib_dict=None,
):
    data = json.loads(Path(bake_path).read_text(encoding="utf-8"))
    all_frames = data["frames"]
    fps = int(data.get("fps", 30))
    t0_seg = float(data.get("t0", 0.0))
    set_name = data.get("set", "baseplate")
    look_name = look_override or data.get("look") or "daylight"
    _calib = load_eevee_calib(calib_path=calib_path, calib_dict=calib_dict)
    look, static_lights, is_indoor = resolve_look_and_lights(set_name, look_name, glb_cache_dir, engine_dir=engine_dir, calib=_calib)
    weather_kind = resolve_weather(weather_mode, set_name, look_name, is_indoor)
    joint_order = data.get("joint_order", {})
    vo_env = load_vo_envelope(vo_wav, fps) if vo_wav else []

    look_key = look.get("look_key", look_name)
    rim_hex, rim_energy = RIM_PRESETS.get(look_key, ("#d8e8ff", 260.0))
    key_hex, key_energy = KEY_PRESETS.get(look_key, ("#fff4ea", 120.0))
    rim_col_lin = _srgb_to_lin(_hex_to_srgb(rim_hex))
    key_col_lin = _srgb_to_lin(_hex_to_srgb(key_hex))
    rim_pow = max(0.35, min(18.0, rim_energy * 0.048))
    key_pow = max(0.15, min(6.0, key_energy * 0.022))

    # Ambient + key luminance factor for scene-lit sv5 face quad
    amb_lum = 0.2126 * look["amb_col"][0] + 0.7152 * look["amb_col"][1] + 0.0722 * look["amb_col"][2]
    sun_lum = (0.2126 * look["sun_col"][0] + 0.7152 * look["sun_col"][1] + 0.0722 * look["sun_col"][2]) * look["sun_int"]
    face_bright = max(0.36, min(1.0, 0.32 + amb_lum * 1.4 + sun_lum * 0.55 + key_pow * 0.14))
    face_tint = (
        face_bright * (0.72 + 0.28 * key_col_lin[0]),
        face_bright * (0.72 + 0.28 * key_col_lin[1]),
        face_bright * (0.72 + 0.28 * key_col_lin[2]),
    )

    if frames_range:
        a, b = (int(frames_range[0]), int(frames_range[1])) if isinstance(frames_range, (tuple, list)) else [int(x) for x in str(frames_range).split("-")]
        render_indices = list(range(max(0, a - 1), min(len(all_frames), b)))
    else:
        render_indices = list(range(len(all_frames)))

    ctx = create_context()
    ctx.enable(moderngl.DEPTH_TEST)

    prog_sh = ctx.program(vertex_shader=SHADOW_VS, fragment_shader=SHADOW_FS)
    prog_vel = ctx.program(vertex_shader=VEL_VS, fragment_shader=VEL_FS)
    prog_vel_bg = ctx.program(vertex_shader=FS_VS, fragment_shader=VEL_BG_FS)
    prog_taa_real = ctx.program(vertex_shader=FS_VS, fragment_shader=TAA_RESOLVE_FS)
    prog_vel_mb = ctx.program(vertex_shader=FS_VS, fragment_shader=VEL_MB_FS)
    prog_main = ctx.program(vertex_shader=MAIN_VS, fragment_shader=MAIN_FS)
    prog_face = ctx.program(vertex_shader=FACE_VS, fragment_shader=FACE_FS)
    prog_weather = ctx.program(vertex_shader=QUAD_VS, fragment_shader=WEATHER_FS)
    prog_glint = ctx.program(vertex_shader=QUAD_VS, fragment_shader=GLINT_FS)
    prog_contact = ctx.program(vertex_shader=QUAD_VS, fragment_shader=CONTACT_FS)
    prog_sky = ctx.program(vertex_shader=FS_VS, fragment_shader=SKY_FS)
    prog_accum = ctx.program(vertex_shader=FS_VS, fragment_shader=ACCUM_FS)
    prog_kdown = ctx.program(vertex_shader=FS_VS, fragment_shader=KAWASE_DOWN_FS)
    prog_kup = ctx.program(vertex_shader=FS_VS, fragment_shader=KAWASE_UP_FS)
    prog_vol = ctx.program(vertex_shader=FS_VS, fragment_shader=VOLUMETRIC_FS)
    prog_vol_dn = ctx.program(vertex_shader=FS_VS, fragment_shader=VOL_DENOISE_FS)
    prog_comp = ctx.program(vertex_shader=FS_VS, fragment_shader=FINAL_COMP_FS)
    prog_fxaa = ctx.program(vertex_shader=FS_VS, fragment_shader=FXAA_FS)

    box_vbo = ctx.buffer(make_ccw_box().tobytes())
    vao_box_sh = ctx.vertex_array(prog_sh, [(box_vbo, "3f 20x", "in_pos")])
    vao_box_vel = ctx.vertex_array(prog_vel, [(box_vbo, "3f 20x", "in_pos")])
    vao_box_main = ctx.vertex_array(prog_main, [(box_vbo, "3f 3f 2f", "in_pos", "in_norm", "in_uv")])
    quad_vbo = ctx.buffer(make_face_quad().tobytes())
    face_vbo = ctx.buffer(make_curved_face_mesh().tobytes())
    vao_face = ctx.vertex_array(prog_face, [(face_vbo, "3f 2f", "in_pos", "in_uv")])
    vao_weather = ctx.vertex_array(prog_weather, [(quad_vbo, "3f 2f", "in_pos", "in_uv")])
    vao_glint = ctx.vertex_array(prog_glint, [(quad_vbo, "3f 2f", "in_pos", "in_uv")])
    floor_vbo = ctx.buffer(make_floor_quad().tobytes())
    vao_contact = ctx.vertex_array(prog_contact, [(floor_vbo, "3f 2f", "in_pos", "in_uv")])
    fs_vbo = ctx.buffer(np.array([-1.0, -1.0, 3.0, -1.0, -1.0, 3.0], dtype="f4").tobytes())
    vao_sky = ctx.vertex_array(prog_sky, [(fs_vbo, "2f", "in_pos")])
    vao_accum = ctx.vertex_array(prog_accum, [(fs_vbo, "2f", "in_pos")])
    vao_kdown = ctx.vertex_array(prog_kdown, [(fs_vbo, "2f", "in_pos")])
    vao_kup = ctx.vertex_array(prog_kup, [(fs_vbo, "2f", "in_pos")])
    vao_vol = ctx.vertex_array(prog_vol, [(fs_vbo, "2f", "in_pos")])
    vao_vol_dn = ctx.vertex_array(prog_vol_dn, [(fs_vbo, "2f", "in_pos")])
    vao_comp = ctx.vertex_array(prog_comp, [(fs_vbo, "2f", "in_pos")])
    vao_fxaa = ctx.vertex_array(prog_fxaa, [(fs_vbo, "2f", "in_pos")])
    vao_vel_bg = ctx.vertex_array(prog_vel_bg, [(fs_vbo, "2f", "in_pos")])
    vao_taa_real = ctx.vertex_array(prog_taa_real, [(fs_vbo, "2f", "in_pos")])
    vao_vel_mb = ctx.vertex_array(prog_vel_mb, [(fs_vbo, "2f", "in_pos")])

    set_prims, _ = load_glb_primitives(ctx, prog_main, prog_sh, os.path.join(glb_cache_dir, "sets", f"{set_name}.glb"))
    vao_set_sh_merged, vao_set_vel_merged = _build_merged_shadow_vao(ctx, prog_sh, set_prims, prog_vel=prog_vel) if set_prims else (None, None)
    prop_glbs = {}
    props_dir = os.path.join(glb_cache_dir, "props")
    if os.path.isdir(props_dir):
        for fn in os.listdir(props_dir):
            if fn.endswith(".glb"):
                stem = fn[:-4]
                prims, _ = load_glb_primitives(ctx, prog_main, prog_sh, os.path.join(props_dir, fn))
                vao_p_sh, vao_p_vel = _build_merged_shadow_vao(ctx, prog_sh, prims, prog_vel=prog_vel)
                meta_j = os.path.join(props_dir, f"{stem}.json")
                bbox = [0.5, 0.35, 0.5]
                if os.path.isfile(meta_j):
                    try: bbox = json.loads(Path(meta_j).read_text(encoding="utf-8")).get("bbox", bbox)
                    except Exception: pass
                pbounds = _measure_glb_bounds(os.path.join(props_dir, fn))
                prop_glbs[stem] = {"prims": prims, "vao_sh_merged": vao_p_sh, "vao_vel_merged": vao_p_vel, "bbox": bbox, "bounds": pbounds}

    avatar_glbs = {}
    for role, av_name in (data.get("actors") or {}).items():
        meta_p = os.path.join(glb_cache_dir, "avatars", av_name, "rig_meta.json")
        if os.path.isfile(meta_p):
            meta = json.loads(Path(meta_p).read_text(encoding="utf-8"))
            piv_map = extract_joint_pivots(meta)
            parts = {}
            parts_sh = {}
            parts_vel = {}
            head_bounds = None
            for pname, fname in meta.get("parts", {}).items():
                off = piv_map.get(pname) or DEFAULT_R6_PIVOTS.get(pname, (0.0, 0.0, 0.0))
                gp = os.path.join(glb_cache_dir, "avatars", av_name, fname)
                prims, hb = load_glb_primitives(ctx, prog_main, prog_sh, gp, pivot_offset=off, part_name=pname)
                parts[pname] = prims
                parts_sh[pname], parts_vel[pname] = _build_merged_shadow_vao(ctx, prog_sh, prims, prog_vel=prog_vel)
                if pname == "Head" and hb is not None:
                    head_bounds = hb
            avatar_glbs[role] = {"parts": parts, "parts_sh": parts_sh, "parts_vel": parts_vel, "meta": meta, "pivots": piv_map, "head_bounds": head_bounds}

    print(f"[GLB v2.5] Set '{set_name}': {len(set_prims)} meshes, {len(static_lights)} set lights (top 4 omni-shadowed) + SSR/HBAO | Props: {len(prop_glbs)} | Avatars: {list(avatar_glbs.keys())} | Weather: {weather_kind}")

    weather_particles = []
    if weather_kind:
        rng = random.Random(42)
        ws = WEATHER_PRESETS[weather_kind]
        for _ in range(ws["count"]):
            weather_particles.append((rng.uniform(-9.0, 9.0), rng.uniform(7.0, 18.0), rng.uniform(-3.0, 9.0), rng.uniform(0.0, 6.28)))

    sh_depth = ctx.depth_texture((2048, 2048))
    sh_depth.compare_func = ""
    sh_depth.filter = (moderngl.NEAREST, moderngl.NEAREST)
    sh_depth.repeat_x = False; sh_depth.repeat_y = False
    fbo_sh = ctx.framebuffer(depth_attachment=sh_depth)

    # v2.8.0 / v5.2 PCSS: 6x4 omni point-light shadow atlas (raw depth for blocker search + contact-hardening penumbra)
    PT_SH_TILE = 384
    pt_sh_depth = ctx.depth_texture((PT_SH_TILE * 6, PT_SH_TILE * 4))
    pt_sh_depth.compare_func = ""
    pt_sh_depth.filter = (moderngl.NEAREST, moderngl.NEAREST)
    pt_sh_depth.repeat_x = False; pt_sh_depth.repeat_y = False
    fbo_pt_sh = ctx.framebuffer(depth_attachment=pt_sh_depth)
    # v5.1 Lossless Speedup: Static set omni-shadow depth cache via 1-quad GPU depth copy (100% bit-exact)
    pt_sh_depth_static = ctx.depth_texture((PT_SH_TILE * 6, PT_SH_TILE * 4))
    pt_sh_depth_static.compare_func = ""
    pt_sh_depth_static.filter = (moderngl.NEAREST, moderngl.NEAREST)
    pt_sh_depth_static.repeat_x = False; pt_sh_depth_static.repeat_y = False
    fbo_pt_sh_static = ctx.framebuffer(depth_attachment=pt_sh_depth_static)
    prog_depth_copy = ctx.program(
        vertex_shader=FS_VS,
        fragment_shader="#version 330\nin vec2 v_uv;\nuniform sampler2D u_depth;\nvoid main(){ gl_FragDepth = texture(u_depth, v_uv).r; }\n",
    )
    vao_depth_copy = ctx.vertex_array(prog_depth_copy, [(fs_vbo, "2f", "in_pos")])
    prog_depth_copy["u_depth"].value = 0
    _static_pt_cache = {"key": None, "vps_t": [np.eye(4, dtype="f4") for _ in range(24)], "vps_bytes": [None] * 24}
    pt_proj_90 = mat4_perspective(90.0, 1.0, 0.22, 42.0)
    PT_FACE_DIRS = (
        np.array([ 1.0,  0.0,  0.0], dtype="f4"),
        np.array([-1.0,  0.0,  0.0], dtype="f4"),
        np.array([ 0.0,  1.0,  0.0], dtype="f4"),
        np.array([ 0.0, -1.0,  0.0], dtype="f4"),
        np.array([ 0.0,  0.0,  1.0], dtype="f4"),
        np.array([ 0.0,  0.0, -1.0], dtype="f4"),
    )

    msaa_samples = 8
    try:
        msaa_col = ctx.renderbuffer((width, height), 4, samples=msaa_samples, dtype="f2")
        msaa_dep = ctx.depth_renderbuffer((width, height), samples=msaa_samples)
        fbo_msaa = ctx.framebuffer(color_attachments=[msaa_col], depth_attachment=msaa_dep)
    except Exception:
        msaa_samples = 4
        msaa_col = ctx.renderbuffer((width, height), 4, samples=msaa_samples, dtype="f2")
        msaa_dep = ctx.depth_renderbuffer((width, height), samples=msaa_samples)
        fbo_msaa = ctx.framebuffer(color_attachments=[msaa_col], depth_attachment=msaa_dep)

    scene_tex0 = ctx.texture((width, height), 4, dtype="f2")
    scene_depth0 = ctx.depth_texture((width, height))
    fbo_res0 = ctx.framebuffer(color_attachments=[scene_tex0], depth_attachment=scene_depth0)

    scene_tex1 = ctx.texture((width, height), 4, dtype="f2")
    scene_depth1 = ctx.depth_texture((width, height))
    fbo_res1 = ctx.framebuffer(color_attachments=[scene_tex1], depth_attachment=scene_depth1)

    accum_tex = ctx.texture((width, height), 4, dtype="f2")
    fbo_accum = ctx.framebuffer(color_attachments=[accum_tex])
    taa_tex = ctx.texture((width, height), 4, dtype="f2")
    fbo_taa = ctx.framebuffer(color_attachments=[taa_tex])
    taa_tmp_tex = ctx.texture((width, height), 4, dtype="f2")
    taa_tmp_dep = ctx.depth_texture((width, height))
    fbo_taa_tmp = ctx.framebuffer(color_attachments=[taa_tmp_tex], depth_attachment=taa_tmp_dep)
    vel_tex = ctx.texture((width, height), 2, dtype="f2")
    vel_tex.filter = (moderngl.NEAREST, moderngl.NEAREST); vel_tex.repeat_x = False; vel_tex.repeat_y = False
    vel_dep = ctx.depth_renderbuffer((width, height))
    fbo_vel = ctx.framebuffer(color_attachments=[vel_tex], depth_attachment=vel_dep)
    taa_hist_tex = ctx.texture((width, height), 4, dtype="f2")
    taa_hist_tex.filter = (moderngl.LINEAR, moderngl.LINEAR); taa_hist_tex.repeat_x = False; taa_hist_tex.repeat_y = False
    fbo_taa_hist = ctx.framebuffer(color_attachments=[taa_hist_tex])
    taa_out_tex = ctx.texture((width, height), 4, dtype="f2")
    taa_out_tex.filter = (moderngl.LINEAR, moderngl.LINEAR); taa_out_tex.repeat_x = False; taa_out_tex.repeat_y = False
    fbo_taa_out = ctx.framebuffer(color_attachments=[taa_out_tex])
    prog_taa_real["u_curr"].value = 0
    prog_taa_real["u_hist"].value = 1
    prog_taa_real["u_vel"].value = 2
    prog_taa_real["u_texel"].value = (1.0 / float(width), 1.0 / float(height))
    prog_vel_mb["u_tex"].value = 0
    prog_vel_mb["u_vel"].value = 1
    prog_vel_mb["u_depth"].value = 2
    _use_vel_mb = (os.environ.get("AXLGL_VEL_MB", "1").strip() != "0")
    if _use_vel_mb:
        print(f"[VEL/TAA v5.5] RG16F velocity buffer + 1-pass Real TAA + 16-tap motion blur ON (single-frame/cut TAA={os.environ.get('AXLGL_TAA','4')})")
    _vel_state = {"prev_vp_b": None, "prev_cam_pos": None, "prev_cut": None, "prev_models": {}, "hist_valid": False}
    _last_vel_draws = []
    prog_taa_add = ctx.program(
        vertex_shader=FS_VS,
        fragment_shader="#version 330\nin vec2 v_uv; out vec4 f_color; uniform sampler2D u_tex; uniform float u_w; void main(){ f_color = vec4(texture(u_tex, v_uv).rgb * u_w, 1.0); }\n",
    )
    vao_taa_add = ctx.vertex_array(prog_taa_add, [(fs_vbo, "2f", "in_pos")])
    _taa_n = max(1, min(8, int(os.environ.get("AXLGL_TAA", "4"))))
    _halton_pts = [
        (0.0, 0.0),
        (0.25, -0.1667),
        (-0.25, 0.1667),
        (0.125, -0.3889),
        (-0.375, -0.0556),
        (0.375, 0.2778),
        (-0.125, -0.2778),
        (0.0625, 0.3889),
    ]

    bloom_sizes = [(width // 2, height // 2), (width // 4, height // 4), (width // 8, height // 8), (width // 16, height // 16), (max(16, width // 32), max(16, height // 32))]
    bloom_texs = [ctx.texture(sz, 4, dtype="f2") for sz in bloom_sizes]
    for bt in bloom_texs: bt.repeat_x = False; bt.repeat_y = False
    bloom_fbos = [ctx.framebuffer(color_attachments=[bt]) for bt in bloom_texs]
    vol_w, vol_h = max(2, width // 2), max(2, height // 2)
    vol_tex0 = ctx.texture((vol_w, vol_h), 4, dtype="f2")
    vol_tex0.filter = (moderngl.LINEAR, moderngl.LINEAR); vol_tex0.repeat_x = False; vol_tex0.repeat_y = False
    fbo_vol0 = ctx.framebuffer(color_attachments=[vol_tex0])
    vol_tex1 = ctx.texture((vol_w, vol_h), 4, dtype="f2")
    vol_tex1.filter = (moderngl.LINEAR, moderngl.LINEAR); vol_tex1.repeat_x = False; vol_tex1.repeat_y = False
    fbo_vol1 = ctx.framebuffer(color_attachments=[vol_tex1])
    comp_tex = ctx.texture((width, height), 3)
    comp_tex.repeat_x = False; comp_tex.repeat_y = False
    fbo_comp = ctx.framebuffer(color_attachments=[comp_tex])
    fbo_final = ctx.framebuffer(color_attachments=[ctx.texture((width, height), 3)])

    face_cache = {}
    def get_face_tex(emo, blink_amt, mouth_open, eo):
        bq = round(max(0.0, min(1.0, float(blink_amt))) * 4) / 4.0
        mq = round(max(0.0, min(1.0, float(mouth_open))) * 3) / 3.0
        pxq = round(max(-0.04, min(0.04, float(eo[0]))) * 50) / 50.0
        pyq = round(max(-0.04, min(0.04, float(eo[1]))) * 50) / 50.0
        key = ((emo or "neutral").lower(), bq, mq, pxq, pyq)
        if key not in face_cache:
            im = render_sv5_face_rgba(*key, transparent_bg=True)
            arr = np.asarray(im, dtype=np.float32) / 255.0
            # Premultiply RGB by alpha so bilinear/mipmap filtering NEVER bleeds transparent black halos
            arr[..., :3] *= arr[..., 3:4]
            pm_bytes = np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8).tobytes()
            tex = ctx.texture(im.size, 4, pm_bytes)
            tex.repeat_x = False
            tex.repeat_y = False
            try:
                tex.anisotropy = 8.0
            except Exception:
                pass
            tex.build_mipmaps()
            face_cache[key] = tex
        return face_cache[key]

    head_face_cache = {}
    def get_head_face_tex(emo, blink_amt, mouth_open, eo):
        bq = round(max(0.0, min(1.0, float(blink_amt))) * 4) / 4.0
        mq = round(max(0.0, min(1.0, float(mouth_open))) * 3) / 3.0
        pxq = round(max(-0.04, min(0.04, float(eo[0]))) * 50) / 50.0
        pyq = round(max(-0.04, min(0.04, float(eo[1]))) * 50) / 50.0
        key = ((emo or "neutral").lower(), bq, mq, pxq, pyq)
        if key not in head_face_cache:
            # Composite face directly over SKIN_SRGB_255 (exact rbx_import.head_material MixRGBA)
            # render_sv5_face_rgba already applies FLIP_TOP_BOTTOM for OpenGL UVMap — do NOT double-flip!
            im = render_sv5_face_rgba(*key, transparent_bg=False).convert("RGBA")
            tex = ctx.texture(im.size, 4, im.tobytes())
            tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
            tex.repeat_x = False
            tex.repeat_y = False
            try:
                tex.anisotropy = 8.0
            except Exception:
                pass
            tex.build_mipmaps()
            head_face_cache[key] = tex
        return head_face_cache[key]

    out_low = str(out_path).lower()
    is_png_out = out_low.endswith(".png")
    is_mp4_out = out_low.endswith((".mp4", ".mov", ".mkv"))
    is_dir_out = (not is_png_out) and (not is_mp4_out)
    png_pool = None; png_futs = []
    if is_dir_out:
        os.makedirs(out_path, exist_ok=True)
        png_pool = ThreadPoolExecutor(max_workers=min(8, max(4, os.cpu_count() or 4)))
    _pipe_vflip = (os.environ.get("AXLGL_PIPE_VFLIP", "1").strip() != "0") and is_mp4_out
    _pipe_async = (os.environ.get("AXLGL_PIPE_ASYNC", "1").strip() != "0") and is_mp4_out
    ff = None; pipe_writer = None; codec = "png_dir" if is_dir_out else "png"
    if is_mp4_out:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        ff_cmd, codec = _build_ffmpeg_pipe_cmd(out_path, width, height, fps, vo_wav=vo_wav, gpu_vflip=_pipe_vflip)
        ff = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        if _pipe_async:
            pipe_writer = _AsyncPipeWriter(ff)
        _cq_v = os.environ.get("AXLGL_NVENC_CQ", "14").strip()
        _crf_v = os.environ.get("AXLGL_X264_CRF", "12").strip()
        print(f"[PIPE v5.6] Direct FFmpeg pipe ON | codec={codec} | gpu_vflip={int(_pipe_vflip)} | async={int(_pipe_async)} | cq={_cq_v}/crf={_crf_v}")

    sdir = np.array(look["sun_dir"], dtype="f4"); sdir = sdir / max(1e-6, np.linalg.norm(sdir))
    prog_sky["u_top"].value = look["sky_top"]
    prog_sky["u_bot"].value = look["sky_bot"]
    # Dual-color sky/ground hemisphere ambient derived from color-world palette
    amb_base = np.array(look["amb_col"], dtype="f4")
    sky_top = np.array(look["sky_top"], dtype="f4")
    _lk_low_rb = (look_name or "").strip().lower()
    _is_explicit_warm_rb = any(k in _lk_low_rb for k in ("warm", "studio", "daylight", "golden", "sunset"))
    _is_dark_look = (not _is_explicit_warm_rb) and any(k in _lk_low_rb or k in (set_name or "").lower() for k in DARK_LOOK_KEYS)
    cool_fill = np.array([0.008, 0.009, 0.012], dtype="f4") if (is_indoor and not _is_dark_look) else np.array([0.010, 0.012, 0.016], dtype="f4")
    _is_twi = any(k in (look_name or "").lower() or k in (set_name or "").lower() for k in TWILIGHT_LOOK_KEYS)
    _sky_add = 0.06 if (is_indoor or _is_dark_look or _is_twi) else 0.18
    _amb_mul = 1.02 if (is_indoor or _is_dark_look or _is_twi) else 1.35
    amb_sky = tuple(np.clip(amb_base * _amb_mul + sky_top * _sky_add + cool_fill * (0.12 if (_is_dark_look or _is_twi) else 0.70), 0.004, 1.4).tolist())
    amb_gnd = tuple(np.clip(amb_base * (0.65 if (_is_dark_look or _is_twi) else 0.85) + np.array([0.003, 0.004, 0.008], dtype="f4"), 0.004, 1.0).tolist())

    prog_main["u_sun_dir"].value = tuple(sdir.tolist())
    prog_main["u_sun_col"].value = look["sun_col"]
    prog_main["u_sun_int"].value = look["sun_int"]
    prog_main["u_amb_sky"].value = amb_sky
    prog_main["u_amb_gnd"].value = amb_gnd
    _sh_enabled = (os.environ.get("AXLGL_SH", "1").strip() != "0")
    _sh_l2 = look.get("sh_l2") if _sh_enabled else None
    if _sh_l2 is not None:
        _sh_blend = float(os.environ.get("AXLGL_SH_BLEND", "0.75"))
        _sh_scale = float(os.environ.get("AXLGL_SH_SCALE", "1.0"))
        prog_main["u_use_sh"].value = 1
        prog_main["u_sh_blend"].value = _sh_blend
        prog_main["u_sh_scale"].value = _sh_scale
        prog_main["u_sh"].value = [tuple(r) for r in _sh_l2]
        print(f"[SH v5.3.1] Active L2 probe '{set_name}:{look.get('sh_source')}' | L0_irr={tuple(round(c * 0.282095, 3) for c in _sh_l2[0])} | blend={_sh_blend:.2f} scale={_sh_scale:.2f}")
    else:
        prog_main["u_use_sh"].value = 0
        prog_main["u_sh_blend"].value = 0.0
        prog_main["u_sh_scale"].value = 1.0
        prog_main["u_sh"].value = [(0.0, 0.0, 0.0)] * 9
    _cp = _get_calib_params(_calib, look.get("look_key", look_name), set_name)
    _is_twilight_look = any(k in (look.get("look_key", "") or "").lower() or k in (set_name or "").lower() for k in TWILIGHT_LOOK_KEYS)
    _stud_env = os.environ.get("AXLGL_STUDS", "auto").strip().lower()
    _stud_val = 1.0 if (_stud_env == "1" or (_stud_env == "auto" and "baseplate" in (set_name or "").lower())) else 0.0
    _fog_max = float(_cp.get("fog_max", 0.48 if _is_twilight_look else 0.42))
    _fog_start = float(_cp.get("fog_start", 14.0 if _is_twilight_look else 22.0))
    _fog_range = float(_cp.get("fog_range", 48.0 if _is_twilight_look else 68.0))
    prog_main["u_haze_col"].value = look["haze_col"]
    prog_main["u_stud_str"].value = _stud_val
    prog_main["u_fog_params"].value = (_fog_start, _fog_range, _fog_max)
    prog_main["u_shadow_map"].value = 0
    prog_main["u_albedo_tex"].value = 1
    prog_main["u_norm_tex"].value = 2
    prog_main["u_emit_tex"].value = 3
    prog_main["u_mr_tex"].value = 4
    prog_main["u_pt_shadow_atlas"].value = 10

    prog_face["u_shadow_map"].value = 0
    prog_face["u_face_tex"].value = 5
    prog_face["u_face_tint"].value = face_tint
    prog_face["u_sun_dir"].value = tuple(sdir.tolist())
    prog_face["u_sun_col"].value = look["sun_col"]
    prog_face["u_sun_int"].value = look["sun_int"]
    prog_face["u_amb_sky"].value = amb_sky
    prog_face["u_amb_gnd"].value = amb_gnd

    tm_env = os.environ.get("LB_TONEMAP", "standard").strip().lower()
    tm_mode = {"agx": 0, "aces": 1, "standard": 2}.get(tm_env, 0)
    vig_map = {"midnight": 0.16, "blue_bedroom": 0.15, "night": 0.16, "lamp_night": 0.18,
               "pink_sunset": 0.12, "warm_studio": 0.10, "daylight": 0.06, "day": 0.06}
    _vig_env = os.environ.get("LB_VIGNETTE", "auto").strip().lower()
    if _vig_env in ("auto", ""):
        vig_val = round(0.60 * vig_map.get(look_key, 0.08), 3)
    else:
        vig_val = float(_vig_env)

    # v2.9.2: Derive indoor rim color from the ACTUAL room lamps (static_lights) so warm rooms never get blue rim
    _hero_rim_scale = float(os.environ.get("LB_HERO_RIM", "1.0"))
    if static_lights:
        _wsum = sum(max(0.01, float(lpw)) for (_, _, lpw) in static_lights)
        _rc = [sum(float(lc[c]) * max(0.01, float(lpw)) for (_, lc, lpw) in static_lights) / _wsum for c in range(3)]
        _rmax = max(_rc[0], _rc[1], _rc[2], 1e-4)
        _room_rim_col = tuple(min(1.0, v / _rmax) for v in _rc)
        _eff_rim_col = tuple(0.75 * _room_rim_col[c] + 0.25 * 1.0 for c in range(3))
        _hero_rim_base = 0.26 * _hero_rim_scale
    else:
        _eff_rim_col = rim_col_lin
        _hero_rim_base = max(0.18, min(0.58, (rim_energy / 360.0) * 0.42)) * _hero_rim_scale
    prog_main["u_hero_rim_col"].value = _eff_rim_col
    prog_main["u_hero_rim_str"].value = _hero_rim_base
    prog_main["u_hero_rim_dir"].value = (0.35, -0.75, 0.55)
    _dof_scale = float(os.environ.get("LB_DOF_SCALE", "1.0")) * float(_cp.get("dof_mult", 1.65 if _is_twilight_look else 1.10)) * (width / 1080.0)
    _hero_key_mult = float(_cp.get("hero_key_mult", 0.32 if (_is_twilight_look or _is_dark_look) else 0.85))
    _exp_base = float(os.environ.get("LB_EXPOSURE", str(look.get("exposure", 0.0)))) + float(_cp.get("exposure_bias", 0.0))

    prog_comp["u_scene"].value = 6
    prog_comp["u_depth"].value = 7
    prog_vol["u_shadow_map"].value = 0
    prog_vol["u_depth"].value = 7
    prog_vol["u_pt_shadow_atlas"].value = 10
    prog_vol["u_sun_dir"].value = tuple(sdir.tolist())
    prog_vol["u_sun_col"].value = look["sun_col"]
    prog_vol["u_sun_int"].value = look["sun_int"]
    prog_vol_dn["u_vol_tex"].value = 0
    prog_vol_dn["u_depth"].value = 7
    _vol_mult = max(0.0, float(os.environ.get("AXLGL_VOLUMETRIC", "1.0")))
    _vol_base = 0.032 if weather_kind in ("rain", "snow", "motes") else (0.022 if is_indoor else 0.016)
    _vol_density = _vol_base * _vol_mult
    if _vol_mult > 0.0005:
        print(f"[VOL v5.4] Half-res {vol_w}x{vol_h} shadow-mapped beams ON | density={_vol_density:.4f} (mult={_vol_mult:.2f})")
    _last_vol_state = {}
    prog_comp["u_bloom"].value = 8
    prog_comp["u_vol"].value = 11
    prog_comp["u_vol_str"].value = 0.0
    prog_comp["u_bloom_str"].value = look["bloom"]
    prog_comp["u_exposure"].value = _exp_base
    prog_comp["u_sat"].value = float(look.get("sat", 1.08)) * float(_cp.get("sat_mult", 1.0))
    prog_comp["u_contrast"].value = float(look.get("contrast", 0.05)) + float(_cp.get("contrast_bias", 0.0))
    prog_comp["u_lift"].value = tuple(float(v) for v in look.get("lift", (0.0, 0.0, 0.0)))
    prog_comp["u_tonemap_mode"].value = tm_mode
    prog_comp["u_vignette"].value = vig_val
    prog_comp["u_texel"].value = (1.0 / width, 1.0 / height)
    prog_comp["u_sun_uv"].value = (0.5, 0.82)
    prog_comp["u_godrays_str"].value = float(os.environ.get("AXLGL_GODRAYS", "0.0"))
    prog_comp["u_sky_top"].value = look["sky_top"]
    prog_comp["u_sky_bot"].value = look["sky_bot"]
    prog_comp["u_ssgi_str"].value = float(os.environ.get("AXLGL_SSGI", "0.24"))
    prog_comp["u_sun_dir"].value = tuple(sdir.tolist())
    prog_fxaa["u_tex"].value = 9
    prog_fxaa["u_texel"].value = (1.0 / width, 1.0 / height)
    prog_fxaa["u_vflip"].value = 1 if _pipe_vflip else 0
    prog_comp["u_dof_strength"].value = 0.0 if dof < 0 else (3.6 if dof == 0 else max(0.5, min(6.0, 12.0 / max(1.4, dof))))

    actor_colors = [(0.22, 0.52, 0.92), (0.88, 0.36, 0.54), (0.28, 0.74, 0.52), (0.72, 0.48, 0.90)]
    static_props = data.get("props", [])
    held_props_map = data.get("held") or data.get("held_props") or data.get("actor_props") or {}
    effects_list = data.get("effects") or []
    sample_indices = set(np.linspace(0, max(0, len(render_indices) - 1), 4, dtype=int).tolist())
    sample_imgs = []

    _IDENT_MAT = mat4_identity()
    _IDENT_BYTES = _IDENT_MAT.T.tobytes()
    _FALLBACK_FLOOR_MAT = mat4_translate(0, 0, -0.25) @ mat4_scale(36.0, 36.0, 0.5)
    _FALLBACK_FLOOR_BYTES = _FALLBACK_FLOOR_MAT.T.tobytes()
    _u_sh_vp = prog_sh["u_light_vp"]
    _u_sh_model = prog_sh["u_model"]
    _u_main_model = prog_main["u_model"]
    _u_main_color = prog_main["u_color"]
    _u_main_rough = prog_main["u_rough"]
    _u_main_metal = prog_main["u_metal"]
    _u_main_emit = prog_main["u_emit_col"]
    _u_main_is_set = prog_main["u_is_set"]
    _u_main_use_tex = prog_main["u_use_tex"]
    _u_main_use_norm = prog_main["u_use_norm"]
    _u_main_use_emit = prog_main["u_use_emit"]
    _u_main_use_mr = prog_main["u_use_mr"]
    _share_mb_shadows = (os.environ.get("AXLGL_SHARE_MB_SHADOWS", "0") == "1")

    def _render_substep(fr, t_now, target_fbo, reuse_shadows=False, taa_override=None, jitter_idx=0, collect_vel=False):
        c = fr["cam"]
        cam_pos = np.array(c["pos"], dtype="f4"); cam_tgt = np.array(c["target"], dtype="f4")
        focus_dist = float(np.linalg.norm(cam_pos - cam_tgt))
        cam_sy = float(os.environ.get("CAM_SHIFT_Y", "-0.11"))
        vp = mat4_perspective(c.get("fov", 36.0), width / float(height), 0.1, 5000.0, c.get("sx", 0.0), c.get("sy", 0.0) + cam_sy) @ mat4_look_at(cam_pos, cam_tgt, c.get("roll", 0.0))
        try:
            inv_vp = np.linalg.inv(vp).astype("f4")
        except Exception:
            inv_vp = mat4_identity()
        sh_span = max(8.5, min(14.0, focus_dist * 0.85))
        light_vp = mat4_ortho(-sh_span, sh_span, -sh_span, sh_span, 1.0, 60.0) @ mat4_look_at(cam_tgt + sdir * 22.0, cam_tgt)

        # Camera basis for billboards (weather, eye glint)
        fwd = cam_tgt - cam_pos; fwd = fwd / max(1e-6, np.linalg.norm(fwd))
        up_w = np.array([0.0, 0.0, 1.0], dtype="f4")
        right = np.cross(fwd, up_w); right = right / max(1e-6, np.linalg.norm(right))
        cam_up = np.cross(right, fwd)
        bb_rot = np.eye(4, dtype="f4")
        bb_rot[:3, 0] = -right; bb_rot[:3, 1] = -fwd; bb_rot[:3, 2] = cam_up

        draws = []
        sh_draws_static = []
        sh_draws_dyn = []
        vel_draws = []
        face_draws = []
        contact_draws = []
        glint_draws = []

        if set_prims:
            if vao_set_sh_merged is not None:
                sh_draws_static.append((vao_set_sh_merged, _IDENT_BYTES))
            if collect_vel and vao_set_vel_merged is not None:
                vel_draws.append((vao_set_vel_merged, "__set__", _IDENT_BYTES))
            for sp in set_prims:
                draws.append((sp["vao_main"], sp["vao_sh"], _IDENT_BYTES, sp["color"], sp["rough"], sp["metal"], sp["emit_col"], sp["tex"], sp["norm_tex"], sp["emit_tex"], sp["mr_tex"], 1))
        else:
            sh_draws_static.append((vao_box_sh, _FALLBACK_FLOOR_BYTES))
            if collect_vel:
                vel_draws.append((vao_box_vel, "__floor__", _FALLBACK_FLOOR_BYTES))
            draws.append((vao_box_main, vao_box_sh, _FALLBACK_FLOOR_BYTES, (0.30, 0.32, 0.36), 0.78, 0.0, (0,0,0), None, None, None, None, 1))

        fr_props = fr.get("props", {})
        for idx_p, p in enumerate(static_props):
            pname = p.get("name") or f"prop_{idx_p}"
            ov = fr_props.get(pname, {}) if isinstance(fr_props, dict) else {}
            if not ov.get("vis", p.get("vis", True)): continue
            if "t0" in p and t_now < float(p["t0"]): continue
            if "t1" in p and t_now > float(p["t1"]): continue
            px, py, pz = ov.get("pos", p.get("pos", [0, 0, 0]))
            sc = float(ov.get("scale", p.get("scale", 1.0)))
            rot_v = ov.get("rot", p.get("rot", None))
            if rot_v and len(rot_v) >= 3:
                rot_m = mat4_euler(*(math.radians(float(a)) for a in rot_v[:3]))
            else:
                rot_m = mat4_rot_z(math.radians(float(ov.get("yaw", p.get("yaw", 0.0)))))
            safe_k = str(p.get("prop") or p.get("item") or p.get("kind") or "").replace("/", "_").replace(" ", "_")
            if safe_k in prop_glbs:
                pm_b = (mat4_translate(px, py, pz) @ rot_m @ mat4_scale(sc, sc, sc)).T.tobytes()
                _psh = prop_glbs[safe_k].get("vao_sh_merged")
                if _psh is not None:
                    sh_draws_dyn.append((_psh, pm_b))
                if collect_vel and prop_glbs[safe_k].get("vao_vel_merged") is not None:
                    vel_draws.append((prop_glbs[safe_k]["vao_vel_merged"], f"prop:{pname}", pm_b))
                for pp in prop_glbs[safe_k]["prims"]:
                    draws.append((pp["vao_main"], pp["vao_sh"], pm_b, pp["color"], pp["rough"], pp["metal"], pp["emit_col"], pp["tex"], pp["norm_tex"], pp["emit_tex"], pp["mr_tex"], 0))

        # Dynamic per-actor HERO_RIMS & HERO_KEYS (up to 4 dynamic lights appended to static_lights)
        frame_lights = list(static_lights[:8])
        actor_head_world = {}

        for ai, (aname, st) in enumerate(fr.get("actors", {}).items()):
            if not st.get("vis", True): continue
            lx, ly, lz = st["loc"]
            root_m = mat4_translate(lx, ly, lz) @ mat4_rot_z(float(st.get("yaw", 0.0)))
            j = st.get("joints", {})

            # Soft contact shadow disc planted under feet
            if lz > -0.15:
                contact_draws.append(mat4_translate(lx, ly, max(0.015, lz + 0.015)) @ mat4_scale(2.7, 2.0, 1.0))

            # v2.8.4: Subtle hero sky-fill key & cool rim (matches EEVEE character separation & skin brightness without muddying clothes)
            if (not aname.startswith(("extra_", "crowd_"))) and len(frame_lights) + 2 <= 12:
                ap = np.array([lx, ly, lz + 3.5], dtype="f4")
                back = np.array([ap[0] - cam_pos[0], ap[1] - cam_pos[1], 0.0], dtype="f4")
                blen = float(np.linalg.norm(back))
                back = back / blen if blen > 1e-4 else np.array([0.0, -1.0, 0.0], dtype="f4")
                side = np.array([-back[1], back[0], 0.0], dtype="f4")
                rpos = ap + back * 3.1 + side * 1.1 + np.array([0.0, 0.0, 1.5], dtype="f4")
                kpos = ap - back * 3.4 - side * 1.6 + np.array([0.0, 0.0, 1.4], dtype="f4")
                if static_lights:
                    # v4.5: Upper-chest studio softbox (lz+3.3) illuminates beanie knit, hoodie & white shoes evenly (softened on face in shader)
                    front_fill_pos = ap - back * 3.4 - side * 1.0 + np.array([0.0, 0.0, -0.2], dtype="f4")
                    if "den" in (set_name or "").lower():
                        soft_sky_fill = (1.00, 0.89, 0.76)
                        ff_pow = key_pow * 2.65 * _hero_key_mult
                    elif _is_twilight_look or _is_dark_look:
                        soft_sky_fill = key_col_lin
                        ff_pow = key_pow * 1.55 * _hero_key_mult
                    else:
                        soft_sky_fill = tuple(0.65 * (1.00, 0.94, 0.86)[c] + 0.35 * key_col_lin[c] for c in range(3))
                        ff_pow = key_pow * 2.60 * _hero_key_mult
                    if ff_pow > 0.02:
                        frame_lights.append((tuple(front_fill_pos.tolist()), soft_sky_fill, ff_pow))
                else:
                    frame_lights.append((tuple(rpos.tolist()), rim_col_lin, rim_pow))
                    frame_lights.append((tuple(kpos.tolist()), key_col_lin, key_pow * _hero_key_mult))

            fn, fn_base = st.get("face"), st.get("face_base") or st.get("face")
            is_talk = (fn == "talk" or fn_base == "talk")
            if is_talk and vo_env:
                g_idx = max(0, min(len(vo_env) - 1, int(round((t0_seg + max(0.0, t_now)) * fps))))
                m_open = vo_env[g_idx]
            else:
                m_open = (0.45 + 0.35 * math.sin(t_now * 17.0) if is_talk else 0.0)
            emo = fn_base if (fn_base and fn_base not in ("blink", "talk")) else (fn if fn not in ("blink", "talk") else "neutral")
            ftex = get_face_tex(emo, st.get("blink_amt", 1.0 if fn == "blink" else 0.0), m_open, st.get("eye_offset") or (0.0, 0.0))

            piv_map = avatar_glbs[aname]["pivots"] if aname in avatar_glbs else DEFAULT_R6_PIVOTS
            body_depth = float(avatar_glbs[aname]["meta"].get("body_depth", 1.0)) if aname in avatar_glbs else 1.0
            part_xfs = compute_bone_transforms(root_m, j, joint_order, piv_map)
            head_m, rarm_m = part_xfs["Head"], part_xfs["Right Arm"]
            actor_head_world[aname] = (head_m @ np.array([0.0, 0.65, 0.62, 1.0], dtype="f4"))[:3]

            if aname in avatar_glbs and avatar_glbs[aname]["parts"]:
                head_ftex = get_head_face_tex(emo, st.get("blink_amt", 1.0 if fn == "blink" else 0.0), m_open, st.get("eye_offset") or (0.0, 0.0))
                _parts_sh = avatar_glbs[aname].get("parts_sh", {})
                _parts_vel = avatar_glbs[aname].get("parts_vel", {})
                for pname, pmat in part_xfs.items():
                    pmat_b = pmat.T.tobytes()
                    _av_sh = _parts_sh.get(pname)
                    if _av_sh is not None:
                        sh_draws_dyn.append((_av_sh, pmat_b))
                    if collect_vel and _parts_vel.get(pname) is not None:
                        vel_draws.append((_parts_vel[pname], f"av:{aname}:{pname}", pmat_b))
                    for ap_p in avatar_glbs[aname]["parts"].get(pname, []):
                        if ap_p.get("is_base_head"):
                            # Render face directly onto Head.glb's real Blender UVMap (0px offset, exact PBR lighting & bangs occlusion!)
                            draws.append((ap_p["vao_main"], ap_p["vao_sh"], pmat_b, (1.0, 1.0, 1.0), ap_p["rough"], ap_p["metal"], ap_p["emit_col"], head_ftex, ap_p["norm_tex"], ap_p["emit_tex"], ap_p["mr_tex"], 3))
                        else:
                            draws.append((ap_p["vao_main"], ap_p["vao_sh"], pmat_b, ap_p["color"], ap_p["rough"], ap_p["metal"], ap_p["emit_col"], ap_p["tex"], ap_p["norm_tex"], ap_p["emit_tex"], ap_p["mr_tex"], 2))
                hb = avatar_glbs[aname].get("head_bounds")
                if hb is not None:
                    cx, fy, cz, wx, hz = hb
                    actor_head_world[aname] = (head_m @ np.array([cx + 0.22, fy + 0.08, cz + 0.08, 1.0], dtype="f4"))[:3]
            else:
                shirt, pants = actor_colors[ai % len(actor_colors)], (0.16, 0.19, 0.26)
                for _bm, _bc, _br, _bis in (
                    (part_xfs["Torso"] @ mat4_scale(2.0, 1.0, 2.0), shirt, 0.45, 2),
                    (head_m @ mat4_translate(0, 0, 0.62) @ mat4_scale(1.22, 1.22, 1.22), SKIN_LIN, 0.40, 3),
                    (rarm_m @ mat4_translate(0, 0, -0.5) @ mat4_scale(0.96, 0.96, 2.0), SKIN_LIN, 0.44, 2),
                    (part_xfs["Left Arm"] @ mat4_translate(0, 0, -0.5) @ mat4_scale(0.96, 0.96, 2.0), SKIN_LIN, 0.44, 2),
                    (part_xfs["Right Leg"] @ mat4_translate(0, 0, -1.0) @ mat4_scale(0.96, 0.96, 2.0), pants, 0.58, 2),
                    (part_xfs["Left Leg"] @ mat4_translate(0, 0, -1.0) @ mat4_scale(0.96, 0.96, 2.0), pants, 0.58, 2),
                ):
                    _bm_b = _bm.T.tobytes()
                    sh_draws_dyn.append((vao_box_sh, _bm_b))
                    if collect_vel:
                        vel_draws.append((vao_box_vel, f"box:{aname}:{_bis}:{_bc[0]:.2f}", _bm_b))
                    draws.append((vao_box_main, vao_box_sh, _bm_b, _bc, _br, 0.0, (0,0,0), None, None, None, None, _bis))
                face_draws.append((head_m @ mat4_translate(0.0, 0.625, 0.62) @ mat4_scale(1.16, 1.0, 1.16), ftex))

            for sp in held_props_map.get(aname, []):
                if isinstance(sp, (list, tuple)):
                    kind, t0_p, t1_p = sp[0], float(sp[1]), float(sp[2])
                    sock_name = _resolve_default_socket(kind, engine_dir)
                    rel_pos, rel_yaw, ex_loc, ex_rot = None, 0.0, (0,0,0), (0,0,0)
                else:
                    kind = sp.get("item", "")
                    t0_p, t1_p = float(sp.get("t0", 0.0)), float(sp.get("t1", 9999.0))
                    sock_name = sp.get("socket") or _resolve_default_socket(kind, engine_dir)
                    rel_pos, rel_yaw = sp.get("release_pos"), float(sp.get("release_yaw", 0.0))
                    ex_loc, ex_rot = tuple(sp.get("offset", (0,0,0))), tuple(sp.get("rot", (0,0,0)))
                if t_now < t0_p: continue
                safe_k = str(kind).replace("/", "_").replace(" ", "_")
                pbbox = prop_glbs[safe_k]["bbox"] if safe_k in prop_glbs else [0.5, 0.35, 0.5]
                if t_now > t1_p:
                    if not rel_pos: continue
                    sock_m = mat4_translate(*rel_pos) @ mat4_rot_z(math.radians(rel_yaw))
                else:
                    parent_part, sloc, srot = RIG_SOCKETS.get(sock_name, RIG_SOCKETS["socket_hand_R"])
                    clr = compute_socket_clearance(sock_name, pbbox, body_depth)
                    base_m = part_xfs.get(parent_part, rarm_m) if parent_part else mat4_identity()
                    if parent_part and aname in avatar_glbs:
                        _rpos = (avatar_glbs[aname]["meta"].get("part_rest_pos") or {}).get(parent_part)
                        _ppos = piv_map.get(parent_part)
                        if _rpos is not None and _ppos is not None:
                            base_m = base_m @ mat4_translate(
                                float(_rpos[0]) - float(_ppos[0]),
                                float(_rpos[1]) - float(_ppos[1]),
                                float(_rpos[2]) - float(_ppos[2]),
                            )
                    # v4.5: Prefer cached GLB prop if present; otherwise use pivot-corrected hand matrix for inline fallback
                    if kind == "phone" and safe_k not in prop_glbs:
                        for _d in _build_inline_phone_draws(vao_box_main, vao_box_sh, base_m):
                            _mb = _d[2].T.tobytes() if not isinstance(_d[2], (bytes, bytearray)) else _d[2]
                            sh_draws_dyn.append((_d[1], _mb))
                            draws.append((_d[0], _d[1], _mb) + _d[3:])
                        continue
                    if kind == "camera" and safe_k not in prop_glbs:
                        for _d in _build_inline_camera_draws(vao_box_main, vao_box_sh, base_m):
                            _mb = _d[2].T.tobytes() if not isinstance(_d[2], (bytes, bytearray)) else _d[2]
                            sh_draws_dyn.append((_d[1], _mb))
                            draws.append((_d[0], _d[1], _mb) + _d[3:])
                        continue
                    recenter_m = mat4_identity()
                    if sock_name in ("socket_two_hand", "socket_chest_diagonal") and safe_k in prop_glbs:
                        pb = prop_glbs[safe_k].get("bounds")
                        if pb is not None:
                            bmin, bmax = pb
                            # Re-normalize to exact proplib.build(socket="socket_two_hand") back-center origin (cx, min_y, cz)
                            recenter_m = mat4_translate(-0.5 * (bmin[0] + bmax[0]), -bmin[1], -0.5 * (bmin[2] + bmax[2]))
                    sock_m = (
                        base_m @ mat4_translate(*sloc)
                        @ mat4_euler(*(math.radians(a) for a in srot))
                        @ mat4_translate(clr[0] + ex_loc[0], clr[1] + ex_loc[1], clr[2] + ex_loc[2])
                        @ mat4_euler(*(math.radians(a) for a in ex_rot))
                        @ recenter_m
                    )
                if safe_k in prop_glbs:
                    sock_m_b = sock_m.T.tobytes()
                    _hsh = prop_glbs[safe_k].get("vao_sh_merged")
                    if _hsh is not None:
                        sh_draws_dyn.append((_hsh, sock_m_b))
                    if collect_vel and prop_glbs[safe_k].get("vao_vel_merged") is not None:
                        vel_draws.append((prop_glbs[safe_k]["vao_vel_merged"], f"held:{aname}:{safe_k}", sock_m_b))
                    for pp in prop_glbs[safe_k]["prims"]:
                        draws.append((pp["vao_main"], pp["vao_sh"], sock_m_b, pp["color"], pp["rough"], pp["metal"], pp["emit_col"], pp["tex"], pp["norm_tex"], pp["emit_tex"], pp["mr_tex"], 0))

        # Procedural Eye Glint Star FX (triggers from bake.json effects list)
        for fx in effects_list:
            fx_k = str(fx.get("kind") or fx.get("type") or "").lower()
            if "glint" in fx_k or "sparkle" in fx_k or "star" in fx_k:
                ft0, ft1 = float(fx.get("t0", 0.0)), float(fx.get("t1", -1.0))
                if ft0 <= t_now <= ft1:
                    u = (t_now - ft0) / max(1e-4, ft1 - ft0)
                    pulse = math.sin(math.pi * u)
                    target_a = fx.get("actor") or next(iter(actor_head_world.keys()), None)
                    gpos = actor_head_world.get(target_a)
                    if gpos is not None:
                        sz = 0.85 + 0.65 * pulse
                        gm = mat4_translate(*(gpos - fwd * 0.25).tolist()) @ bb_rot @ mat4_scale(sz, 1.0, sz)
                        glint_draws.append((gm, (1.0, 0.96, 0.88), pulse))

        # Upload frame lights (static + dynamic HERO_RIMS/HERO_KEYS)
        prog_main["u_n_lights"].value = len(frame_lights)
        prog_main["u_n_static_lights"].value = len(static_lights)
        lpos_arr = [(0.0, 0.0, 0.0)] * 12
        lcol_arr = [(0.0, 0.0, 0.0)] * 12
        lpow_arr = [0.0] * 12
        for idx_l, (lp, lc, lpw) in enumerate(frame_lights[:12]):
            lpos_arr[idx_l] = lp; lcol_arr[idx_l] = lc; lpow_arr[idx_l] = lpw
        prog_main["u_lpos"].value = lpos_arr
        prog_main["u_lcol"].value = lcol_arr
        prog_main["u_lpow"].value = lpow_arr
        prog_face["u_n_lights"].value = len(frame_lights)
        prog_face["u_lpos"].value = lpos_arr
        prog_face["u_lcol"].value = lcol_arr
        prog_face["u_lpow"].value = lpow_arr

        if not reuse_shadows:
            # Pass 1a: Sun Directional Shadow Map (v5.0 merged shadow VAOs + pre-transposed matrix bytes)
            fbo_sh.use(); ctx.viewport = (0, 0, 2048, 2048); fbo_sh.clear(depth=1.0)
            _u_sh_vp.write(light_vp.T.tobytes())
            for vao_s, m_b in sh_draws_static:
                _u_sh_model.write(m_b)
                vao_s.render()
            for vao_s, m_b in sh_draws_dyn:
                _u_sh_model.write(m_b)
                vao_s.render()

            # Pass 1b (v5.0): Omni 6-Face Shadow Atlas with Auto-Guarded Static Set Depth Cache (100% bit-identical)
            n_pt_sh = min(4, len(frame_lights))
            n_static_pt = min(n_pt_sh, len(static_lights))
            pt_vps_t = [np.eye(4, dtype="f4") for _ in range(24)]
            if n_pt_sh > 0:
                use_static_cache = (n_static_pt > 0 and len(sh_draws_static) > 0)
                if use_static_cache:
                    _st_key = tuple(
                        (round(float(frame_lights[li][0][0]), 4), round(float(frame_lights[li][0][1]), 4), round(float(frame_lights[li][0][2]), 4))
                        for li in range(n_static_pt)
                    )
                    if _static_pt_cache["key"] != _st_key:
                        fbo_pt_sh_static.use(); ctx.viewport = (0, 0, PT_SH_TILE * 6, PT_SH_TILE * 4); fbo_pt_sh_static.clear(depth=1.0)
                        for li in range(n_static_pt):
                            lp_arr = np.asarray(frame_lights[li][0], dtype="f4")
                            for fi_face, fdir in enumerate(PT_FACE_DIRS):
                                pvp = pt_proj_90 @ mat4_look_at(lp_arr, lp_arr + fdir)
                                pvp_t = pvp.T
                                pvp_b = pvp_t.tobytes()
                                _static_pt_cache["vps_t"][li * 6 + fi_face] = pvp_t
                                _static_pt_cache["vps_bytes"][li * 6 + fi_face] = pvp_b
                                ctx.viewport = (fi_face * PT_SH_TILE, li * PT_SH_TILE, PT_SH_TILE, PT_SH_TILE)
                                _u_sh_vp.write(pvp_b)
                                for vao_s, m_b in sh_draws_static:
                                    _u_sh_model.write(m_b)
                                    vao_s.render()
                        _static_pt_cache["key"] = _st_key
                    # Copy static depth atlas into fbo_pt_sh via 1-quad GPU gl_FragDepth pass (100% bit-exact)
                    fbo_pt_sh.use(); ctx.viewport = (0, 0, PT_SH_TILE * 6, PT_SH_TILE * 4); fbo_pt_sh.clear(depth=1.0)
                    pt_sh_depth_static.use(0)
                    vao_depth_copy.render(moderngl.TRIANGLES)

                if use_static_cache:
                    # Static lights: depth already contains static set; draw ONLY dynamic props/avatars
                    for li in range(n_static_pt):
                        for fi_face in range(6):
                            slot = li * 6 + fi_face
                            pt_vps_t[slot] = _static_pt_cache["vps_t"][slot]
                            ctx.viewport = (fi_face * PT_SH_TILE, li * PT_SH_TILE, PT_SH_TILE, PT_SH_TILE)
                            _u_sh_vp.write(_static_pt_cache["vps_bytes"][slot])
                            for vao_s, m_b in sh_draws_dyn:
                                _u_sh_model.write(m_b)
                                vao_s.render()
                    # Any dynamic lights (li >= n_static_pt): rows were cleared to depth=1.0 in fbo_pt_sh_static
                    for li in range(n_static_pt, n_pt_sh):
                        lp_arr = np.asarray(frame_lights[li][0], dtype="f4")
                        for fi_face, fdir in enumerate(PT_FACE_DIRS):
                            pvp = pt_proj_90 @ mat4_look_at(lp_arr, lp_arr + fdir)
                            pt_vps_t[li * 6 + fi_face] = pvp.T
                            ctx.viewport = (fi_face * PT_SH_TILE, li * PT_SH_TILE, PT_SH_TILE, PT_SH_TILE)
                            _u_sh_vp.write(pvp.T.tobytes())
                            for vao_s, m_b in sh_draws_static:
                                _u_sh_model.write(m_b)
                                vao_s.render()
                            for vao_s, m_b in sh_draws_dyn:
                                _u_sh_model.write(m_b)
                                vao_s.render()
                else:
                    fbo_pt_sh.use(); ctx.viewport = (0, 0, PT_SH_TILE * 6, PT_SH_TILE * 4); fbo_pt_sh.clear(depth=1.0)
                    for li in range(n_pt_sh):
                        lp_arr = np.asarray(frame_lights[li][0], dtype="f4")
                        for fi_face, fdir in enumerate(PT_FACE_DIRS):
                            pvp = pt_proj_90 @ mat4_look_at(lp_arr, lp_arr + fdir)
                            pt_vps_t[li * 6 + fi_face] = pvp.T
                            ctx.viewport = (fi_face * PT_SH_TILE, li * PT_SH_TILE, PT_SH_TILE, PT_SH_TILE)
                            _u_sh_vp.write(pvp.T.tobytes())
                            for vao_s, m_b in sh_draws_static:
                                _u_sh_model.write(m_b)
                                vao_s.render()
                            for vao_s, m_b in sh_draws_dyn:
                                _u_sh_model.write(m_b)
                                vao_s.render()
            _pt_vps_bytes = np.ascontiguousarray(pt_vps_t, dtype="f4").tobytes()
            prog_main["u_n_pt_sh"].value = n_pt_sh
            prog_main["u_pt_vp"].write(_pt_vps_bytes)
            _last_vol_state["light_vp_bytes"] = light_vp.T.tobytes()
            _last_vol_state["n_pt_sh"] = n_pt_sh
            _last_vol_state["pt_vps_bytes"] = _pt_vps_bytes
        _last_vol_state["n_static_lights"] = len(static_lights)
        _last_vol_state["lpos_arr"] = lpos_arr
        _last_vol_state["lcol_arr"] = lcol_arr
        _last_vol_state["lpow_arr"] = lpow_arr

        if collect_vel:
            _last_vel_draws.clear()
            _last_vel_draws.extend(vel_draws)
        _eff_taa = int(taa_override) if taa_override is not None else _taa_n
        # Pass 2 (v4.0 / v5.5): Halton-N Sub-Pixel Jitter Accumulation (or 1-pass rotating jitter for Real TAA)
        if _eff_taa > 1:
            fbo_taa.use(); ctx.viewport = (0, 0, width, height); fbo_taa.clear(0.0, 0.0, 0.0, 1.0)
        for _tj in range(_eff_taa):
            _hj = (int(jitter_idx) % len(_halton_pts)) if _eff_taa == 1 else _tj
            _jx, _jy = _halton_pts[_hj]
            vp_j = vp.copy()
            if (_eff_taa > 1 and _tj > 0) or (_eff_taa == 1 and _hj > 0):
                vp_j[0, :] += ((_jx * 2.0) / float(width)) * vp[3, :]
                vp_j[1, :] += ((_jy * 2.0) / float(height)) * vp[3, :]
            prog_main["u_jitter_seed"].value = float(_hj)
            fbo_msaa.use(); ctx.viewport = (0, 0, width, height); fbo_msaa.clear(0.0, 0.0, 0.0, 1.0, depth=1.0)
            ctx.disable(moderngl.DEPTH_TEST)
            prog_sky["u_inv_vp"].write(inv_vp.T.tobytes())
            prog_sky["u_cam_pos"].value = tuple(cam_pos.tolist())
            vao_sky.render(moderngl.TRIANGLES)
            ctx.enable(moderngl.DEPTH_TEST)

            sh_depth.use(0)
            pt_sh_depth.use(10)
            # v2.9.0: Per-frame camera-relative Cinema Rim direction (behind/above/side opposite camera, matching HERO_RIMS)
            _rdir = fwd * 0.72 + right * 0.42 + up_w * 0.55
            _rdir = _rdir / max(1e-6, float(np.linalg.norm(_rdir)))
            prog_main["u_hero_rim_dir"].value = tuple(_rdir.tolist())
            prog_main["u_vp"].write(vp_j.T.tobytes())
            prog_main["u_light_vp"].write(light_vp.T.tobytes())
            prog_main["u_cam_pos"].value = tuple(cam_pos.tolist())
            _last_is_set = -1
            _last_ut = _last_un = _last_ue = _last_umr = -1
            _last_atex = _last_ntex = _last_etex = _last_mrtex = None
            for vao_m, _, m_b, col, rough, metal, em_col, atex, ntex, etex, mrtex, is_set in draws:
                _u_main_model.write(m_b)
                _u_main_color.value = col
                _u_main_rough.value = rough
                _u_main_metal.value = metal
                _u_main_emit.value = em_col
                if is_set != _last_is_set:
                    _u_main_is_set.value = is_set; _last_is_set = is_set
                if atex is not None:
                    if atex is not _last_atex: atex.use(1); _last_atex = atex
                    if _last_ut != 1: _u_main_use_tex.value = 1; _last_ut = 1
                elif _last_ut != 0:
                    _u_main_use_tex.value = 0; _last_ut = 0
                if ntex is not None:
                    if ntex is not _last_ntex: ntex.use(2); _last_ntex = ntex
                    if _last_un != 1: _u_main_use_norm.value = 1; _last_un = 1
                elif _last_un != 0:
                    _u_main_use_norm.value = 0; _last_un = 0
                if etex is not None:
                    if etex is not _last_etex: etex.use(3); _last_etex = etex
                    if _last_ue != 1: _u_main_use_emit.value = 1; _last_ue = 1
                elif _last_ue != 0:
                    _u_main_use_emit.value = 0; _last_ue = 0
                if mrtex is not None:
                    if mrtex is not _last_mrtex: mrtex.use(4); _last_mrtex = mrtex
                    if _last_umr != 1: _u_main_use_mr.value = 1; _last_umr = 1
                elif _last_umr != 0:
                    _u_main_use_mr.value = 0; _last_umr = 0
                vao_m.render()

            # Transparent passes: Foot Contact Shadows + Scene-Lit sv5 Faces + Billboard Weather + Eye Glint
            ctx.enable(moderngl.BLEND)
            ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

            if contact_draws:
                ctx.depth_mask = False
                prog_contact["u_vp"].write(vp_j.T.tobytes())
                prog_contact["u_alpha"].value = 0.68 if not is_indoor else 0.74
                for cm in contact_draws:
                    prog_contact["u_model"].write(cm.T.tobytes())
                    vao_contact.render()
                ctx.depth_mask = True

            if face_draws:
                ctx.depth_mask = False
                ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
                sh_depth.use(0)
                prog_face["u_vp"].write(vp_j.T.tobytes())
                prog_face["u_light_vp"].write(light_vp.T.tobytes())
                for fm, ftex in face_draws:
                    ftex.use(5)
                    prog_face["u_model"].write(fm.T.tobytes())
                    vao_face.render()
                ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
                ctx.depth_mask = True

            if weather_kind:
                ctx.depth_mask = False
                ws = WEATHER_PRESETS[weather_kind]
                sx, _sy, sz = ws["size"]
                prog_weather["u_vp"].write(vp_j.T.tobytes())
                prog_weather["u_color"].value = _srgb_to_lin(ws["color"])
                prog_weather["u_alpha"].value = ws["alpha"]
                for (ox, oy, oz, ph) in weather_particles:
                    z_drop = ((oz - ws["speed"] * t_now + 3.0) % 12.0) - 3.0
                    sw = math.sin(t_now * 2.2 + ph) * ws["sway"] * 0.35
                    p_world = cam_pos + right * (ox + sw) + fwd * oy + np.array([0.0, 0.0, z_drop], dtype="f4")
                    prog_weather["u_model"].write((mat4_translate(*p_world.tolist()) @ bb_rot @ mat4_scale(sx, 1.0, sz)).T.tobytes())
                    vao_weather.render()
                ctx.depth_mask = True

            if glint_draws:
                ctx.depth_mask = False
                prog_glint["u_vp"].write(vp_j.T.tobytes())
                for gm, gcol, galpha in glint_draws:
                    prog_glint["u_model"].write(gm.T.tobytes())
                    prog_glint["u_color"].value = gcol
                    prog_glint["u_alpha"].value = galpha
                    vao_glint.render()
                ctx.depth_mask = True

            ctx.disable(moderngl.BLEND)
            # v2.9.2: Lock DoF focus plane to the visible hero's actual head depth so hero is NEVER out of focus
            if actor_head_world:
                _primary_h = actor_head_world.get("hero")
                if _primary_h is None:
                    _primary_h = next(iter(actor_head_world.values()))
                _hero_z = float(np.dot(_primary_h - cam_pos, fwd))
                if _hero_z > 0.5:
                    focus_dist = _hero_z

            if _eff_taa == 1:
                ctx.copy_framebuffer(target_fbo, fbo_msaa)
            else:
                # Sample 0 preserves exact unjittered depth in target_fbo; all samples accumulate into fbo_taa
                if _tj == 0:
                    ctx.copy_framebuffer(target_fbo, fbo_msaa)
                    src_t = scene_tex0 if target_fbo is fbo_res0 else scene_tex1
                else:
                    ctx.copy_framebuffer(fbo_taa_tmp, fbo_msaa)
                    src_t = taa_tmp_tex
                fbo_taa.use(); ctx.viewport = (0, 0, width, height)
                ctx.disable(moderngl.DEPTH_TEST)
                ctx.enable(moderngl.BLEND)
                ctx.blend_func = moderngl.ONE, moderngl.ONE
                src_t.use(0)
                prog_taa_add["u_tex"].value = 0
                prog_taa_add["u_w"].value = 1.0 / float(_eff_taa)
                vao_taa_add.render(moderngl.TRIANGLES)
                ctx.disable(moderngl.BLEND)
                ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
                ctx.enable(moderngl.DEPTH_TEST)
        if _eff_taa > 1:
            # Copy accumulated HDR color into target_fbo color attachment (preserving target_fbo's unjittered depth!)
            target_fbo.use(); ctx.viewport = (0, 0, width, height)
            ctx.disable(moderngl.DEPTH_TEST)
            taa_tex.use(0)
            prog_taa_add["u_tex"].value = 0
            prog_taa_add["u_w"].value = 1.0
            vao_taa_add.render(moderngl.TRIANGLES)
            ctx.enable(moderngl.DEPTH_TEST)
        return focus_dist, vp, inv_vp, cam_pos, float(c.get("fov", 36.0))

    t0 = time.perf_counter()
    _cam_sy_v = float(os.environ.get("CAM_SHIFT_Y", "-0.11"))
    for step_i, fi in enumerate(render_indices):
        is_blurred = 0
        if not _use_vel_mb:
            if blur > 0.01 and len(all_frames) > 1:
                dt = 0.25 * float(blur)
                fr_a = interpolate_frame(all_frames, fi - dt)
                fr_b = interpolate_frame(all_frames, fi + dt)
                # v2.8.7: Lock discrete face/blink/eye state to current frame so motion blur never double-exposes expressions
                ref_actors = all_frames[fi].get("actors", {})
                for _fr_sub in (fr_a, fr_b):
                    for _an, _st in _fr_sub.get("actors", {}).items():
                        _ref = ref_actors.get(_an)
                        if _ref:
                            for _fk in ("face", "face_base", "blink_amt", "eye_offset"):
                                if _fk in _ref:
                                    _st[_fk] = _ref[_fk]
                focus_dist, last_vp, last_inv_vp, last_cam_pos, last_fov = _render_substep(fr_a, (fi - dt) / float(fps), fbo_res0, reuse_shadows=False)
                _render_substep(fr_b, (fi + dt) / float(fps), fbo_res1, reuse_shadows=_share_mb_shadows)
                fbo_accum.use(); ctx.viewport = (0, 0, width, height)
                ctx.disable(moderngl.DEPTH_TEST)
                scene_tex0.use(0); scene_tex1.use(1)
                prog_accum["u_tex0"].value = 0; prog_accum["u_tex1"].value = 1
                vao_accum.render(moderngl.TRIANGLES)
                active_scene_tex = accum_tex
                is_blurred = 1
            else:
                focus_dist, last_vp, last_inv_vp, last_cam_pos, last_fov = _render_substep(all_frames[fi], fi / float(fps), fbo_res0)
                active_scene_tex = scene_tex0
        else:
            fr_cur = all_frames[fi]
            c_cur = fr_cur["cam"]
            cam_pos_cur = np.array(c_cur["pos"], dtype="f4")
            is_cut = (
                step_i == 0
                or not _vel_state["hist_valid"]
                or _vel_state["prev_cut"] != fr_cur.get("cut")
                or float(np.linalg.norm(cam_pos_cur - _vel_state["prev_cam_pos"])) > 3.5
            )
            prev_vp_b = None if is_cut else _vel_state["prev_vp_b"]
            if prev_vp_b is None and fi > 0:
                fr_p = all_frames[fi - 1]
                cp_p = np.array(fr_p["cam"]["pos"], dtype="f4")
                if fr_p.get("cut") == fr_cur.get("cut") and float(np.linalg.norm(cam_pos_cur - cp_p)) <= 3.5:
                    _cp = fr_p["cam"]
                    _vp_p = mat4_perspective(_cp.get("fov", 36.0), width / float(height), 0.1, 5000.0, _cp.get("sx", 0.0), _cp.get("sy", 0.0) + _cam_sy_v) @ mat4_look_at(cp_p, np.array(_cp["target"], dtype="f4"), _cp.get("roll", 0.0))
                    prev_vp_b = _vp_p.T.tobytes()

            use_1pass_taa = (not is_cut) and (len(render_indices) > 1)
            focus_dist, last_vp, last_inv_vp, last_cam_pos, last_fov = _render_substep(
                fr_cur, fi / float(fps), fbo_res0, reuse_shadows=False,
                taa_override=(1 if use_1pass_taa else _taa_n),
                jitter_idx=((fi % len(_halton_pts)) if use_1pass_taa else 0),
                collect_vel=True,
            )
            last_vp_b = last_vp.T.tobytes()
            has_valid_vel = (prev_vp_b is not None)
            if has_valid_vel:
                fbo_vel.use(); ctx.viewport = (0, 0, width, height)
                fbo_vel.clear(0.0, 0.0, 0.0, 1.0, depth=1.0)
                ctx.disable(moderngl.DEPTH_TEST)
                prog_vel_bg["u_inv_vp"].write(last_inv_vp.T.tobytes())
                prog_vel_bg["u_prev_vp"].write(prev_vp_b)
                vao_vel_bg.render(moderngl.TRIANGLES)
                ctx.enable(moderngl.DEPTH_TEST)
                prog_vel["u_vp"].write(last_vp_b)
                prog_vel["u_prev_vp"].write(prev_vp_b)
                _prev_models = _vel_state["prev_models"]
                for _vao_v, _vkey, _vm_b in _last_vel_draws:
                    prog_vel["u_model"].write(_vm_b)
                    prog_vel["u_prev_model"].write(_prev_models.get(_vkey, _vm_b))
                    _vao_v.render()

            ctx.disable(moderngl.DEPTH_TEST)
            if use_1pass_taa and has_valid_vel:
                fbo_taa_out.use(); ctx.viewport = (0, 0, width, height)
                scene_tex0.use(0); taa_hist_tex.use(1); vel_tex.use(2)
                vao_taa_real.render(moderngl.TRIANGLES)
                fbo_taa_hist.use(); ctx.viewport = (0, 0, width, height)
                taa_out_tex.use(0); prog_taa_add["u_tex"].value = 0; prog_taa_add["u_w"].value = 1.0
                vao_taa_add.render(moderngl.TRIANGLES)
                taa_color_tex = taa_out_tex
            else:
                fbo_taa_hist.use(); ctx.viewport = (0, 0, width, height)
                scene_tex0.use(0); prog_taa_add["u_tex"].value = 0; prog_taa_add["u_w"].value = 1.0
                vao_taa_add.render(moderngl.TRIANGLES)
                taa_color_tex = scene_tex0

            if blur > 0.01 and has_valid_vel:
                fbo_accum.use(); ctx.viewport = (0, 0, width, height)
                taa_color_tex.use(0); vel_tex.use(1); scene_depth0.use(2)
                prog_vel_mb["u_mb_scale"].value = float(blur) * 0.5
                prog_vel_mb["u_jitter_seed"].value = float(fi % 16)
                vao_vel_mb.render(moderngl.TRIANGLES)
                active_scene_tex = accum_tex
                is_blurred = 1
            else:
                active_scene_tex = taa_color_tex

            _vel_state["prev_vp_b"] = last_vp_b
            _vel_state["prev_cam_pos"] = cam_pos_cur
            _vel_state["prev_cut"] = fr_cur.get("cut")
            _vel_state["prev_models"] = {_vkey: _vm_b for _, _vkey, _vm_b in _last_vel_draws}
            _vel_state["hist_valid"] = True

        ctx.disable(moderngl.DEPTH_TEST)
        src_tex = active_scene_tex
        for lvl, (bfbo, bsz) in enumerate(zip(bloom_fbos, bloom_sizes)):
            bfbo.use(); ctx.viewport = (0, 0, bsz[0], bsz[1])
            src_tex.use(0); prog_kdown["u_tex"].value = 0
            prog_kdown["u_halfpixel"].value = (0.5 / bsz[0], 0.5 / bsz[1])
            prog_kdown["u_threshold"].value = 1 if lvl == 0 else 0
            vao_kdown.render(moderngl.TRIANGLES)
            src_tex = bloom_texs[lvl]
        # v4.0 Invention #2: True 5-Mip Multi-Octave Additive Pyramid Bloom (wide silky EEVEE glare halo!)
        ctx.enable(moderngl.BLEND)
        try:
            ctx.blend_equation = moderngl.FUNC_ADD
        except Exception:
            pass
        # Standard additive blend (ONE, ONE) with energy-preserving 0.52 octave scale in KAWASE_UP_FS
        ctx.blend_func = moderngl.ONE, moderngl.ONE
        for lvl in range(len(bloom_fbos) - 2, -1, -1):
            bfbo, bsz = bloom_fbos[lvl], bloom_sizes[lvl]
            bfbo.use(); ctx.viewport = (0, 0, bsz[0], bsz[1])
            bloom_texs[lvl + 1].use(0); prog_kup["u_tex"].value = 0
            prog_kup["u_halfpixel"].value = (0.5 / bsz[0], 0.5 / bsz[1])
            vao_kup.render(moderngl.TRIANGLES)
        ctx.disable(moderngl.BLEND)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

        # v5.4: Half-res shadow-mapped volumetric ray march + separable depth-aware bilateral denoise
        if _vol_mult > 0.0005 and _last_vol_state.get("pt_vps_bytes") is not None:
            fbo_vol0.use(); ctx.viewport = (0, 0, vol_w, vol_h)
            sh_depth.use(0); scene_depth0.use(7); pt_sh_depth.use(10)
            prog_vol["u_inv_vp"].write(last_inv_vp.T.tobytes())
            prog_vol["u_light_vp"].write(_last_vol_state["light_vp_bytes"])
            prog_vol["u_cam_pos"].value = tuple(last_cam_pos.tolist())
            prog_vol["u_n_pt_sh"].value = int(_last_vol_state["n_pt_sh"])
            prog_vol["u_n_static_lights"].value = int(_last_vol_state["n_static_lights"])
            prog_vol["u_lpos"].value = _last_vol_state["lpos_arr"]
            prog_vol["u_lcol"].value = _last_vol_state["lcol_arr"]
            prog_vol["u_lpow"].value = _last_vol_state["lpow_arr"]
            prog_vol["u_pt_vp"].write(_last_vol_state["pt_vps_bytes"])
            prog_vol["u_vol_density"].value = float(_vol_density)
            prog_vol["u_jitter_seed"].value = float(fi % 16)
            vao_vol.render(moderngl.TRIANGLES)

            fbo_vol1.use(); ctx.viewport = (0, 0, vol_w, vol_h)
            vol_tex0.use(0); scene_depth0.use(7)
            prog_vol_dn["u_dir"].value = (1.0 / float(vol_w), 0.0)
            vao_vol_dn.render(moderngl.TRIANGLES)

            fbo_vol0.use(); ctx.viewport = (0, 0, vol_w, vol_h)
            vol_tex1.use(0); scene_depth0.use(7)
            prog_vol_dn["u_dir"].value = (0.0, 1.0 / float(vol_h))
            vao_vol_dn.render(moderngl.TRIANGLES)
            prog_comp["u_vol_str"].value = 1.0
        else:
            prog_comp["u_vol_str"].value = 0.0

        fbo_comp.use(); ctx.viewport = (0, 0, width, height)
        active_scene_tex.use(6); scene_depth0.use(7); bloom_texs[0].use(8); vol_tex0.use(11)
        prog_comp["u_focus_dist"].value = focus_dist
        # v2.9.0: Shot-size-driven auto-DoF (matches Blender auto_fstop: creamy bokeh on close-ups, crisp on wide shots)
        if dof < 0 or _dof_scale <= 0.001:
            _frame_dof = 0.0
        elif dof == 0:
            _framed_h = 2.0 * focus_dist * math.tan(math.radians(max(12.0, min(90.0, last_fov))) / 2.0)
            # v3.2: Richer cinema bokeh on CU & medium shots (h <= 7.5 -> 13.5 px | h = 13 -> 6.8 px | h >= 24 -> 0 px)
            _t_cu = max(0.0, min(1.0, (24.0 - _framed_h) / 16.5))
            _frame_dof = (13.5 * (_t_cu ** 1.20)) * (width / 1080.0) * _dof_scale
        else:
            _frame_dof = max(1.0, min(14.0, 22.0 / max(1.4, dof))) * (width / 1080.0) * _dof_scale
        prog_comp["u_dof_strength"].value = float(_frame_dof)
        prog_comp["u_vp"].write(last_vp.T.tobytes())
        prog_comp["u_inv_vp"].write(last_inv_vp.T.tobytes())
        prog_comp["u_cam_pos"].value = tuple(last_cam_pos.tolist())
        vao_comp.render(moderngl.TRIANGLES)

        fbo_final.use(); ctx.viewport = (0, 0, width, height)
        comp_tex.use(9)
        vao_fxaa.render(moderngl.TRIANGLES)
        ctx.enable(moderngl.DEPTH_TEST)

        raw = fbo_final.read(components=3)
        if is_png_out:
            Image.frombytes("RGB", (width, height), raw).transpose(Image.FLIP_TOP_BOTTOM).save(out_path)
            break
        elif is_dir_out:
            dst_png = os.path.join(out_path, f"{fi + 1:04d}.png")
            def _save_png(buf, path, w_=width, h_=height):
                Image.frombytes("RGB", (w_, h_), buf, "raw", "RGB", 0, -1).save(path, compress_level=1)
            png_futs.append(png_pool.submit(_save_png, raw, dst_png))
        else:
            if pipe_writer is not None:
                pipe_writer.write(raw)
            else:
                ff.stdin.write(raw)

        if step_i in sample_indices and sheet_out:
            im = Image.frombytes("RGB", (width, height), raw)
            if not _pipe_vflip:
                im = im.transpose(Image.FLIP_TOP_BOTTOM)
            sample_imgs.append(im.resize((360, 640)))

    if pipe_writer is not None:
        pipe_writer.close()
    elif ff is not None:
        ff.stdin.close()
        _ff_err = ff.stderr.read() if ff.stderr is not None else b""
        _ff_rc = ff.wait()
        if _ff_rc != 0:
            raise RuntimeError(f"FFmpeg exited with code {_ff_rc} | stderr={_ff_err.decode('utf-8', errors='replace').strip()}")
    if png_pool is not None:
        for fut in png_futs: fut.result()
        png_pool.shutdown(wait=True)

    dt_all = time.perf_counter() - t0
    if sheet_out and sample_imgs:
        sheet = Image.new("RGB", (360 * len(sample_imgs), 640))
        for i, im in enumerate(sample_imgs): sheet.paste(im, (i * 360, 0))
        sheet.save(sheet_out, quality=92)
    print(f"[axlgl v5.6] Rendered {len(render_indices)} frames in {dt_all:.2f}s ({len(render_indices)/max(dt_all,1e-4):.1f} FPS) | codec={codec} -> {out_path}")




# ==============================================================================
# axlgl v3.0: GPU Skeletal Skinning + Screen-Space Glass Refraction + Direct GLB
# ==============================================================================

SKIN_MAIN_VS = """
#version 330
in vec3 in_pos;
in vec3 in_norm;
in vec2 in_uv;
in vec4 in_joints;
in vec4 in_weights;
uniform mat4 u_vp;
uniform mat4 u_light_vp;
uniform mat4 u_model;
uniform vec3 u_sun_dir;
uniform int u_use_skin;
uniform mat4 u_bones[128];
out vec3 v_world;
out vec3 v_norm;
out vec2 v_uv;
out vec4 v_light_pos;
void main() {
    mat4 skin_m = mat4(1.0);
    if (u_use_skin == 1) {
        ivec4 j = clamp(ivec4(in_joints), ivec4(0), ivec4(127));
        skin_m = u_bones[j.x] * in_weights.x
               + u_bones[j.y] * in_weights.y
               + u_bones[j.z] * in_weights.z
               + u_bones[j.w] * in_weights.w;
    }
    mat4 world_m = u_model * skin_m;
    vec4 wp = world_m * vec4(in_pos, 1.0);
    v_world = wp.xyz;
    vec3 _wn = transpose(inverse(mat3(world_m))) * in_norm;
    v_norm = (length(_wn) > 1e-6) ? normalize(_wn) : vec3(0.0, 0.0, 1.0);
    v_uv = in_uv;
    float ndl = max(dot(v_norm, normalize(u_sun_dir)), 0.0);
    vec3 wp_biased = wp.xyz + v_norm * (0.016 + 0.032 * (1.0 - ndl));
    v_light_pos = u_light_vp * vec4(wp_biased, 1.0);
    gl_Position = u_vp * wp;
}
"""

SKIN_SHADOW_VS = """
#version 330
in vec3 in_pos;
in vec4 in_joints;
in vec4 in_weights;
uniform mat4 u_light_vp;
uniform mat4 u_model;
uniform int u_use_skin;
uniform mat4 u_bones[128];
void main() {
    mat4 skin_m = mat4(1.0);
    if (u_use_skin == 1) {
        ivec4 j = clamp(ivec4(in_joints), ivec4(0), ivec4(127));
        skin_m = u_bones[j.x] * in_weights.x
               + u_bones[j.y] * in_weights.y
               + u_bones[j.z] * in_weights.z
               + u_bones[j.w] * in_weights.w;
    }
    gl_Position = u_light_vp * u_model * skin_m * vec4(in_pos, 1.0);
}
"""

GLASS_FS = """
#version 330
in vec3 v_world;
in vec3 v_norm;
in vec2 v_uv;
in vec4 v_light_pos;
out vec4 f_color;
uniform sampler2D u_scene;
uniform vec2 u_res;
uniform vec3 u_cam_pos;
uniform vec3 u_sun_dir;
uniform vec3 u_sun_col;
uniform float u_sun_int;
uniform vec3 u_amb_sky;
uniform vec3 u_color;
uniform float u_rough;
uniform float u_transmission;
uniform float u_ior;
void main() {
    vec3 N = (length(v_norm) > 1e-6) ? normalize(v_norm) : vec3(0.0, 0.0, 1.0);
    if (!gl_FrontFacing) N = -N;
    vec3 vv = u_cam_pos - v_world;
    vec3 V = (length(vv) > 1e-6) ? normalize(vv) : vec3(0.0, 1.0, 0.0);
    vec3 L = (length(u_sun_dir) > 1e-6) ? normalize(u_sun_dir) : vec3(0.0, 0.0, 1.0);
    float ndv = clamp(dot(N, V), 0.001, 1.0);
    float f0 = pow((u_ior - 1.0) / max(u_ior + 1.0, 1.01), 2.0);
    float fres = clamp(f0 + (1.0 - f0) * pow(max(1.0 - ndv, 0.0), 5.0), 0.04, 0.96);

    // Screen-space IOR refraction offset
    vec2 suv = gl_FragCoord.xy / max(u_res, vec2(1.0));
    vec2 refr_off = N.xy * (0.028 * (u_ior - 1.0)) * (1.0 - ndv * 0.45);
    vec2 ruv = clamp(suv + refr_off, vec2(0.002), vec2(0.998));
    // Subtle chromatic dispersion for realistic crystal/glass edges
    float r_ch = texture(u_scene, clamp(ruv + refr_off * 0.14, vec2(0.002), vec2(0.998))).r;
    float g_ch = texture(u_scene, ruv).g;
    float b_ch = texture(u_scene, clamp(ruv - refr_off * 0.14, vec2(0.002), vec2(0.998))).b;
    vec3 bg_col = clamp(vec3(r_ch, g_ch, b_ch), vec3(0.0), vec3(64.0));
    vec3 tint = mix(vec3(1.0), clamp(u_color, vec3(0.25), vec3(1.0)), 0.42);
    vec3 refracted = bg_col * tint;

    // Specular & sky reflection
    vec3 H = normalize(L + V);
    float spec_p = mix(180.0, 18.0, clamp(u_rough, 0.04, 1.0));
    float spec = pow(max(dot(N, H), 0.0), spec_p) * u_sun_int * 0.85;
    vec3 refl = u_amb_sky * 1.45 + u_sun_col * spec;

    vec3 out_col = mix(refracted, refl, clamp(fres * 1.15, 0.08, 0.92));
    if (any(isnan(out_col)) || any(isinf(out_col))) out_col = bg_col;
    f_color = vec4(clamp(out_col, vec3(0.0), vec3(64.0)), clamp(0.18 + (1.0 - u_transmission) * 0.72 + fres * 0.35, 0.25, 0.98));
}
"""


def render_glb(
    glb_path,
    out_path,
    res=(1920, 1080),
    look_name="warm_studio",
    turntable=False,
    duration=4.0,
    fps=24,
    anim_idx=0,
    dof=0.0,
    godrays=0.22,
    studs=False,
    tonemap="standard",
):
    """Render any standalone .glb/.gltf model (static, skinned animation, glass, turntable) to PNG or MP4."""
    from .gltf_skin import GLBScene

    width, height = res
    scene = GLBScene(glb_path)
    raw_prims = scene.extract_primitives()
    if not raw_prims:
        raise RuntimeError(f"No renderable triangle primitives found in {glb_path}")

    # Compute world-space bounding box to auto-frame camera cleanly
    all_pts = []
    for rp in raw_prims:
        pts = rp["pos"]
        ones = np.ones((len(pts), 1), dtype=np.float32)
        wpts = (np.hstack([pts, ones]) @ rp["rest_world"].T)[:, :3]
        all_pts.append(wpts)
    cat = np.vstack(all_pts)
    bmin, bmax = cat.min(axis=0), cat.max(axis=0)
    center = 0.5 * (bmin + bmax)
    extents = np.maximum(bmax - bmin, 0.01)
    radius = float(np.linalg.norm(extents) * 0.5)
    cam_dist = max(1.8, radius * 2.85)

    is_png = out_path.lower().endswith(".png")
    anim_dur = scene.animation_duration(anim_idx)
    if is_png:
        n_frames = 1
    else:
        eff_dur = duration if (turntable or anim_dur <= 1e-3) else anim_dur
        n_frames = max(1, int(round(eff_dur * fps)))

    ctx = create_context()
    ctx.enable(moderngl.DEPTH_TEST)

    prog_main = ctx.program(vertex_shader=SKIN_MAIN_VS, fragment_shader=MAIN_FS)
    prog_sh = ctx.program(vertex_shader=SKIN_SHADOW_VS, fragment_shader=SHADOW_FS)
    prog_glass = ctx.program(vertex_shader=SKIN_MAIN_VS, fragment_shader=GLASS_FS)
    prog_sky = ctx.program(vertex_shader=FS_VS, fragment_shader=SKY_FS)
    prog_kdown = ctx.program(vertex_shader=FS_VS, fragment_shader=KAWASE_DOWN_FS)
    prog_kup = ctx.program(vertex_shader=FS_VS, fragment_shader=KAWASE_UP_FS)
    prog_comp = ctx.program(vertex_shader=FS_VS, fragment_shader=FINAL_COMP_FS)
    prog_fxaa = ctx.program(vertex_shader=FS_VS, fragment_shader=FXAA_FS)

    fs_vbo = ctx.buffer(np.array([-1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, 1], dtype="f4").tobytes())
    vao_sky = ctx.vertex_array(prog_sky, [(fs_vbo, "2f", "in_pos")])
    vao_kdown = ctx.vertex_array(prog_kdown, [(fs_vbo, "2f", "in_pos")])
    vao_kup = ctx.vertex_array(prog_kup, [(fs_vbo, "2f", "in_pos")])
    vao_comp = ctx.vertex_array(prog_comp, [(fs_vbo, "2f", "in_pos")])
    vao_fxaa = ctx.vertex_array(prog_fxaa, [(fs_vbo, "2f", "in_pos")])

    # Studio ground plane disc beneath model
    gp = max(radius * 6.0, 10.0)
    gz = float(bmin[2])
    gverts = np.array([
        [-gp, -gp, gz, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
        [ gp, -gp, gz, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0],
        [ gp,  gp, gz, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0],
        [-gp, -gp, gz, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
        [ gp,  gp, gz, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0],
        [-gp,  gp, gz, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0],
    ], dtype="f4")
    gvbo = ctx.buffer(gverts.tobytes())
    vao_ground_m = ctx.vertex_array(prog_main, [(gvbo, "3f 3f 2f 4f 4f", "in_pos", "in_norm", "in_uv", "in_joints", "in_weights")])
    vao_ground_s = ctx.vertex_array(prog_sh, [(gvbo, "3f 20x 4f 4f", "in_pos", "in_joints", "in_weights")])

    # Upload GLB primitives to GPU
    gpu_prims = []
    for rp in raw_prims:
        inter = np.hstack([rp["pos"], rp["norm"], rp["uv"], rp["joints"], rp["weights"]]).astype("f4")
        vbo = ctx.buffer(inter.tobytes())
        target_prog = prog_glass if rp["is_glass"] else prog_main
        vao_m = ctx.vertex_array(target_prog, [(vbo, "3f 3f 2f 4f 4f", "in_pos", "in_norm", "in_uv", "in_joints", "in_weights")])
        vao_s = ctx.vertex_array(prog_sh, [(vbo, "3f 20x 4f 4f", "in_pos", "in_joints", "in_weights")])
        gpu_prims.append({
            **rp,
            "vao_main": vao_m,
            "vao_sh": vao_s,
            "t_albedo": _upload_pil_tex(ctx, rp["tex_albedo"]),
            "t_norm": _upload_pil_tex(ctx, rp["tex_norm"]),
            "t_emit": _upload_pil_tex(ctx, rp["tex_emit"]),
            "t_mr": _upload_pil_tex(ctx, rp["tex_mr"]),
        })

    # Framebuffers (4x MSAA HDR + depth + shadow map + 4-level Kawase bloom + comp + FXAA)
    fbo_msaa = ctx.framebuffer(
        color_attachments=[ctx.renderbuffer((width, height), components=4, samples=4, dtype="f2")],
        depth_attachment=ctx.depth_renderbuffer((width, height), samples=4),
    )
    scene_tex = ctx.texture((width, height), 4, dtype="f2")
    scene_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
    scene_depth = ctx.depth_texture((width, height))
    scene_depth.filter = (moderngl.NEAREST, moderngl.NEAREST)
    fbo_res = ctx.framebuffer(color_attachments=[scene_tex], depth_attachment=scene_depth)

    # Glass pass target (copies opaque scene_tex then blends glass using scene_tex for refraction)
    glass_tex = ctx.texture((width, height), 4, dtype="f2")
    glass_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
    glass_depth = ctx.depth_texture((width, height))
    fbo_glass = ctx.framebuffer(color_attachments=[glass_tex], depth_attachment=glass_depth)

    sh_depth = ctx.depth_texture((2048, 2048))
    sh_depth.compare_func = ""
    sh_depth.filter = (moderngl.NEAREST, moderngl.NEAREST)
    fbo_sh = ctx.framebuffer(depth_attachment=sh_depth)

    pt_sh_depth = ctx.depth_texture((2304, 1536))
    pt_sh_depth.compare_func = ""
    pt_sh_depth.filter = (moderngl.NEAREST, moderngl.NEAREST)

    bloom_texs, bloom_fbos, bloom_sizes = [], [], []
    bw, bh = max(2, width // 2), max(2, height // 2)
    for _ in range(4):
        bt = ctx.texture((bw, bh), 4, dtype="f2")
        bt.filter = (moderngl.LINEAR, moderngl.LINEAR)
        bt.repeat_x = bt.repeat_y = False
        bloom_texs.append(bt)
        bloom_fbos.append(ctx.framebuffer(color_attachments=[bt]))
        bloom_sizes.append((bw, bh))
        bw, bh = max(2, bw // 2), max(2, bh // 2)

    comp_tex = ctx.texture((width, height), 4, dtype="f1")
    comp_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
    fbo_comp = ctx.framebuffer(color_attachments=[comp_tex])
    final_tex = ctx.texture((width, height), 4, dtype="f1")
    fbo_final = ctx.framebuffer(color_attachments=[final_tex])

    lk = LOOK_PRESETS.get(look_name, LOOK_PRESETS["warm_studio"])
    sdir = np.array(lk["sun_dir"], dtype="f4")
    sdir /= max(1e-6, float(np.linalg.norm(sdir)))
    amb_sky = tuple(min(1.0, v * 1.15) for v in lk["amb_col"])
    amb_gnd = tuple(v * 0.45 for v in lk["amb_col"])
    rim_hex, rim_energy = RIM_PRESETS.get(look_name, ("#fff4dc", 220.0))
    rim_col = _srgb_to_lin(_hex_to_srgb(rim_hex))

    prog_sky["u_top"].value = lk["sky_top"]
    prog_sky["u_bot"].value = lk["sky_bot"]

    prog_main["u_shadow_map"].value = 0
    prog_main["u_albedo_tex"].value = 1
    prog_main["u_norm_tex"].value = 2
    prog_main["u_emit_tex"].value = 3
    prog_main["u_mr_tex"].value = 4
    prog_main["u_pt_shadow_atlas"].value = 10
    prog_main["u_n_pt_sh"].value = 0
    prog_main["u_n_static_lights"].value = 12
    prog_main["u_sun_dir"].value = tuple(sdir.tolist())
    prog_main["u_sun_col"].value = lk["sun_col"]
    prog_main["u_sun_int"].value = lk["sun_int"]
    prog_main["u_amb_sky"].value = amb_sky
    prog_main["u_amb_gnd"].value = amb_gnd
    prog_main["u_use_sh"].value = 0
    prog_main["u_sh_blend"].value = 0.0
    prog_main["u_sh_scale"].value = 1.0
    prog_main["u_sh"].value = [(0.0, 0.0, 0.0)] * 9
    prog_main["u_haze_col"].value = lk["haze_col"]
    prog_main["u_hero_rim_col"].value = rim_col
    prog_main["u_hero_rim_str"].value = 0.34
    prog_main["u_hero_rim_dir"].value = (0.35, -0.75, 0.55)

    prog_glass["u_scene"].value = 6
    prog_glass["u_res"].value = (float(width), float(height))
    prog_glass["u_sun_dir"].value = tuple(sdir.tolist())
    prog_glass["u_sun_col"].value = lk["sun_col"]
    prog_glass["u_sun_int"].value = lk["sun_int"]
    prog_glass["u_amb_sky"].value = amb_sky

    tm_mode = {"agx": 0, "aces": 1, "standard": 2}.get(tonemap.lower(), 2)
    prog_comp["u_scene"].value = 6
    prog_comp["u_depth"].value = 7
    prog_comp["u_bloom"].value = 8
    prog_comp["u_vol"].value = 11
    prog_comp["u_vol_str"].value = 0.0
    prog_comp["u_bloom_str"].value = lk["bloom"]
    prog_comp["u_exposure"].value = float(lk.get("exposure", 0.0))
    prog_comp["u_sat"].value = float(lk.get("sat", 1.06))
    prog_comp["u_contrast"].value = float(lk.get("contrast", 0.05))
    prog_comp["u_lift"].value = tuple(float(v) for v in lk.get("lift", (0.0, 0.0, 0.0)))
    prog_comp["u_tonemap_mode"].value = tm_mode
    prog_comp["u_vignette"].value = 0.06
    prog_comp["u_texel"].value = (1.0 / width, 1.0 / height)
    prog_comp["u_sky_top"].value = lk["sky_top"]
    prog_comp["u_sky_bot"].value = lk["sky_bot"]
    prog_comp["u_ssgi_str"].value = float(os.environ.get("AXLGL_SSGI", "0.26"))
    prog_fxaa["u_tex"].value = 9
    prog_fxaa["u_texel"].value = (1.0 / width, 1.0 / height)
    prog_fxaa["u_vflip"].value = 0

    id_bones = np.repeat(np.eye(4, dtype="f4")[None, :, :], 128, axis=0)
    id_bones_bytes = np.transpose(id_bones, (0, 2, 1)).astype("f4").tobytes()

    ff = None
    if not is_png:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        ff = subprocess.Popen([
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
            "-vf", "vflip", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast",
            out_path,
        ], stdin=subprocess.PIPE)

    t0 = time.perf_counter()
    for fi in range(n_frames):
        t_sec = fi / float(fps)
        worlds = scene.evaluate_world_transforms(t_sec, anim_idx)
        ang = (2.0 * math.pi * fi / max(1, n_frames)) if turntable else 0.35
        cam_pos = center + np.array([
            math.sin(ang) * cam_dist,
            -math.cos(ang) * cam_dist,
            radius * 0.42,
        ], dtype="f4")
        cam_tgt = center.astype("f4")
        vp = mat4_perspective(38.0, width / float(height), 0.05, 5000.0) @ mat4_look_at(cam_pos, cam_tgt, 0.0)
        inv_vp = np.linalg.inv(vp).astype("f4")
        sh_span = max(3.5, radius * 2.4)
        light_vp = mat4_ortho(-sh_span, sh_span, -sh_span, sh_span, 0.5, max(40.0, radius * 16.0)) @ mat4_look_at(center + sdir * max(12.0, radius * 5.0), center)

        # Studio 3-point key/fill/rim around model
        fwd = cam_tgt - cam_pos
        fwd /= max(1e-6, float(np.linalg.norm(fwd)))
        right = np.cross(fwd, np.array([0.0, 0.0, 1.0], dtype="f4"))
        right /= max(1e-6, float(np.linalg.norm(right)))
        lpos_arr = [(0.0, 0.0, 0.0)] * 12
        lcol_arr = [(0.0, 0.0, 0.0)] * 12
        lpow_arr = [0.0] * 12
        kpos = center - fwd * (radius * 2.2) + right * (radius * 1.4) + np.array([0, 0, radius * 1.2], dtype="f4")
        fpos = center - fwd * (radius * 2.4) - right * (radius * 1.8) + np.array([0, 0, radius * 0.6], dtype="f4")
        lpos_arr[0] = tuple(kpos.tolist()); lcol_arr[0] = (1.0, 0.96, 0.90); lpow_arr[0] = max(6.0, radius * radius * 5.5)
        lpos_arr[1] = tuple(fpos.tolist()); lcol_arr[1] = (0.78, 0.86, 1.0); lpow_arr[1] = max(3.0, radius * radius * 2.2)
        prog_main["u_n_lights"].value = 2
        prog_main["u_lpos"].value = lpos_arr
        prog_main["u_lcol"].value = lcol_arr
        prog_main["u_lpow"].value = lpow_arr

        # Shadow pass
        fbo_sh.use(); ctx.viewport = (0, 0, 2048, 2048); fbo_sh.clear(depth=1.0)
        prog_sh["u_light_vp"].write(light_vp.T.tobytes())
        for gp_item in gpu_prims:
            if gp_item["is_glass"]:
                continue
            if gp_item["is_skinned"]:
                bm = scene.compute_bone_matrices(gp_item["skin_idx"], worlds, 128)
                prog_sh["u_use_skin"].value = 1
                prog_sh["u_bones"].write(np.transpose(bm, (0, 2, 1)).astype("f4").tobytes())
                prog_sh["u_model"].write(scene.yup_to_zup.T.tobytes())
            else:
                prog_sh["u_use_skin"].value = 0
                prog_sh["u_bones"].write(id_bones_bytes)
                prog_sh["u_model"].write((scene.yup_to_zup @ worlds[gp_item["node_idx"]]).T.tobytes())
            gp_item["vao_sh"].render()

        # Opaque PBR pass
        fbo_msaa.use(); ctx.viewport = (0, 0, width, height); fbo_msaa.clear(0.0, 0.0, 0.0, 1.0, depth=1.0)
        ctx.disable(moderngl.DEPTH_TEST)
        prog_sky["u_inv_vp"].write(inv_vp.T.tobytes())
        prog_sky["u_cam_pos"].value = tuple(cam_pos.tolist())
        vao_sky.render(moderngl.TRIANGLES)
        ctx.enable(moderngl.DEPTH_TEST)

        sh_depth.use(0); pt_sh_depth.use(10)
        prog_main["u_vp"].write(vp.T.tobytes())
        prog_main["u_light_vp"].write(light_vp.T.tobytes())
        prog_main["u_cam_pos"].value = tuple(cam_pos.tolist())
        rdir = fwd * 0.72 + right * 0.42 + np.array([0.0, 0.0, 0.55], dtype="f4")
        rdir /= max(1e-6, float(np.linalg.norm(rdir)))
        prog_main["u_hero_rim_dir"].value = tuple(rdir.tolist())

        # Studio ground plane
        prog_main["u_use_skin"].value = 0
        prog_main["u_bones"].write(id_bones_bytes)
        prog_main["u_model"].write(mat4_identity().T.tobytes())
        prog_main["u_color"].value = (0.14, 0.14, 0.16)
        prog_main["u_rough"].value = 0.72
        prog_main["u_metal"].value = 0.0
        prog_main["u_emit_col"].value = (0.0, 0.0, 0.0)
        prog_main["u_is_set"].value = 1 if studs else 0
        prog_main["u_use_tex"].value = prog_main["u_use_norm"].value = prog_main["u_use_emit"].value = prog_main["u_use_mr"].value = 0
        vao_ground_m.render()

        has_glass = False
        for gp_item in gpu_prims:
            if gp_item["is_glass"]:
                has_glass = True
                continue
            if gp_item["is_skinned"]:
                bm = scene.compute_bone_matrices(gp_item["skin_idx"], worlds, 128)
                prog_main["u_use_skin"].value = 1
                prog_main["u_bones"].write(np.transpose(bm, (0, 2, 1)).astype("f4").tobytes())
                prog_main["u_model"].write(scene.yup_to_zup.T.tobytes())
            else:
                prog_main["u_use_skin"].value = 0
                prog_main["u_bones"].write(id_bones_bytes)
                prog_main["u_model"].write((scene.yup_to_zup @ worlds[gp_item["node_idx"]]).T.tobytes())
            prog_main["u_color"].value = gp_item["color"]
            prog_main["u_rough"].value = gp_item["rough"]
            prog_main["u_metal"].value = gp_item["metal"]
            prog_main["u_emit_col"].value = gp_item["emit_col"]
            prog_main["u_is_set"].value = 2
            if gp_item["t_albedo"] is not None: gp_item["t_albedo"].use(1); prog_main["u_use_tex"].value = 1
            else: prog_main["u_use_tex"].value = 0
            if gp_item["t_norm"] is not None: gp_item["t_norm"].use(2); prog_main["u_use_norm"].value = 1
            else: prog_main["u_use_norm"].value = 0
            if gp_item["t_emit"] is not None: gp_item["t_emit"].use(3); prog_main["u_use_emit"].value = 1
            else: prog_main["u_use_emit"].value = 0
            if gp_item["t_mr"] is not None: gp_item["t_mr"].use(4); prog_main["u_use_mr"].value = 1
            else: prog_main["u_use_mr"].value = 0
            gp_item["vao_main"].render()

        ctx.copy_framebuffer(fbo_res, fbo_msaa)
        active_tex = scene_tex
        active_depth = scene_depth

        # Optional Screen-Space Glass Refraction Pass
        if has_glass:
            ctx.copy_framebuffer(fbo_glass, fbo_res)
            fbo_glass.use(); ctx.viewport = (0, 0, width, height)
            ctx.enable(moderngl.BLEND)
            ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
            scene_tex.use(6)
            prog_glass["u_vp"].write(vp.T.tobytes())
            prog_glass["u_light_vp"].write(light_vp.T.tobytes())
            prog_glass["u_cam_pos"].value = tuple(cam_pos.tolist())
            for gp_item in gpu_prims:
                if not gp_item["is_glass"]:
                    continue
                if gp_item["is_skinned"]:
                    bm = scene.compute_bone_matrices(gp_item["skin_idx"], worlds, 128)
                    prog_glass["u_use_skin"].value = 1
                    prog_glass["u_bones"].write(np.transpose(bm, (0, 2, 1)).astype("f4").tobytes())
                    prog_glass["u_model"].write(scene.yup_to_zup.T.tobytes())
                else:
                    prog_glass["u_use_skin"].value = 0
                    prog_glass["u_bones"].write(id_bones_bytes)
                    prog_glass["u_model"].write((scene.yup_to_zup @ worlds[gp_item["node_idx"]]).T.tobytes())
                prog_glass["u_color"].value = gp_item["color"]
                prog_glass["u_rough"].value = gp_item["rough"]
                prog_glass["u_transmission"].value = gp_item["transmission"]
                prog_glass["u_ior"].value = gp_item["ior"]
                gp_item["vao_main"].render()
            ctx.disable(moderngl.BLEND)
            active_tex = glass_tex
            active_depth = glass_depth

        # Bloom pyramid
        ctx.disable(moderngl.DEPTH_TEST)
        src_t = active_tex
        for lvl, (bfbo, bsz) in enumerate(zip(bloom_fbos, bloom_sizes)):
            bfbo.use(); ctx.viewport = (0, 0, bsz[0], bsz[1])
            src_t.use(0); prog_kdown["u_tex"].value = 0
            prog_kdown["u_halfpixel"].value = (0.5 / bsz[0], 0.5 / bsz[1])
            prog_kdown["u_threshold"].value = 1 if lvl == 0 else 0
            vao_kdown.render(moderngl.TRIANGLES)
            src_t = bloom_texs[lvl]
        for lvl in range(len(bloom_fbos) - 2, -1, -1):
            bfbo, bsz = bloom_fbos[lvl], bloom_sizes[lvl]
            bfbo.use(); ctx.viewport = (0, 0, bsz[0], bsz[1])
            bloom_texs[lvl + 1].use(0); prog_kup["u_tex"].value = 0
            prog_kup["u_halfpixel"].value = (0.5 / bsz[0], 0.5 / bsz[1])
            vao_kup.render(moderngl.TRIANGLES)

        # Project sun into screen UV for volumetric god-rays
        sun_clip = vp @ np.array([*(cam_pos + sdir * 500.0).tolist(), 1.0], dtype="f4")
        sun_in_front = sun_clip[3] > 0.0
        sun_uv = ((sun_clip[0] / max(abs(sun_clip[3]), 1e-5)) * 0.5 + 0.5, (sun_clip[1] / max(abs(sun_clip[3]), 1e-5)) * 0.5 + 0.5)
        prog_comp["u_sun_uv"].value = (float(sun_uv[0]), float(sun_uv[1]))
        prog_comp["u_godrays_str"].value = float(godrays if sun_in_front else 0.0)

        fbo_comp.use(); ctx.viewport = (0, 0, width, height)
        active_tex.use(6); active_depth.use(7); bloom_texs[0].use(8); bloom_texs[0].use(11)
        prog_comp["u_focus_dist"].value = float(cam_dist)
        prog_comp["u_dof_strength"].value = 0.0 if dof < 0 else (5.5 * (width / 1080.0) if dof == 0 else float(dof))
        prog_comp["u_vp"].write(vp.T.tobytes())
        prog_comp["u_inv_vp"].write(inv_vp.T.tobytes())
        prog_comp["u_cam_pos"].value = tuple(cam_pos.tolist())
        vao_comp.render(moderngl.TRIANGLES)

        fbo_final.use(); ctx.viewport = (0, 0, width, height)
        comp_tex.use(9)
        vao_fxaa.render(moderngl.TRIANGLES)
        ctx.enable(moderngl.DEPTH_TEST)

        raw = fbo_final.read(components=3)
        if is_png:
            Image.frombytes("RGB", (width, height), raw).transpose(Image.FLIP_TOP_BOTTOM).save(out_path)
            break
        ff.stdin.write(raw)

    if ff is not None:
        ff.stdin.close()
        ff.wait()
    dt = time.perf_counter() - t0
    print(f"[axlgl v5.6] Rendered {n_frames} frame(s) from {os.path.basename(glb_path)} in {dt:.2f}s ({n_frames / max(dt, 1e-4):.1f} FPS) -> {out_path}")


render_bake = render_limitbreaker_v2


def main():
    ap = argparse.ArgumentParser(prog="axlgl", description="axlgl v5.6 — Fast cross-platform ModernGL PBR cinema renderer")
    ap.add_argument("input_path", help="Path to a .glb model/animation or a town-story-engine bake.json")
    ap.add_argument("out_path", help="Output .mp4, .png, or frame directory")
    ap.add_argument("--glb-cache", default="./glb_cache")
    ap.add_argument("--res", default="1920x1080")
    ap.add_argument("--look", default=None)
    ap.add_argument("--vo", dest="vo_wav", default=None)
    ap.add_argument("--sheet", default=None)
    ap.add_argument("--blur", type=float, default=0.5)
    ap.add_argument("--dof", type=float, default=0.0)
    ap.add_argument("--weather", default="auto")
    ap.add_argument("--frames", default=None)
    ap.add_argument("--engine-dir", default=".")
    ap.add_argument("--calib", default=None, help="Optional path to axlgl_eevee_calib.json")
    ap.add_argument("--turntable", action="store_true", help="360-degree camera turntable for .glb inputs")
    ap.add_argument("--duration", type=float, default=4.0, help="Duration in seconds for .glb video output")
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--anim", type=int, default=0, help="glTF animation clip index")
    ap.add_argument("--godrays", type=float, default=0.22, help="Volumetric sun god-rays intensity (0 to disable)")
    ap.add_argument("--studs", action="store_true", help="Enable classic 1-stud floor shading on .glb ground")
    ap.add_argument("--tonemap", default="standard", choices=["standard", "agx", "aces"])
    args, _ = ap.parse_known_args()
    w, h = (int(x) for x in args.res.lower().split("x"))

    if args.input_path.lower().endswith((".glb", ".gltf")):
        render_glb(
            args.input_path, args.out_path, res=(w, h),
            look_name=args.look or "warm_studio",
            turntable=args.turntable, duration=args.duration, fps=args.fps,
            anim_idx=args.anim, dof=args.dof, godrays=args.godrays,
            studs=args.studs, tonemap=args.tonemap,
        )
    else:
        render_bake(
            args.input_path, args.out_path, args.glb_cache,
            width=w, height=h, look_override=args.look, vo_wav=args.vo_wav,
            sheet_out=args.sheet, blur=args.blur, dof=args.dof,
            weather_mode=args.weather, frames_range=args.frames,
            engine_dir=args.engine_dir,
            calib_path=args.calib,
        )


if __name__ == "__main__":
    main()
