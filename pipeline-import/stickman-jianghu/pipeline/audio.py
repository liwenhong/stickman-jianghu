"""Procedural WAV audio synthesizer synced to episode timestamps."""

import math
import wave
import numpy as np

SR = 44100


def _karplus_pluck(freq: float, dur: float, decay: float = 0.996, brightness: float = 0.5) -> np.ndarray:
    """Synthesize a guzheng-like plucked pentatonic string note."""
    n = int(dur * SR)
    period = max(2, int(SR / freq))
    rng = np.random.default_rng(int(freq * 100))
    buf = rng.uniform(-1.0, 1.0, period).astype(np.float32)
    # Soften initial burst
    buf = np.convolve(buf, [0.25, 0.5, 0.25], mode="same").astype(np.float32)
    out = np.zeros(n, dtype=np.float32)
    idx = 0
    for i in range(n):
        out[i] = buf[idx]
        nxt = (idx + 1) % period
        buf[idx] = decay * (brightness * buf[idx] + (1.0 - brightness) * buf[nxt])
        idx = nxt
    # Smooth fade out
    fade = min(n, int(0.05 * SR))
    out[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return out


def _add_mono(mix: np.ndarray, sig: np.ndarray, t_sec: float, gain: float = 1.0, pan: float = 0.0):
    """Mix a mono signal into stereo buffer (L, R) at t_sec with panning (-1..+1)."""
    start = int(t_sec * SR)
    if start >= mix.shape[0] or start + len(sig) <= 0:
        return
    s0 = max(0, -start)
    d0 = max(0, start)
    length = min(len(sig) - s0, mix.shape[0] - d0)
    if length <= 0:
        return
    gl = gain * math.sqrt(max(0.0, 0.5 * (1.0 - pan)))
    gr = gain * math.sqrt(max(0.0, 0.5 * (1.0 + pan)))
    seg = sig[s0:s0 + length]
    mix[d0:d0 + length, 0] += seg * gl
    mix[d0:d0 + length, 1] += seg * gr


def _synth_whoosh(dur: float = 0.22, f0: float = 350.0, f1: float = 1600.0) -> np.ndarray:
    n = int(dur * SR)
    t = np.linspace(0.0, dur, n, dtype=np.float32)
    rng = np.random.default_rng(1234)
    noise = rng.normal(0.0, 1.0, n).astype(np.float32)
    # Simple moving-average lowpass + frequency-swept sine modulation
    kernel = np.ones(18, dtype=np.float32) / 18.0
    smooth = np.convolve(noise, kernel, mode="same")
    sweep = np.sin(2.0 * np.pi * (f0 * t + 0.5 * (f1 - f0) * t * t / dur))
    env = np.maximum(0.0, np.sin(np.pi * (t / dur))) ** 1.3
    return (smooth * 0.75 + smooth * sweep * 0.65) * env


def _synth_clang(dur: float = 0.55, base_f: float = 1180.0) -> np.ndarray:
    n = int(dur * SR)
    t = np.linspace(0.0, dur, n, dtype=np.float32)
    # Inharmonic metallic sword partials
    partials = [(1.0, 1.0, 9.0), (1.63, 0.7, 11.0), (2.41, 0.55, 14.0), (3.78, 0.35, 18.0), (5.12, 0.2, 22.0)]
    sig = np.zeros(n, dtype=np.float32)
    for ratio, amp, damp in partials:
        sig += amp * np.sin(2.0 * np.pi * base_f * ratio * t) * np.exp(-damp * t)
    # Sharp impact transient
    rng = np.random.default_rng(int(base_f))
    burst = rng.normal(0.0, 1.0, n).astype(np.float32) * np.exp(-120.0 * t)
    return (sig * 0.55 + burst * 0.75)


def _synth_shatter(dur: float = 0.75) -> np.ndarray:
    n = int(dur * SR)
    rng = np.random.default_rng(505)
    out = np.zeros(n, dtype=np.float32)
    # Initial sharp slice + cascading stick/wood clatter taps
    t = np.linspace(0.0, dur, n, dtype=np.float32)
    out += rng.normal(0.0, 0.7, n).astype(np.float32) * np.exp(-28.0 * t)
    for _ in range(18):
        dt = rng.uniform(0.04, 0.62)
        idx = int(dt * SR)
        cl = int(0.04 * SR)
        if idx + cl < n:
            ct = np.linspace(0.0, 0.04, cl, dtype=np.float32)
            f = rng.uniform(520, 1950)
            tap = np.sin(2.0 * np.pi * f * ct) * np.exp(-85.0 * ct) * rng.uniform(0.15, 0.42)
            out[idx:idx + cl] += tap
    return out


def _synth_taiko(dur: float = 0.35, f_start: float = 135.0, f_end: float = 52.0) -> np.ndarray:
    n = int(dur * SR)
    t = np.linspace(0.0, dur, n, dtype=np.float32)
    freq = f_end + (f_start - f_end) * np.exp(-22.0 * t)
    phase = 2.0 * np.pi * np.cumsum(freq) / SR
    body = np.sin(phase) * np.exp(-9.5 * t)
    rng = np.random.default_rng(88)
    slap = rng.normal(0.0, 0.45, n).astype(np.float32) * np.exp(-95.0 * t)
    return body + slap


def _synth_wave_roar(dur: float = 2.8) -> np.ndarray:
    """Deep bass rumble + tearing energy sweep for Purple Boss distortion wave."""
    n = int(dur * SR)
    t = np.linspace(0.0, dur, n, dtype=np.float32)
    env = np.minimum(1.0, t / 0.25) * np.minimum(1.0, (dur - t) / 0.35)
    sub = np.sin(2.0 * np.pi * (58.0 + 18.0 * np.sin(2.0 * np.pi * 3.5 * t)) * t)
    mid = np.sin(2.0 * np.pi * (175.0 + 95.0 * np.sin(2.0 * np.pi * 6.0 * t)) * t) * 0.45
    rng = np.random.default_rng(707)
    noise = rng.normal(0.0, 1.0, n).astype(np.float32)
    kernel = np.ones(12, dtype=np.float32) / 12.0
    tear = np.convolve(noise, kernel, mode="same") * (0.5 + 0.5 * np.sin(2.0 * np.pi * 8.0 * t))
    return (sub * 0.75 + mid + tear * 0.65) * env


def _synth_iai_shing(dur: float = 0.65) -> np.ndarray:
    n = int(dur * SR)
    t = np.linspace(0.0, dur, n, dtype=np.float32)
    sig = (
        np.sin(2.0 * np.pi * 2450.0 * t) * np.exp(-7.5 * t)
        + 0.6 * np.sin(2.0 * np.pi * 3680.0 * t) * np.exp(-9.5 * t)
        + 0.4 * np.sin(2.0 * np.pi * 5120.0 * t) * np.exp(-12.0 * t)
    )
    rng = np.random.default_rng(911)
    cut = rng.normal(0.0, 0.9, n).astype(np.float32) * np.exp(-55.0 * t)
    return sig * 0.55 + cut * 0.65


def _synth_thud(dur: float = 0.42) -> np.ndarray:
    n = int(dur * SR)
    t = np.linspace(0.0, dur, n, dtype=np.float32)
    freq = 44.0 + 75.0 * np.exp(-32.0 * t)
    phase = 2.0 * np.pi * np.cumsum(freq) / SR
    return np.sin(phase) * np.exp(-11.0 * t) * 1.1


def synthesize_episode_audio(episode: dict, wav_path: str):
    """Render full stereo 16-bit WAV synced to episode duration, audio_cues, and silence_windows."""
    duration = float(episode["duration"])
    n_samples = int(duration * SR)
    mix = np.zeros((n_samples, 2), dtype=np.float32)

    # 1. Atmospheric intro guzheng (D minor pentatonic) + soft bamboo-flute drone (0.0 .. 4.2s)
    intro_notes = [
        (0.15, 293.66, 1.8, -0.2),   # D4
        (0.85, 349.23, 1.6, 0.15),   # F4
        (1.55, 440.00, 1.8, -0.1),   # A4
        (2.35, 392.00, 1.5, 0.2),    # G4
        (3.15, 293.66, 1.6, 0.0),    # D4
    ]
    for t0, freq, dur, pan in intro_notes:
        _add_mono(mix, _karplus_pluck(freq, dur, decay=0.9965), t0, gain=0.28, pan=pan)

    # Soft bamboo flute drone in intro
    drone_n = int(min(4.4, duration) * SR)
    dt = np.linspace(0.0, drone_n / SR, drone_n, dtype=np.float32)
    flute_env = np.minimum(1.0, dt / 0.8) * np.minimum(1.0, (drone_n / SR - dt) / 0.8)
    flute = (
        np.sin(2.0 * np.pi * (587.33 + 3.5 * np.sin(2.0 * np.pi * 4.5 * dt)) * dt) * 0.06
        + np.sin(2.0 * np.pi * 293.66 * dt) * 0.045
    ) * flute_env
    _add_mono(mix, flute, 0.0, gain=0.85, pan=0.0)

    # 2. Combat taiko drum rhythm + tension bass (4.2s .. 22.3s)
    combat_start = episode.get("combat_music_start", 4.2)
    combat_end = episode.get("combat_music_end", 22.3)
    beat = 0.375  # 160 BPM martial pulse
    t_beat = combat_start
    step_idx = 0
    while t_beat < combat_end:
        accent = 0.36 if (step_idx % 4 == 0) else (0.24 if step_idx % 2 == 0 else 0.14)
        f0 = 140.0 if (step_idx % 4 == 0) else 175.0
        _add_mono(mix, _synth_taiko(0.30, f_start=f0, f_end=54.0), t_beat, gain=accent, pan=0.0)
        if step_idx % 8 == 0:
            _add_mono(mix, _karplus_pluck(146.83, 0.9, decay=0.994), t_beat, gain=0.22, pan=-0.25)
        elif step_idx % 8 == 4:
            _add_mono(mix, _karplus_pluck(174.61, 0.9, decay=0.994), t_beat, gain=0.20, pan=0.25)
        t_beat += beat
        step_idx += 1

    # 3. Scripted SFX cues
    for cue in episode.get("audio_cues", []):
        kind = cue["kind"]
        t0 = float(cue["t"])
        gain = float(cue.get("gain", 0.7))
        pan = float(cue.get("pan", 0.0))
        if kind == "unsheathe":
            _add_mono(mix, _synth_iai_shing(0.42), t0, gain=gain * 0.55, pan=pan)
        elif kind == "whoosh":
            _add_mono(mix, _synth_whoosh(cue.get("dur", 0.22)), t0, gain=gain, pan=pan)
        elif kind == "clang":
            _add_mono(mix, _synth_clang(0.55, base_f=cue.get("freq", 1180.0)), t0, gain=gain, pan=pan)
        elif kind == "shatter":
            _add_mono(mix, _synth_shatter(0.75), t0, gain=gain, pan=pan)
        elif kind == "boss_boom":
            _add_mono(mix, _synth_taiko(0.85, f_start=110.0, f_end=36.0), t0, gain=gain * 1.1, pan=pan)
        elif kind == "wave_roar":
            _add_mono(mix, _synth_wave_roar(cue.get("dur", 2.8)), t0, gain=gain, pan=pan)
        elif kind == "iai_flash":
            _add_mono(mix, _synth_iai_shing(0.65), t0, gain=gain, pan=pan)
        elif kind == "thud":
            _add_mono(mix, _synth_thud(0.45), t0, gain=gain, pan=pan)
        elif kind == "end_chord":
            for f, p in [(146.83, -0.3), (220.0, 0.0), (293.66, 0.3)]:
                _add_mono(mix, _karplus_pluck(f, 2.4, decay=0.997), t0, gain=gain * 0.32, pan=p)

    # 4. Enforce absolute dead-silence windows (e.g., 1.0s+ dramatic back-to-back pause)
    for sw in episode.get("silence_windows", []):
        s0 = max(0, int(float(sw["start"]) * SR))
        s1 = min(n_samples, int(float(sw["end"]) * SR))
        # Tiny 15ms anti-click ramp at edges
        ramp = min(int(0.015 * SR), (s1 - s0) // 4)
        if ramp > 0:
            mix[s0:s0 + ramp] *= np.linspace(1.0, 0.0, ramp, dtype=np.float32)[:, None]
            mix[s1 - ramp:s1] *= np.linspace(0.0, 1.0, ramp, dtype=np.float32)[:, None]
        mix[s0 + ramp:s1 - ramp] = 0.0

    # Soft limiter & normalize
    peak = float(np.max(np.abs(mix))) + 1e-6
    if peak > 0.92:
        mix = np.tanh(mix / peak * 1.15) * 0.90

    mix = np.nan_to_num(mix, nan=0.0, posinf=1.0, neginf=-1.0)
    pcm = (np.clip(mix, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(wav_path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
