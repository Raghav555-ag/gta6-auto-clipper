"""Studio-Grade Beat-Synced Audio Engine (audio_engine.py).

Implements end-to-end audio intelligence for viral short-form gaming:
1. Auto-Generated Starter Audio Assets:
   - Programmatically synthesizes punchy SFX via numpy/scipy:
     * whoosh.wav (filtered white-noise sweep with Hann envelope)
     * pop.wav (short pitch-bent sine bubble)
     * boom.wav (deep 55Hz sub-bass drop for 💀 moments)
     * hit.wav (crisp transient impact with snap)
   - Programmatically synthesizes 3 rhythmic, loopable starter BGM beds:
     * funny.wav (~120 BPM comedic bounce)
     * sigma_crazy.wav (~130 BPM driving dark phonk/trap rhythm)
     * hype.wav (~128 BPM high-energy pulse)
   - Automatically prefers any custom .mp3/.wav files dropped into ./assets/bgm/ or ./assets/sfx/.
2. Beat-Grid Extraction (librosa):
   - Extracts exact beat timestamps and tempo from mood BGM tracks using librosa.beat.beat_track.
   - Loops/extrapolates beat timestamps (beats_sec) relative to clip start (0.0s) across clip duration.
   - Provides mathematical BPM interval fallback if transients are diffuse or beat detection returns empty.
   - Generates and writes structured edit_plan.json for each clip.
3. Studio Audio Mixing (FFmpeg filtergraphs):
   - Slices commentary voice for [start_sec, end_sec].
   - Dynamic BGM Auto-Ducking: sidechaincompress triggered by creator voice (threshold=0.03:ratio=4:attack=50:release=350)
     lowering music to -22dB during speech and rising softly during natural pauses.
   - Timed Micro SFX Layering: Places mood-matched SFX (pop, boom, whoosh, hit) plus opening whoosh at 0.0s
     at -14dB to -18dB using adelay and amix=normalize=0.
   - Final Limiter & EBU R128 Loudness Normalization: Master limiter (alimiter=limit=0.95) and loudnorm
     (I=-14, TP=-1.5, LRA=11) matching YouTube Shorts platform standards without digital clipping.
"""

import argparse
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

try:
    import numpy as np
except ImportError:
    np = None

try:
    import scipy.io.wavfile as wavfile
except ImportError:
    wavfile = None

try:
    import librosa
except ImportError:
    librosa = None

try:
    import imageio_ffmpeg
except ImportError:
    imageio_ffmpeg = None

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("audio_engine")

DEFAULT_ASSETS_DIR = Path("./assets")
DEFAULT_BGM_DIR = DEFAULT_ASSETS_DIR / "bgm"
DEFAULT_SFX_DIR = DEFAULT_ASSETS_DIR / "sfx"


# ==============================================================================
# 1. FFmpeg Binary Discovery & Media Probing
# ==============================================================================

def get_ffmpeg_binary() -> str:
    """Locate functional FFmpeg executable across PATH, imageio-ffmpeg, or standard locations."""
    env_ffmpeg = os.environ.get("FFMPEG_PATH") or os.environ.get("FFMPEG_BINARY")
    if env_ffmpeg and Path(env_ffmpeg).is_file():
        return str(Path(env_ffmpeg).resolve())

    path_ffmpeg = shutil.which("ffmpeg")
    if path_ffmpeg:
        return path_ffmpeg

    if imageio_ffmpeg is not None:
        try:
            return imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            pass

    win_paths = [
        Path("C:/ffmpeg/bin/ffmpeg.exe"),
        Path("C:/Program Files/ffmpeg/bin/ffmpeg.exe"),
    ]
    for p in win_paths:
        if p.is_file():
            return str(p.resolve())

    raise RuntimeError("FFmpeg executable not found. Please ensure FFmpeg is on PATH.")


def get_audio_duration(file_path: Union[str, Path], ffmpeg_bin: Optional[str] = None) -> float:
    """Determine duration of media file in seconds using FFmpeg probe."""
    p = Path(file_path).resolve()
    if not p.is_file():
        return 0.0

    bin_path = ffmpeg_bin or get_ffmpeg_binary()
    probe_cmd = [bin_path, "-hide_banner", "-i", str(p)]
    proc = subprocess.run(probe_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    dur_match = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.\d+)", proc.stderr)
    if dur_match:
        h, m, s = dur_match.groups()
        return int(h) * 3600 + int(m) * 60 + float(s)
    return 30.0


def has_video_stream(file_path: Union[str, Path], ffmpeg_bin: Optional[str] = None) -> bool:
    """Check if input file contains a video stream."""
    p = Path(file_path).resolve()
    if not p.is_file():
        return False
    bin_path = ffmpeg_bin or get_ffmpeg_binary()
    probe_cmd = [bin_path, "-hide_banner", "-i", str(p)]
    proc = subprocess.run(probe_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return "Video:" in proc.stderr


# ==============================================================================
# 2. Programmatic Starter Asset Synthesis (numpy / scipy)
# ==============================================================================

def write_wav(
    path: Union[str, Path],
    audio_signal: Any,
    sample_rate: int = 44100,
) -> Path:
    """Write float numpy array (-1.0 to 1.0) or python list to a 16-bit PCM WAV file."""
    out_path = Path(path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if np is not None:
        arr = np.asarray(audio_signal, dtype=np.float32)
        arr = np.clip(arr, -1.0, 1.0)
        pcm_data = (arr * 32767.0).astype(np.int16)
        if wavfile is not None:
            wavfile.write(str(out_path), sample_rate, pcm_data)
            return out_path

    # Fallback to pure python wave module
    import struct
    import wave

    n_samples = len(audio_signal)
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        data = bytearray()
        for sample in audio_signal:
            val = max(-1.0, min(1.0, float(sample)))
            sample_int = int(val * 32767.0)
            data.extend(struct.pack("<h", sample_int))
        wf.writeframes(data)

    return out_path


def generate_whoosh(path: Path, duration_sec: float = 0.40, sample_rate: int = 44100) -> Path:
    """Synthesize clean 0.4s filtered swept white-noise with Hann envelope."""
    n_samples = int(duration_sec * sample_rate)
    t = np.linspace(0, duration_sec, n_samples, endpoint=False, dtype=np.float32)
    # Hann window envelope
    env = 0.5 * (1.0 - np.cos(2.0 * np.pi * t / duration_sec))
    # Swept tone layer (250Hz -> 850Hz -> 250Hz)
    freq = 250.0 + 600.0 * np.sin(np.pi * t / duration_sec)
    tone = np.sin(2.0 * np.pi * freq * t)
    # Band-limited shaped noise
    noise = np.random.uniform(-1.0, 1.0, n_samples).astype(np.float32)
    signal = env * (0.65 * noise + 0.35 * tone) * 0.75
    return write_wav(path, signal, sample_rate)


def generate_pop(path: Path, duration_sec: float = 0.07, sample_rate: int = 44100) -> Path:
    """Synthesize snappy 0.07s pitch-bent sine bubble pop."""
    n_samples = int(duration_sec * sample_rate)
    t = np.linspace(0, duration_sec, n_samples, endpoint=False, dtype=np.float32)
    env = np.exp(-42.0 * t / duration_sec)
    freq = 1400.0 - 950.0 * (t / duration_sec)
    signal = env * 0.85 * np.sin(2.0 * np.pi * freq * t)
    return write_wav(path, signal, sample_rate)


def generate_boom(path: Path, duration_sec: float = 0.85, sample_rate: int = 44100) -> Path:
    """Synthesize deep 55Hz sub-bass cinematic drop for climax & 💀 moments."""
    n_samples = int(duration_sec * sample_rate)
    t = np.linspace(0, duration_sec, n_samples, endpoint=False, dtype=np.float32)
    env = np.exp(-4.2 * t / duration_sec)
    # Smooth pitch glide from 92Hz down to 48Hz
    freq = 92.0 - 44.0 * (t / duration_sec)
    sub = np.sin(2.0 * np.pi * freq * t)
    harmonic = 0.25 * np.sin(4.0 * np.pi * freq * t)
    signal = env * 0.90 * (sub + harmonic)
    return write_wav(path, signal, sample_rate)


def generate_hit(path: Path, duration_sec: float = 0.25, sample_rate: int = 44100) -> Path:
    """Synthesize crisp transient impact with snappy transient burst."""
    n_samples = int(duration_sec * sample_rate)
    t = np.linspace(0, duration_sec, n_samples, endpoint=False, dtype=np.float32)
    env = np.exp(-28.0 * t / duration_sec)
    freq = 240.0 - 180.0 * (t / duration_sec)
    transient_click = np.random.uniform(-1.0, 1.0, n_samples).astype(np.float32) * np.exp(-90.0 * t / duration_sec)
    signal = env * 0.80 * np.sin(2.0 * np.pi * freq * t) + 0.45 * transient_click
    return write_wav(path, signal, sample_rate)


def generate_bgm_funny(
    path: Path,
    bpm: float = 120.0,
    bars: int = 2,
    sample_rate: int = 44100,
) -> Path:
    """Synthesize a ~120 BPM comedic bouncy loop with rhythmic kicks & playful woodblock."""
    beat_dur = 60.0 / bpm
    total_beats = bars * 4
    total_dur = total_beats * beat_dur
    n_samples = int(total_dur * sample_rate)
    t = np.linspace(0, total_dur, n_samples, endpoint=False, dtype=np.float32)
    sig = np.zeros(n_samples, dtype=np.float32)

    # Percussive kicks & woodblocks on each beat
    for b in range(total_beats):
        t_start = b * beat_dur
        idx = int(t_start * sample_rate)
        # Kick on beat
        k_len = int(0.12 * sample_rate)
        if idx + k_len <= len(sig):
            tk = np.linspace(0, 0.12, k_len, endpoint=False, dtype=np.float32)
            kick = 0.70 * np.sin(2.0 * np.pi * (140.0 * np.exp(-30.0 * tk) + 40.0) * tk) * np.exp(-22.0 * tk)
            sig[idx:idx + k_len] += kick

        # Playful woodblock tick on off-beat
        idx_off = int((t_start + 0.5 * beat_dur) * sample_rate)
        wb_len = int(0.04 * sample_rate)
        if idx_off + wb_len <= len(sig):
            tw = np.linspace(0, 0.04, wb_len, endpoint=False, dtype=np.float32)
            wb = 0.32 * np.sin(2.0 * np.pi * 880.0 * tw) * np.exp(-60.0 * tw)
            sig[idx_off:idx_off + wb_len] += wb

    # Playful C-major bouncy chord backing
    chord_freqs = [261.63, 329.63, 392.00]
    for f in chord_freqs:
        sig += 0.08 * np.sin(2.0 * np.pi * f * t) * (0.5 + 0.5 * np.cos(2.0 * np.pi * (t / beat_dur)))

    # Master loop fade envelope to ensure seamless tiling
    fade_len = int(0.02 * sample_rate)
    sig[:fade_len] *= np.linspace(0, 1, fade_len)
    sig[-fade_len:] *= np.linspace(1, 0, fade_len)

    return write_wav(path, sig * 0.75, sample_rate)


def generate_bgm_sigma_crazy(
    path: Path,
    bpm: float = 130.0,
    bars: int = 2,
    sample_rate: int = 44100,
) -> Path:
    """Synthesize a ~130 BPM driving dark phonk/trap rhythm with deep 808s and sharp hats."""
    beat_dur = 60.0 / bpm
    total_beats = bars * 4
    total_dur = total_beats * beat_dur
    n_samples = int(total_dur * sample_rate)
    t = np.linspace(0, total_dur, n_samples, endpoint=False, dtype=np.float32)
    sig = np.zeros(n_samples, dtype=np.float32)

    # 808 Kicks on beats 0, 2, 4, 6
    kick_beats = [0, 2, 4, 6]
    for b in kick_beats:
        idx = int(b * beat_dur * sample_rate)
        k_len = int(0.24 * sample_rate)
        if idx + k_len <= len(sig):
            tk = np.linspace(0, 0.24, k_len, endpoint=False, dtype=np.float32)
            kick = 0.85 * np.sin(2.0 * np.pi * (115.0 * np.exp(-16.0 * tk) + 42.0) * tk) * np.exp(-10.0 * tk)
            sig[idx:idx + k_len] += kick

    # Rapid trap hi-hats every 16th note
    sixteenth = beat_dur / 4.0
    for s in range(bars * 16):
        idx_h = int(s * sixteenth * sample_rate)
        h_len = int(0.02 * sample_rate)
        if idx_h + h_len <= len(sig):
            th = np.linspace(0, 0.02, h_len, endpoint=False, dtype=np.float32)
            hat = 0.18 * np.random.uniform(-1.0, 1.0, h_len).astype(np.float32) * np.exp(-120.0 * th)
            sig[idx_h:idx_h + h_len] += hat

    # Sinister dark sub-bass drone (55Hz / 110Hz)
    sig += 0.15 * np.sin(2.0 * np.pi * 55.0 * t) + 0.08 * np.sin(2.0 * np.pi * 110.0 * t)

    fade_len = int(0.02 * sample_rate)
    sig[:fade_len] *= np.linspace(0, 1, fade_len)
    sig[-fade_len:] *= np.linspace(1, 0, fade_len)

    return write_wav(path, sig * 0.75, sample_rate)


def generate_bgm_hype(
    path: Path,
    bpm: float = 128.0,
    bars: int = 2,
    sample_rate: int = 44100,
) -> Path:
    """Synthesize a ~128 BPM high-energy pulse with 4-on-the-floor kick & upbeat synths."""
    beat_dur = 60.0 / bpm
    total_beats = bars * 4
    total_dur = total_beats * beat_dur
    n_samples = int(total_dur * sample_rate)
    t = np.linspace(0, total_dur, n_samples, endpoint=False, dtype=np.float32)
    sig = np.zeros(n_samples, dtype=np.float32)

    # 4-on-the-floor driving kick
    for b in range(total_beats):
        idx = int(b * beat_dur * sample_rate)
        k_len = int(0.14 * sample_rate)
        if idx + k_len <= len(sig):
            tk = np.linspace(0, 0.14, k_len, endpoint=False, dtype=np.float32)
            kick = 0.80 * np.sin(2.0 * np.pi * (160.0 * np.exp(-35.0 * tk) + 50.0) * tk) * np.exp(-20.0 * tk)
            sig[idx:idx + k_len] += kick

        # Open hat on upbeat
        idx_off = int((b * beat_dur + 0.5 * beat_dur) * sample_rate)
        oh_len = int(0.08 * sample_rate)
        if idx_off + oh_len <= len(sig):
            toh = np.linspace(0, 0.08, oh_len, endpoint=False, dtype=np.float32)
            ohat = 0.22 * np.random.uniform(-1.0, 1.0, oh_len).astype(np.float32) * np.exp(-35.0 * toh)
            sig[idx_off:idx_off + oh_len] += ohat

    # Energizing pulsating synth chord
    sig += 0.14 * np.sin(2.0 * np.pi * 220.0 * t) * (0.5 + 0.5 * np.sin(2.0 * np.pi * (t / beat_dur)))

    fade_len = int(0.02 * sample_rate)
    sig[:fade_len] *= np.linspace(0, 1, fade_len)
    sig[-fade_len:] *= np.linspace(1, 0, fade_len)

    return write_wav(path, sig * 0.75, sample_rate)


def ensure_starter_assets(
    assets_dir: Union[str, Path] = DEFAULT_ASSETS_DIR,
) -> Dict[str, Any]:
    """Ensure assets directories exist and synthesize punchy starter SFX and BGM beds.

    Checks:
    - SFX: whoosh.wav, pop.wav, boom.wav, hit.wav
    - BGM: funny.wav (~120 BPM), sigma_crazy.wav (~130 BPM), hype.wav (~128 BPM)

    Returns:
        Dict[str, Any]: Dictionary detailing available and generated assets.
    """
    base = Path(assets_dir).resolve()
    bgm_dir = base / "bgm"
    sfx_dir = base / "sfx"

    bgm_dir.mkdir(parents=True, exist_ok=True)
    sfx_dir.mkdir(parents=True, exist_ok=True)

    # 1. Setup SFX Assets
    sfx_manifest = {
        "whoosh": (sfx_dir / "whoosh.wav", generate_whoosh),
        "pop": (sfx_dir / "pop.wav", generate_pop),
        "boom": (sfx_dir / "boom.wav", generate_boom),
        "hit": (sfx_dir / "hit.wav", generate_hit),
    }

    generated_sfx = []
    for sfx_name, (file_path, gen_func) in sfx_manifest.items():
        if not file_path.exists() or file_path.stat().st_size == 0:
            gen_func(file_path)
            generated_sfx.append(file_path.name)

    if generated_sfx:
        logger.info("Synthesized starter SFX assets in %s: %s", sfx_dir.name, ", ".join(generated_sfx))

    sfx_readme = sfx_dir / "README.md"
    if not sfx_readme.exists():
        sfx_readme.write_text(
            "# Sound Effects (SFX) Directory\n\n"
            "Drop custom royalty-free sound effects here:\n"
            "- `whoosh.wav`: Soft camera sweep for hook header & transitions\n"
            "- `pop.wav`: Quick bubble pop for funny NPC callouts & subtitle pops\n"
            "- `boom.wav`: Deep 55Hz sub-bass cinematic impact for climax / 💀 moments\n"
            "- `hit.wav`: Crisp transient impact for crashes & collisions\n\n"
            "If any file is missing, clean starter WAVs are automatically synthesized.\n",
            encoding="utf-8",
        )

    # 2. Setup BGM Assets
    bgm_manifest = {
        "funny": (bgm_dir / "funny.wav", generate_bgm_funny),
        "sigma_crazy": (bgm_dir / "sigma_crazy.wav", generate_bgm_sigma_crazy),
        "hype": (bgm_dir / "hype.wav", generate_bgm_hype),
    }

    generated_bgm = []
    for mood_name, (file_path, gen_func) in bgm_manifest.items():
        if not file_path.exists() or file_path.stat().st_size == 0:
            gen_func(file_path)
            generated_bgm.append(file_path.name)

    if generated_bgm:
        logger.info("Synthesized starter rhythmic BGM loops in %s: %s", bgm_dir.name, ", ".join(generated_bgm))

    bgm_readme = bgm_dir / "README.md"
    if not bgm_readme.exists():
        bgm_readme.write_text(
            "# Background Music (BGM) Directory\n\n"
            "Drop custom royalty-free background music tracks (.wav, .mp3, .m4a) here.\n"
            "The audio engine matches tracks by mood:\n"
            "- `funny.wav` (~120 BPM comedic bounce)\n"
            "- `sigma_crazy.wav` (~130 BPM driving dark phonk/trap rhythm)\n"
            "- `hype.wav` (~128 BPM high-energy pulse)\n\n"
            "Real user files dropped here are automatically preferred over synthetic starters.\n",
            encoding="utf-8",
        )

    all_bgm = [str(p) for p in (list(bgm_dir.glob("*.mp3")) + list(bgm_dir.glob("*.wav")) + list(bgm_dir.glob("*.m4a")))]
    all_sfx = {k: str(v[0]) for k, v in sfx_manifest.items() if v[0].exists()}

    return {
        "bgm_dir": str(bgm_dir),
        "sfx_dir": str(sfx_dir),
        "sfx_available": all_sfx,
        "bgm_tracks": all_bgm,
        "generated_sfx": generated_sfx,
        "generated_bgm": generated_bgm,
    }


# ==============================================================================
# 3. Mood BGM Selection & Beat-Grid Extraction
# ==============================================================================

def select_bgm_for_mood(
    mood: str,
    bgm_dir: Union[str, Path] = DEFAULT_BGM_DIR,
) -> Optional[Path]:
    """Select the best mood-matched BGM track, prioritizing user custom files."""
    b_dir = Path(bgm_dir).resolve()
    if not b_dir.is_dir():
        return None

    clean_mood = mood.lower().strip()
    mood_aliases = {
        "funny": ["funny", "laugh", "humor", "comedy"],
        "sigma_crazy": ["sigma_crazy", "sigma", "crazy", "phonk", "trap", "dark"],
        "hype": ["hype", "shock_impact", "shock", "action", "energy", "intense"],
    }

    # Identify target keywords for requested mood
    target_keywords = mood_aliases.get(clean_mood, [clean_mood])

    candidates = list(b_dir.glob("*.mp3")) + list(b_dir.glob("*.wav")) + list(b_dir.glob("*.m4a"))
    if not candidates:
        return None

    # 1. Exact or keyword match
    for cand in candidates:
        stem = cand.stem.lower()
        for kw in target_keywords:
            if kw in stem:
                return cand

    # 2. Fallback to any starter mood match
    if clean_mood in ("laugh", "funny"):
        f_cand = b_dir / "funny.wav"
        if f_cand.exists():
            return f_cand
    elif clean_mood in ("sigma_crazy", "sigma"):
        s_cand = b_dir / "sigma_crazy.wav"
        if s_cand.exists():
            return s_cand
    elif clean_mood in ("hype", "shock_impact", "shock"):
        h_cand = b_dir / "hype.wav"
        if h_cand.exists():
            return h_cand

    # 3. Default to first candidate
    return candidates[0]


def extract_beat_grid(
    bgm_path: Union[str, Path],
    clip_duration: Optional[float] = None,
    default_bpm: float = 120.0,
) -> Tuple[float, List[float]]:
    """Extract beat grid from a BGM audio file using librosa with mathematical fallback.

    Args:
        bgm_path: Path to BGM audio file (.wav, .mp3, etc.)
        clip_duration: Optional total duration in seconds to extrapolate beat grid across.
        default_bpm: Default BPM to fallback on if beat tracking cannot detect tempo.

    Returns:
        Tuple[float, List[float]]: (bpm, beats_sec)
        where beats_sec is a list of beat timestamps in seconds relative to clip start 0.0s.
    """
    path = Path(bgm_path).resolve()
    if not path.is_file():
        logger.warning("BGM file not found: %s. Using mathematical default BPM.", path)
        interval = 60.0 / default_bpm
        dur = clip_duration if (clip_duration and clip_duration > 0) else 30.0
        beats = [round(i * interval, 3) for i in range(int(dur / interval) + 1)]
        return default_bpm, beats

    estimated_bpm = default_bpm
    base_beats: List[float] = []
    loop_duration = 0.0

    if librosa is not None:
        try:
            y, sr = librosa.load(str(path), sr=22050, mono=True)
            loop_duration = float(len(y)) / float(sr)
            tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
            if tempo is not None:
                tempo_val = float(np.atleast_1d(tempo)[0])
                if tempo_val > 0 and not np.isnan(tempo_val):
                    estimated_bpm = round(tempo_val, 1)

            if len(beat_frames) > 0:
                frame_times = librosa.frames_to_time(beat_frames, sr=sr)
                base_beats = [round(float(t), 3) for t in frame_times]
        except Exception as exc:
            logger.warning("Librosa beat tracking encountered error on %s: %s. Using fallback.", path.name, exc)

    # If beat frames were diffuse or empty, synthesize mathematical beat grid for the loop
    if not base_beats:
        interval = 60.0 / estimated_bpm
        dur_loop = loop_duration if loop_duration > 0 else (4.0 * (60.0 / estimated_bpm))
        curr = 0.0
        while curr <= dur_loop:
            base_beats.append(round(curr, 3))
            curr += interval

    # If clip_duration is provided, tile or extrapolate beats across full clip length
    if clip_duration is not None and clip_duration > 0:
        tiled_beats: List[float] = []
        if loop_duration > 0 and base_beats:
            loop_idx = 0
            while True:
                offset = loop_idx * loop_duration
                if offset > clip_duration:
                    break
                for b in base_beats:
                    t = round(offset + b, 3)
                    if t <= clip_duration:
                        tiled_beats.append(t)
                    else:
                        break
                loop_idx += 1
        else:
            interval = 60.0 / estimated_bpm
            curr = 0.0
            while curr <= clip_duration:
                tiled_beats.append(round(curr, 3))
                curr += interval

        tiled_beats = sorted(list(set(tiled_beats)))
        return estimated_bpm, tiled_beats

    return estimated_bpm, sorted(list(set(base_beats)))


# ==============================================================================
# 4. Structured Edit Plan Generation (edit_plan.json)
# ==============================================================================

@dataclass
class SfxEvent:
    time_sec: float
    sfx_name: str
    volume_db: float = -16.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def sanitize_sfx_events(
    raw_cues: Optional[List[Union[Dict[str, Any], SfxEvent]]],
    clip_duration: float,
    add_opening_whoosh: bool = True,
    max_sfx: int = 4,
) -> List[SfxEvent]:
    """Sanitize, deduplicate, and clamp SFX cues adhering to STYLE.md restraint rules."""
    sanitized: List[SfxEvent] = []

    if add_opening_whoosh:
        sanitized.append(SfxEvent(time_sec=0.05, sfx_name="whoosh", volume_db=-16.0))

    if raw_cues:
        for cue in raw_cues:
            if isinstance(cue, SfxEvent):
                t = cue.time_sec
                name = cue.sfx_name
                vol = cue.volume_db
            elif isinstance(cue, dict):
                t = float(cue.get("time_sec", cue.get("timestamp_sec", 0.0)))
                name = str(cue.get("sfx_name", cue.get("sfx", cue.get("type", "pop"))))
                vol = float(cue.get("volume_db", -16.0))
            else:
                continue

            if 0.0 <= t <= max(0.5, clip_duration - 0.2):
                clean_name = name.lower().strip()
                if clean_name not in ("whoosh", "pop", "boom", "hit"):
                    clean_name = "pop"
                # Avoid overlapping exactly on opening whoosh
                if abs(t - 0.05) > 0.15:
                    sanitized.append(SfxEvent(time_sec=round(t, 2), sfx_name=clean_name, volume_db=vol))

    sanitized.sort(key=lambda s: s.time_sec)
    return sanitized[:max_sfx]


def generate_edit_plan(
    clip_data: Dict[str, Any],
    bgm_path: Optional[Union[str, Path]] = None,
    assets_dir: Union[str, Path] = DEFAULT_ASSETS_DIR,
    output_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Assemble structured edit_plan.json containing beat grid, mood BGM, and timed SFX.

    Args:
        clip_data: Dictionary representing clip metadata (start_sec, end_sec, mood, titles, etc.)
        bgm_path: Optional explicit BGM audio file path.
        assets_dir: Assets root directory.
        output_path: Optional destination to write edit_plan.json.

    Returns:
        Dict[str, Any]: Complete edit plan data dictionary.
    """
    ensure_starter_assets(assets_dir)
    bgm_dir = Path(assets_dir) / "bgm"

    start_sec = float(clip_data.get("start_sec", 0.0))
    end_sec = float(clip_data.get("end_sec", start_sec + 30.0))
    duration_sec = round(max(1.0, end_sec - start_sec), 2)
    overall_mood = str(clip_data.get("overall_mood", clip_data.get("mood", "hype"))).lower()

    # Resolve BGM
    resolved_bgm = None
    if bgm_path:
        p = Path(bgm_path).resolve()
        if p.is_file():
            resolved_bgm = p
    if not resolved_bgm:
        resolved_bgm = select_bgm_for_mood(overall_mood, bgm_dir)

    # Extract beat grid
    bpm = 120.0
    beats_sec: List[float] = []
    if resolved_bgm:
        bpm, beats_sec = extract_beat_grid(resolved_bgm, clip_duration=duration_sec)

    # Sanitize SFX events
    raw_sfx = clip_data.get("sfx_events", clip_data.get("mood_events", []))
    sanitized_sfx = sanitize_sfx_events(
        raw_cues=raw_sfx,
        clip_duration=duration_sec,
        add_opening_whoosh=True,
    )

    plan = {
        "clip_id": clip_data.get("clip_id", "clip_01"),
        "start_sec": start_sec,
        "end_sec": end_sec,
        "duration_sec": duration_sec,
        "overall_mood": overall_mood,
        "bgm_track": resolved_bgm.name if resolved_bgm else None,
        "bgm_path": str(resolved_bgm.resolve()) if resolved_bgm else None,
        "bpm": bpm,
        "beats_sec": beats_sec,
        "hook_header": {
            "kicker": clip_data.get("hook_kicker", clip_data.get("hook_header", {}).get("kicker", "HOW IS THIS POSSIBLE?! 🔥")),
            "main_title": clip_data.get("main_title", clip_data.get("hook_header", {}).get("main_title", "GTA 6 GAMEPLAY MOMENT 🔥")),
        },
        "viral_score": clip_data.get("viral_score", 90),
        "mood_events": clip_data.get("mood_events", []),
        "sfx_events": [s.to_dict() for s in sanitized_sfx],
        "audio_mix": {
            "bgm_volume_db": -22.0,
            "sfx_volume_db": -16.0,
            "ducking": {
                "threshold": 0.03,
                "ratio": 4.0,
                "attack_ms": 50,
                "release_ms": 350,
            },
            "loudnorm": {
                "i": -14.0,
                "tp": -1.5,
                "lra": 11.0,
            },
        },
    }

    if output_path:
        out_p = Path(output_path).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(plan, indent=2), encoding="utf-8")
        logger.info("Saved edit plan with %d beats to %s", len(beats_sec), out_p.name)

    return plan


# ==============================================================================
# 5. FFmpeg Filtergraph Assembly & Master Mixing
# ==============================================================================

def build_studio_filtergraph(
    has_bgm: bool,
    sfx_files: List[Tuple[Path, float]],
    bgm_volume_db: float = -22.0,
    sfx_volume_db: float = -16.0,
    sidechain_thresh: float = 0.03,
    sidechain_ratio: float = 4.0,
    sidechain_attack: int = 50,
    sidechain_release: int = 350,
) -> str:
    """Construct FFmpeg filtergraph for sidechain ducking, adelay SFX layering, and EBU loudnorm.

    VULNERABILITY PREVENTION:
    - Never clips audio: uses amix=normalize=0 with explicit volume attenuation.
    - Finishes with alimiter and loudnorm to guarantee YouTube Shorts compliance.
    """
    filter_chains = []
    streams_to_mix = []

    # Stream 0: Primary Voice from Video/Audio
    filter_chains.append("[0:a]aformat=channel_layouts=stereo:sample_rates=44100[voice_raw]")
    if has_bgm:
        filter_chains.append("[voice_raw]asplit=2[voice_main][voice_sidechain]")
    else:
        filter_chains.append("[voice_raw]anull[voice_main]")

    streams_to_mix.append("[voice_main]")

    # Stream 1: Background Music (Duckable via sidechaincompress)
    ratio_fmt = f"{int(sidechain_ratio)}" if float(sidechain_ratio).is_integer() else f"{sidechain_ratio}"
    if has_bgm:
        bgm_vol_ratio = 10.0 ** (bgm_volume_db / 20.0)
        filter_chains.append(
            f"[1:a]aformat=channel_layouts=stereo:sample_rates=44100,volume={bgm_vol_ratio:.4f}[bgm_low]"
        )
        filter_chains.append(
            f"[bgm_low][voice_sidechain]sidechaincompress="
            f"threshold={sidechain_thresh}:ratio={ratio_fmt}:attack={sidechain_attack}:release={sidechain_release}[bgm_ducked]"
        )
        streams_to_mix.append("[bgm_ducked]")

    # Streams 2..N: Sound Effects with adelay
    sfx_base_index = 2 if has_bgm else 1
    sfx_vol_ratio = 10.0 ** (sfx_volume_db / 20.0)

    for idx, (path, delay_sec) in enumerate(sfx_files):
        stream_idx = sfx_base_index + idx
        delay_ms = max(0, int(round(delay_sec * 1000.0)))
        filter_chains.append(
            f"[{stream_idx}:a]aformat=channel_layouts=stereo:sample_rates=44100,"
            f"volume={sfx_vol_ratio:.4f},adelay={delay_ms}|{delay_ms}[sfx_{idx}]"
        )
        streams_to_mix.append(f"[sfx_{idx}]")

    # Combine all streams with amix:
    # normalize=0 prevents automatic downward gain scaling that muffles commentary
    mix_inputs_str = "".join(streams_to_mix)
    n_inputs = len(streams_to_mix)
    filter_chains.append(
        f"{mix_inputs_str}amix=inputs={n_inputs}:duration=first:dropout_transition=2:normalize=0[mixed]"
    )

    # Master Limiter & YouTube Shorts Loudness Normalization:
    # I=-14 LUFS, True Peak -1.5dB, Loudness Range 11
    filter_chains.append(
        "[mixed]alimiter=limit=0.95:attack=5:release=50,"
        "loudnorm=I=-14:TP=-1.5:LRA=11[aout]"
    )

    return ";\n".join(filter_chains)


def mix_clip_audio(
    input_path: Union[str, Path],
    output_path: Union[str, Path],
    start_sec: Optional[float] = None,
    end_sec: Optional[float] = None,
    mood: str = "hype",
    sfx_cues: Optional[List[Union[Dict[str, Any], SfxEvent]]] = None,
    bgm_path: Optional[Union[str, Path]] = None,
    assets_dir: Union[str, Path] = DEFAULT_ASSETS_DIR,
    bgm_volume_db: float = -22.0,
    sfx_volume_db: float = -16.0,
    add_opening_whoosh: bool = True,
    ffmpeg_bin: Optional[str] = None,
) -> Path:
    """Mix professional background music and sound effects into a video or audio clip.

    Args:
        input_path: Path to source video or audio file.
        output_path: Destination path for mixed video (.mp4) or mixed audio (.wav).
        start_sec: Optional slice start timestamp in seconds.
        end_sec: Optional slice end timestamp in seconds.
        mood: Overall clip mood ('funny', 'sigma_crazy', 'hype').
        sfx_cues: List of SFX event dicts or SfxEvent objects.
        bgm_path: Optional explicit BGM audio file path.
        assets_dir: Directory containing bgm/ and sfx/ folders.
        bgm_volume_db: Base volume reduction for BGM (default: -22dB).
        sfx_volume_db: Base volume for SFX (default: -16dB).
        add_opening_whoosh: Whether to trigger whoosh at 0.05s for hook banner.
        ffmpeg_bin: Optional FFmpeg binary override.

    Returns:
        Path: Path to final mixed file.
    """
    in_file = Path(input_path).resolve()
    out_file = Path(output_path).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)

    if not in_file.is_file():
        raise FileNotFoundError(f"Input file not found: {in_file}")

    bin_path = ffmpeg_bin or get_ffmpeg_binary()

    # 1. Initialize & Ensure Assets
    assets_info = ensure_starter_assets(assets_dir)
    bgm_dir = Path(assets_info["bgm_dir"])
    sfx_dir = Path(assets_info["sfx_dir"])

    # 2. Determine Clip Duration
    total_in_dur = get_audio_duration(in_file, ffmpeg_bin=bin_path)
    if start_sec is not None and end_sec is not None:
        clip_duration = max(0.5, float(end_sec) - float(start_sec))
    elif start_sec is not None:
        clip_duration = max(0.5, total_in_dur - float(start_sec))
    elif end_sec is not None:
        clip_duration = max(0.5, float(end_sec))
    else:
        clip_duration = total_in_dur if total_in_dur > 0 else 30.0

    # 3. Resolve BGM Track
    active_bgm = None
    if bgm_path:
        b_p = Path(bgm_path).resolve()
        if b_p.is_file():
            active_bgm = b_p
    if not active_bgm:
        active_bgm = select_bgm_for_mood(mood, bgm_dir)

    # 4. Resolve and Sanitize SFX Cues
    sanitized_cues = sanitize_sfx_events(
        raw_cues=sfx_cues,
        clip_duration=clip_duration,
        add_opening_whoosh=add_opening_whoosh,
    )

    resolved_sfx: List[Tuple[Path, float]] = []
    for cue in sanitized_cues:
        clean_name = cue.sfx_name.lower().strip()
        candidate = sfx_dir / f"{clean_name}.wav"
        if not candidate.is_file():
            # Check other extensions
            for ext in [".mp3", ".m4a", ".aac"]:
                cand_ext = sfx_dir / f"{clean_name}{ext}"
                if cand_ext.is_file():
                    candidate = cand_ext
                    break

        if candidate.is_file() and candidate.stat().st_size > 0:
            resolved_sfx.append((candidate, cue.time_sec))
        else:
            logger.warning("SFX file for '%s' not found in %s. Skipping cue at %.2fs.", clean_name, sfx_dir, cue.time_sec)

    has_bgm = active_bgm is not None and active_bgm.is_file()
    if has_bgm:
        logger.info("Using BGM track '%s' (auto-ducking enabled, mood='%s')", active_bgm.name, mood)
    else:
        logger.info("No BGM track found. Continuing with voice & SFX.")

    logger.info("Layering %d subtle SFX cues: %s", len(resolved_sfx), [f"{p.stem}@{t}s" for p, t in resolved_sfx])

    # 5. Build FFmpeg Command
    cmd = [bin_path, "-y"]

    # Slice input if requested
    if start_sec is not None:
        cmd.extend(["-ss", f"{start_sec:.3f}"])
    if end_sec is not None and start_sec is not None:
        cmd.extend(["-t", f"{clip_duration:.3f}"])
    elif end_sec is not None:
        cmd.extend(["-to", f"{end_sec:.3f}"])

    cmd.extend(["-i", str(in_file)])

    # Stream 1: BGM (looped seamlessly)
    if has_bgm:
        cmd.extend(["-stream_loop", "-1", "-i", str(active_bgm)])

    # Streams 2..N: SFX files
    for s_path, _ in resolved_sfx:
        cmd.extend(["-i", str(s_path)])

    filter_complex = build_studio_filtergraph(
        has_bgm=has_bgm,
        sfx_files=resolved_sfx,
        bgm_volume_db=bgm_volume_db,
        sfx_volume_db=sfx_volume_db,
    )

    cmd.extend(["-filter_complex", filter_complex])

    is_out_wav = out_file.suffix.lower() == ".wav"
    has_video = has_video_stream(in_file, ffmpeg_bin=bin_path)

    if is_out_wav or not has_video:
        # Export as WAV or audio-only
        cmd.extend([
            "-map", "[aout]",
            "-c:a", "pcm_s16le",
            "-t", f"{clip_duration:.3f}",
            str(out_file),
        ])
    else:
        # Export as MP4 with video copied
        cmd.extend([
            "-map", "0:v:0",
            "-map", "[aout]",
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", "192k",
            "-shortest",
            str(out_file),
        ])

    logger.info("Executing studio audio mix for %s -> %s...", in_file.name, out_file.name)
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    if proc.returncode != 0:
        logger.error("FFmpeg audio mixing failed (code %d):\n%s", proc.returncode, proc.stderr)
        # Fallback safeguard: if output doesn't exist, copy input if possible
        if not out_file.exists():
            if in_file.suffix.lower() == out_file.suffix.lower():
                shutil.copy2(in_file, out_file)
            else:
                # Transcode or extract raw audio fallback
                fb_cmd = [bin_path, "-y", "-i", str(in_file), "-vn", str(out_file)]
                subprocess.run(fb_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return out_file

    logger.info(
        "Successfully mixed audio with ducked BGM & normalized loudness: %s (%.2f MB)",
        out_file.name,
        out_file.stat().st_size / (1024 * 1024),
    )
    return out_file


# ==============================================================================
# 6. CLI Entry Point
# ==============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Studio-Grade Beat-Synced Audio Engine with BGM Ducking, Timed SFX & Edit Plan Generation"
    )
    parser.add_argument("--input", "-i", type=str, default=None, help="Input video or audio file path")
    parser.add_argument("--output", "-o", type=str, default=None, help="Output mixed file (.wav or .mp4)")
    parser.add_argument("--start", type=float, default=None, help="Slice start time in seconds")
    parser.add_argument("--end", type=float, default=None, help="Slice end time in seconds")
    parser.add_argument("--mood", type=str, default="hype", choices=["funny", "sigma_crazy", "hype", "laugh", "shock_impact"], help="Clip mood vibe")
    parser.add_argument("--sfx-json", type=str, default=None, help="JSON string or file containing sfx/mood cues")
    parser.add_argument("--bgm", type=str, default=None, help="Custom BGM track path")
    parser.add_argument("--assets-dir", type=str, default="./assets", help="Assets folder with bgm/ and sfx/")
    parser.add_argument("--bgm-vol", type=float, default=-22.0, help="BGM baseline volume in dB (default: -22)")
    parser.add_argument("--sfx-vol", type=float, default=-16.0, help="SFX volume in dB (default: -16)")
    parser.add_argument("--plan-out", type=str, default=None, help="Save structured edit_plan.json path")
    parser.add_argument("--ensure-assets", action="store_true", help="Synthesize missing starter assets and exit")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.ensure_assets:
        info = ensure_starter_assets(args.assets_dir)
        print(f"Assets verified in {args.assets_dir}: {len(info['bgm_tracks'])} BGM tracks, {len(info['sfx_available'])} SFX files.")
        sys.exit(0)

    cues_list = None
    if args.sfx_json:
        p = Path(args.sfx_json)
        if p.is_file():
            try:
                cues_list = json.loads(p.read_text(encoding="utf-8"))
            except Exception as e:
                logger.warning("Could not read sfx-json file: %s", e)
        else:
            try:
                cues_list = json.loads(args.sfx_json)
            except Exception:
                pass

    if args.plan_out:
        clip_data = {
            "start_sec": args.start or 0.0,
            "end_sec": args.end or 30.0,
            "overall_mood": args.mood,
            "sfx_events": cues_list or [],
        }
        generate_edit_plan(
            clip_data=clip_data,
            bgm_path=args.bgm,
            assets_dir=args.assets_dir,
            output_path=args.plan_out,
        )

    if args.input and args.output:
        try:
            mix_clip_audio(
                input_path=args.input,
                output_path=args.output,
                start_sec=args.start,
                end_sec=args.end,
                mood=args.mood,
                sfx_cues=cues_list,
                bgm_path=args.bgm,
                assets_dir=args.assets_dir,
                bgm_volume_db=args.bgm_vol,
                sfx_volume_db=args.sfx_vol,
            )
        except Exception as exc:
            logger.error("[FATAL ERROR] Audio mixing failed: %s", exc)
            sys.exit(1)
