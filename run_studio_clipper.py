"""Studio-Grade Autonomous Clipper Pipeline (run_studio_clipper.py).

Orchestrates end-to-end deterministic short-form video generation:
  Stage 1: Ingest & Viral Hotspot Discovery (viral_hotspot.py)
           - Downloads high-res video (up to 2160p) + YouTube Most Replayed heatmap.
           - Extracts 16kHz mono audio and computes librosa loudness/energy spikes.
           - Transcribes English words via faster-whisper (small.en, CPU int8).
           - Queries Gemini 2.5 Flash grounded in MOOD_EDITOR_SKILL.md with strict word snapping.
  Stage 2: Beat-Synced Studio Audio Mastering (audio_engine.py)
           - Generates structured edit_plan.json with mood BGM routing and librosa beat grids.
           - Slices speech commentary and mixes ducked BGM (sidechaincompress), timed SFX,
             master limiter, and YouTube Shorts EBU R128 loudness normalization.
  Stage 3: Deterministic HyperFrames Rendering (render_hyperframes.py)
           - Stages self-contained 6-layer 1080x1920 DOM/Canvas composition from hyperframes_template/.
           - Validates composition with npx hyperframes lint and hyperframes check.
           - Renders 30fps vertical MP4 canvas in low-memory safe mode.
           - Muxes rendered video with mastered studio audio into ./studio_clips/clip_XX_final.mp4.

Built-in Quality Gate:
  - 1080x1920 resolution & file size > 500 KB.
  - Active audio stream & duration between 18s and 50s.
  - edit_plan.json verification (non-empty words, hook kicker, main title, >= 1 mood/SFX event).
"""

import argparse
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import audio_engine
import render_hyperframes
import viral_hotspot

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("studio_clipper")

DEFAULT_TARGET_URL = "https://youtu.be/_nSjfe3k6Ss"
DEFAULT_WORK_DIR = Path("./work")
DEFAULT_OUTPUT_DIR = Path("./studio_clips")
DEFAULT_TEMPLATE_DIR = Path("./hyperframes_template")
DEFAULT_ASSETS_DIR = Path("./assets")


class StudioClipperError(Exception):
    """Base exception for Studio Clipper errors."""
    pass


class PreflightValidationError(StudioClipperError):
    """Raised when environment prerequisites are missing."""
    pass


class QualityGateFailureError(StudioClipperError):
    """Raised when rendered clips fail Quality Gate validation."""
    pass


# ==============================================================================
# 1. Vulnerability Prevention: 1-Second Pre-Flight Environment Check
# ==============================================================================

def validate_preflight_environment(
    template_dir: Path = DEFAULT_TEMPLATE_DIR,
    assets_dir: Path = DEFAULT_ASSETS_DIR,
) -> Dict[str, Any]:
    """Validate all tools and credentials in < 1 second before doing heavy work."""
    errors: List[str] = []

    # 1. Check GEMINI_API_KEY
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        errors.append(
            "[FAIL] Missing GEMINI_API_KEY environment variable.\n"
            "       Fix: Add GEMINI_API_KEY=your_key to .env or run:\n"
            "       $env:GEMINI_API_KEY=\"your_key\" (PowerShell) / set GEMINI_API_KEY=your_key (CMD)"
        )

    # 2. Check Node.js >= 22
    node_ok, node_msg = render_hyperframes.check_node_version(min_major=22)
    if not node_ok:
        errors.append(
            f"[FAIL] Node.js 22+ requirement not met: {node_msg}\n"
            "       Fix: Install Node.js 22+ from https://nodejs.org or via winget: winget install OpenJS.NodeJS"
        )

    # 3. Check FFmpeg and FFprobe binaries
    ff_ok, ff_bin, pr_bin, ff_msg = render_hyperframes.check_ffmpeg_binaries()
    if not ff_ok:
        errors.append(
            f"[FAIL] FFmpeg/FFprobe requirement not met: {ff_msg}\n"
            "       Fix: Install FFmpeg and verify ffmpeg.exe & ffprobe.exe are on system PATH."
        )

    # 4. Check Template & Fonts
    if not template_dir.is_dir():
        errors.append(
            f"[FAIL] HyperFrames template directory not found at '{template_dir}'.\n"
            "       Fix: Ensure hyperframes_template/ exists with index.html, meta.json, and assets."
        )
    else:
        fonts_ok, missing = render_hyperframes.verify_font_assets(template_dir / "assets")
        if not fonts_ok:
            errors.append(
                f"[FAIL] Missing bundled zero-latency fonts in {template_dir / 'assets' / 'fonts'}: {missing}\n"
                "       Fix: Place Montserrat-ExtraBold.ttf and Poppins-Black.ttf in assets/fonts/."
            )

    if errors:
        sep = "=" * 80
        report = "\n".join([sep, "PRE-FLIGHT ENVIRONMENT VALIDATION FAILED", sep] + errors + [sep])
        logger.error(report)
        raise PreflightValidationError(report)

    logger.info("Pre-flight environment validation passed (Gemini API, Node.js 22+, FFmpeg/FFprobe, Fonts).")
    return {
        "ok": True,
        "ffmpeg_bin": ff_bin,
        "ffprobe_bin": pr_bin,
        "node_version": node_msg,
    }


# ==============================================================================
# 2. Word-Level Alignment & Edit Plan Synthesis
# ==============================================================================

def align_words_to_clip_window(
    transcript_words: List[Dict[str, Any]],
    start_sec: float,
    end_sec: float,
    leadin_pad: float = 0.25,
    tail_pad: float = 0.35,
) -> List[Dict[str, Any]]:
    """Filter and offset transcript words for [start_sec, end_sec] relative to 0.0s."""
    clip_words: List[Dict[str, Any]] = []
    window_start = max(0.0, start_sec - leadin_pad)
    window_end = end_sec + tail_pad

    for item in transcript_words:
        w_start = float(item.get("start", 0.0))
        w_end = float(item.get("end", w_start + 0.1))
        word_text = str(item.get("word", "")).strip()

        if not word_text:
            continue

        if window_start <= w_start <= window_end:
            rel_start = max(0.0, round(w_start - start_sec, 2))
            rel_end = max(rel_start + 0.05, round(w_end - start_sec, 2))
            clip_words.append({
                "word": word_text,
                "start": rel_start,
                "end": rel_end,
                "mood": item.get("mood", "normal"),
            })

    return clip_words


# ==============================================================================
# 3. Built-In Quality Gate Verification
# ==============================================================================

@dataclass
class ClipVerificationRecord:
    clip_id: str
    output_path: str
    resolution: str
    file_size_bytes: int
    file_size_mb: float
    duration_sec: float
    has_audio: bool
    viral_score: int
    overall_mood: str
    hook_kicker: str
    main_title: str
    words_count: int
    mood_events_count: int
    sfx_events_count: int
    passed: bool
    issues: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def probe_clip_media(clip_path: Path, ffprobe_bin: str) -> Dict[str, Any]:
    """Inspect clip media parameters using ffprobe."""
    cmd = [
        ffprobe_bin,
        "-v", "error",
        "-show_entries", "stream=codec_type,codec_name,width,height:format=duration,size",
        "-of", "json",
        str(clip_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        return {"ok": False, "error": proc.stderr.strip()}

    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {"ok": False, "error": "Invalid ffprobe JSON"}

    streams = data.get("streams", [])
    fmt = data.get("format", {})

    width, height = 0, 0
    has_audio = False
    for s in streams:
        if s.get("codec_type") == "video":
            width = int(s.get("width", 0))
            height = int(s.get("height", 0))
        elif s.get("codec_type") == "audio":
            has_audio = True

    duration = float(fmt.get("duration", 0.0))
    size_bytes = int(fmt.get("size", clip_path.stat().st_size if clip_path.is_file() else 0))

    return {
        "ok": True,
        "width": width,
        "height": height,
        "resolution": f"{width}x{height}",
        "duration": duration,
        "has_audio": has_audio,
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024 * 1024), 2),
    }


def verify_studio_quality_gate(
    clips: List[Dict[str, Any]],
    edit_plans: Dict[str, Dict[str, Any]],
    output_dir: Path,
    ffprobe_bin: str,
) -> Tuple[bool, List[ClipVerificationRecord]]:
    """Strictly inspect every generated file in studio_clips/ and edit_plan.json.

    Criteria:
      1. Resolution is exactly 1080x1920 (9:16 vertical).
      2. File size > 500 KB (512,000 bytes).
      3. Active audio stream detected.
      4. Duration is between 18.0s and 50.0s.
      5. edit_plan.json contains non-empty spoken words, hook kicker, main title,
         and at least 1 mood or SFX event.
    """
    all_passed = True
    records: List[ClipVerificationRecord] = []

    for c in clips:
        clip_id = c.get("clip_id", "clip_01")
        plan = edit_plans.get(clip_id, {})
        clip_file = output_dir / f"{clip_id}_final.mp4"

        issues: List[str] = []
        if not clip_file.is_file():
            issues.append(f"Rendered file does not exist: {clip_file.name}")
            records.append(ClipVerificationRecord(
                clip_id=clip_id,
                output_path=str(clip_file.resolve()),
                resolution="N/A",
                file_size_bytes=0,
                file_size_mb=0.0,
                duration_sec=0.0,
                has_audio=False,
                viral_score=c.get("viral_score", 0),
                overall_mood=c.get("overall_mood", "unknown"),
                hook_kicker=plan.get("hook_kicker", c.get("hook_kicker", "")),
                main_title=plan.get("main_title", c.get("main_title", "")),
                words_count=len(plan.get("words", [])),
                mood_events_count=len(plan.get("mood_events", [])),
                sfx_events_count=len(plan.get("sfx_events", [])),
                passed=False,
                issues=issues,
            ))
            all_passed = False
            continue

        # Media probe
        probe = probe_clip_media(clip_file, ffprobe_bin)
        if not probe.get("ok"):
            issues.append(f"ffprobe media probe failed: {probe.get('error')}")

        width = probe.get("width", 0)
        height = probe.get("height", 0)
        size_bytes = probe.get("size_bytes", 0)
        duration = probe.get("duration", 0.0)
        has_audio = probe.get("has_audio", False)

        # 1. Resolution check
        if width != 1080 or height != 1920:
            issues.append(f"Resolution is {width}x{height}, strictly expected 1080x1920.")

        # 2. File size check (> 500 KB)
        if size_bytes <= 500 * 1024:
            issues.append(f"File size {size_bytes} bytes ({probe.get('size_mb')} MB) is <= 500 KB minimum.")

        # 3. Audio stream check
        if not has_audio:
            issues.append("No active audio stream detected in final clip.")

        # 4. Duration check (18s - 50s)
        if duration < 18.0 or duration > 50.0:
            issues.append(f"Clip duration {duration:.2f}s outside acceptable 18s-50s short-form window.")

        # 5. edit_plan.json checks
        words = plan.get("words", [])
        hook_kicker = str(plan.get("hook_kicker", c.get("hook_kicker", ""))).strip()
        main_title = str(plan.get("main_title", c.get("main_title", ""))).strip()
        mood_events = plan.get("mood_events", [])
        sfx_events = plan.get("sfx_events", [])

        if not words:
            issues.append("edit_plan.json contains 0 spoken words; real subtitles are required.")

        if not hook_kicker:
            issues.append("edit_plan.json missing required top hook_kicker headline.")

        if not main_title:
            issues.append("edit_plan.json missing required main_title.")

        if len(mood_events) == 0 and len(sfx_events) == 0:
            issues.append("edit_plan.json must contain at least 1 mood panel or SFX event.")

        passed = len(issues) == 0
        if not passed:
            all_passed = False

        records.append(ClipVerificationRecord(
            clip_id=clip_id,
            output_path=str(clip_file.resolve()),
            resolution=f"{width}x{height}",
            file_size_bytes=size_bytes,
            file_size_mb=probe.get("size_mb", 0.0),
            duration_sec=round(duration, 2),
            has_audio=has_audio,
            viral_score=c.get("viral_score", 0),
            overall_mood=c.get("overall_mood", "unknown"),
            hook_kicker=hook_kicker,
            main_title=main_title,
            words_count=len(words),
            mood_events_count=len(mood_events),
            sfx_events_count=len(sfx_events),
            passed=passed,
            issues=issues,
        ))

    return all_passed, records


# ==============================================================================
# 4. Summary Table & Benchmark Logging
# ==============================================================================

def print_summary_table(
    records: List[ClipVerificationRecord],
    stage_timings: Dict[str, float],
) -> None:
    """Print clean summary table and local CPU benchmark breakdown."""
    sep = "=" * 110
    thin = "-" * 110

    print("\n" + sep)
    print("GTA 6 STUDIO CLIPPER PIPELINE SUMMARY & QUALITY GATE REPORT")
    print(sep)

    header = (
        f"{'Clip ID':<9} | {'Status':<6} | {'Dur':<6} | {'Score':<5} | "
        f"{'Mood':<11} | {'Words':<5} | {'Events':<6} | {'Size':<8} | {'Hook & Title':<38}"
    )
    print(header)
    print(thin)

    for r in records:
        status = "PASSED" if r.passed else "FAILED"
        dur_str = f"{r.duration_sec:.1f}s"
        score_str = f"{r.viral_score}"
        events_str = f"{r.mood_events_count + r.sfx_events_count} cues"
        size_str = f"{r.file_size_mb:.2f} MB"
        hook_title = f"{r.hook_kicker} | {r.main_title}"
        if len(hook_title) > 37:
            hook_title = hook_title[:34] + "..."

        row = (
            f"{r.clip_id:<9} | {status:<6} | {dur_str:<6} | {score_str:<5} | "
            f"{r.overall_mood:<11} | {r.words_count:<5} | {events_str:<6} | {size_str:<8} | {hook_title:<38}"
        )
        print(row)
        if not r.passed:
            for issue in r.issues:
                print(f"   [!] Issue: {issue}")

    print(thin)
    print("STAGE PERFORMANCE BENCHMARK (Local CPU Timings):")
    for stage_name, elapsed in stage_timings.items():
        print(f"  * {stage_name:<45} : {elapsed:>6.2f}s")
    total_time = sum(stage_timings.values())
    print(f"  * {'TOTAL END-TO-END PIPELINE RUNTIME':<45} : {total_time:>6.2f}s")
    print(sep + "\n")


# ==============================================================================
# 5. Work Directory Cleanup
# ==============================================================================

def cleanup_intermediate_work(work_dir: Path, keep_work: bool) -> None:
    """Clean up staging compositions while preserving essential source assets."""
    if keep_work:
        logger.info(f"Preserving intermediate work artifacts in {work_dir} (--keep-work enabled).")
        return

    logger.info(f"Cleaning up temporary composition staging directories in {work_dir}...")
    try:
        for item in work_dir.iterdir():
            if item.is_dir() and item.name.startswith("hf_"):
                shutil.rmtree(item, ignore_errors=True)
            elif item.is_file() and (item.name.endswith("_mixed.wav") or item.name.startswith("slice_")):
                item.unlink(missing_ok=True)
    except Exception as exc:
        logger.warning(f"Error during work directory cleanup: {exc}")


# ==============================================================================
# 6. End-to-End Master Pipeline Runner
# ==============================================================================

def run_studio_pipeline(
    url: str = DEFAULT_TARGET_URL,
    max_clips: int = 3,
    work_dir: Path = DEFAULT_WORK_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    template_dir: Path = DEFAULT_TEMPLATE_DIR,
    assets_dir: Path = DEFAULT_ASSETS_DIR,
    keep_work: bool = False,
    skip_render: bool = False,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute end-to-end studio pipeline: Hotspots -> Audio Mastering -> HyperFrames Render."""
    total_t0 = time.time()
    stage_timings: Dict[str, float] = {}

    work_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Pre-Flight Environment Validation
    logger.info("Executing Pre-Flight Environment Validation...")
    env_info = validate_preflight_environment(template_dir=template_dir, assets_dir=assets_dir)
    ffprobe_bin = env_info["ffprobe_bin"]
    ffmpeg_bin = env_info["ffmpeg_bin"]

    # --------------------------------------------------------------------------
    # STAGE 1: Ingest & Viral Hotspot Discovery (viral_hotspot.py)
    # --------------------------------------------------------------------------
    logger.info(">>> [STAGE 1/3] INGEST & VIRAL HOTSPOT DISCOVERY (viral_hotspot.py)")
    s1_t0 = time.time()

    hotspot_clips = viral_hotspot.run_hotspot_pipeline(
        url=url,
        work_dir=work_dir,
        max_clips=max_clips,
        api_key=api_key or os.environ.get("GEMINI_API_KEY"),
    )

    stage_timings["Stage 1: Ingest & Viral Discovery"] = round(time.time() - s1_t0, 2)
    logger.info(
        f"[STAGE 1 COMPLETE] Found {len(hotspot_clips)} candidate(s) in "
        f"{stage_timings['Stage 1: Ingest & Viral Discovery']:.2f}s."
    )

    # Load master transcript words
    transcript_path = work_dir / "transcript.json"
    transcript_words: List[Dict[str, Any]] = []
    if transcript_path.is_file():
        try:
            transcript_words = json.loads(transcript_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning(f"Could not load transcript.json: {exc}")

    # --------------------------------------------------------------------------
    # STAGE 2: Beat-Synced Studio Audio Mastering (audio_engine.py)
    # --------------------------------------------------------------------------
    logger.info(">>> [STAGE 2/3] BEAT-SYNCED AUDIO MASTERING (audio_engine.py)")
    s2_t0 = time.time()

    source_video = work_dir / "source.mp4"
    audio_wav = work_dir / "audio_16k.wav"
    audio_source = audio_wav if audio_wav.is_file() else source_video

    edit_plans: Dict[str, Dict[str, Any]] = {}
    mixed_audio_files: Dict[str, Path] = {}

    for i, clip in enumerate(hotspot_clips, 1):
        clip_id = f"clip_{i:02d}"
        clip["clip_id"] = clip_id
        start_sec = float(clip.get("start_sec", 0.0))
        end_sec = float(clip.get("end_sec", start_sec + 30.0))
        dur_sec = round(end_sec - start_sec, 2)

        # Align spoken words offset to 0.0s
        clip_words = align_words_to_clip_window(transcript_words, start_sec, end_sec)
        clip["words"] = clip_words

        # Generate structured edit_plan.json
        plan_path = work_dir / f"{clip_id}_edit_plan.json"
        plan_dict = audio_engine.generate_edit_plan(
            clip_data=clip,
            assets_dir=assets_dir,
            output_path=plan_path,
        )
        plan_dict["words"] = clip_words
        plan_dict["hook_kicker"] = clip.get("hook_kicker", "HOW IS THIS POSSIBLE?! 🔥")
        plan_dict["main_title"] = clip.get("main_title", "GTA 6 GAMEPLAY MOMENT 🔥")
        plan_dict["highlight_words"] = clip.get("highlight_words", [])
        plan_dict["mood_events"] = clip.get("mood_events", [])
        plan_dict["viral_score"] = clip.get("viral_score", 90)
        plan_path.write_text(json.dumps(plan_dict, indent=2), encoding="utf-8")
        edit_plans[clip_id] = plan_dict

        # Master Studio Audio Mix (auto-ducking + timed SFX + EBU loudnorm)
        mixed_audio_out = work_dir / f"{clip_id}_mixed.wav"
        audio_engine.mix_clip_audio(
            input_path=audio_source,
            output_path=mixed_audio_out,
            start_sec=start_sec,
            end_sec=end_sec,
            mood=clip.get("overall_mood", "hype"),
            sfx_cues=plan_dict.get("sfx_events", []),
            assets_dir=assets_dir,
            ffmpeg_bin=ffmpeg_bin,
        )
        mixed_audio_files[clip_id] = mixed_audio_out

    stage_timings["Stage 2: Audio Mastering & Beat Alignment"] = round(time.time() - s2_t0, 2)
    logger.info(
        f"[STAGE 2 COMPLETE] Mastered audio for {len(hotspot_clips)} clip(s) in "
        f"{stage_timings['Stage 2: Audio Mastering & Beat Alignment']:.2f}s."
    )

    # --------------------------------------------------------------------------
    # STAGE 3: Deterministic HyperFrames Rendering (render_hyperframes.py)
    # --------------------------------------------------------------------------
    logger.info(">>> [STAGE 3/3] DETERMINISTIC HYPERFRAMES RENDERING (render_hyperframes.py)")
    s3_t0 = time.time()

    rendered_clips_info: List[Dict[str, Any]] = []

    if not skip_render:
        for i, clip in enumerate(hotspot_clips, 1):
            clip_id = f"clip_{i:02d}"
            plan_data = edit_plans[clip_id]
            mixed_audio_path = mixed_audio_files[clip_id]

            logger.info(f"Rendering HyperFrames Short {i}/{len(hotspot_clips)}: {clip_id}...")
            render_result = render_hyperframes.render_clip(
                edit_plan=plan_data,
                template_dir=template_dir,
                output_dir=output_dir,
                work_dir=work_dir,
                source_video=source_video,
                mixed_audio=mixed_audio_path,
                low_memory_mode=True,
                fps=30,
            )
            rendered_clips_info.append(render_result)
    else:
        logger.info("[SKIP RENDER] Skipping HyperFrames rendering as requested (--skip-render).")

    stage_timings["Stage 3: HyperFrames Render & Mux"] = round(time.time() - s3_t0, 2)
    logger.info(
        f"[STAGE 3 COMPLETE] Rendered {len(rendered_clips_info)} clip(s) in "
        f"{stage_timings['Stage 3: HyperFrames Render & Mux']:.2f}s."
    )

    # --------------------------------------------------------------------------
    # Built-In Quality Gate
    # --------------------------------------------------------------------------
    qg_t0 = time.time()
    quality_passed = True
    records: List[ClipVerificationRecord] = []

    if not skip_render:
        logger.info("Running Built-In Pre-Publish Quality Gate...")
        quality_passed, records = verify_studio_quality_gate(
            clips=hotspot_clips,
            edit_plans=edit_plans,
            output_dir=output_dir,
            ffprobe_bin=ffprobe_bin,
        )
    stage_timings["Quality Gate Verification"] = round(time.time() - qg_t0, 2)

    # Print Report
    print_summary_table(records=records, stage_timings=stage_timings)

    # Cleanup staging directories
    cleanup_intermediate_work(work_dir=work_dir, keep_work=keep_work)

    total_time = round(time.time() - total_t0, 2)
    if not quality_passed and not skip_render:
        raise QualityGateFailureError(
            f"Quality Gate failed for one or more generated clips in {output_dir}."
        )

    return {
        "ok": quality_passed,
        "clips": [r.to_dict() for r in records],
        "timings": stage_timings,
        "total_elapsed_sec": total_time,
    }


# ==============================================================================
# 7. CLI Entry Point
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="End-to-End Studio Short-Form Clipper Engine (viral_hotspot -> audio_engine -> render_hyperframes)"
    )
    parser.add_argument(
        "--url",
        type=str,
        default=None,
        help=f"English YouTube Video URL (default interactive prompt or {DEFAULT_TARGET_URL})",
    )
    parser.add_argument(
        "--max-clips",
        type=int,
        default=3,
        help="Maximum candidate clips to produce (default: 3)",
    )
    parser.add_argument(
        "--keep-work",
        action="store_true",
        help="Keep all intermediate work/ staging files for debugging",
    )
    parser.add_argument(
        "--work-dir",
        type=str,
        default=str(DEFAULT_WORK_DIR),
        help="Working directory for intermediate artifacts (default: ./work)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help="Destination directory for final studio clips (default: ./studio_clips)",
    )
    parser.add_argument(
        "--template-dir",
        type=str,
        default=str(DEFAULT_TEMPLATE_DIR),
        help="Path to hyperframes_template directory",
    )
    parser.add_argument(
        "--assets-dir",
        type=str,
        default=str(DEFAULT_ASSETS_DIR),
        help="Path to root assets directory",
    )
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Run fast 1-second environment check and exit immediately",
    )
    parser.add_argument(
        "--skip-render",
        action="store_true",
        help="Execute hotspot discovery and audio mastering without full headless render",
    )

    args = parser.parse_args()

    # Preflight Check Only
    if args.preflight_only:
        try:
            report = validate_preflight_environment(
                template_dir=Path(args.template_dir),
                assets_dir=Path(args.assets_dir),
            )
            print(json.dumps(report, indent=2))
            sys.exit(0)
        except PreflightValidationError as err:
            print(str(err), file=sys.stderr)
            sys.exit(1)

    # Handle Target URL
    target_url = args.url
    if not target_url:
        if sys.stdin.isatty():
            prompt_val = input(f"Enter English YouTube URL [default: {DEFAULT_TARGET_URL}]: ").strip()
            target_url = prompt_val if prompt_val else DEFAULT_TARGET_URL
        else:
            target_url = DEFAULT_TARGET_URL

    try:
        run_studio_pipeline(
            url=target_url,
            max_clips=args.max_clips,
            work_dir=Path(args.work_dir),
            output_dir=Path(args.output_dir),
            template_dir=Path(args.template_dir),
            assets_dir=Path(args.assets_dir),
            keep_work=args.keep_work,
            skip_render=args.skip_render,
        )
    except StudioClipperError as err:
        logger.error(f"[PIPELINE FAILED] {err}")
        sys.exit(1)
    except Exception as exc:
        logger.exception(f"[UNEXPECTED ERROR] {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
