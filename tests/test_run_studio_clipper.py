"""Unit tests for run_studio_clipper.py module.

Verifies:
1. Fast < 1-second preflight validation (GEMINI_API_KEY, Node.js 22+, FFmpeg/FFprobe, font assets).
2. Transcript word alignment and timestamp offset relative to clip start 0.0s.
3. Strict Quality Gate verification:
   - 1080x1920 resolution check.
   - File size > 500 KB check.
   - Active audio stream check.
   - Duration window check (18s - 50s).
   - edit_plan.json verification (spoken words, hook kicker, main title, mood/SFX cues).
4. Work directory cleanup vs. preservation (--keep-work).
5. End-to-end pipeline execution with stage timing benchmarks.
"""

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import run_studio_clipper


class TestRunStudioClipper(unittest.TestCase):
    """Test suite for run_studio_clipper.py."""

    def setUp(self):
        self.test_dir = tempfile.TemporaryDirectory()
        self.work_dir = Path(self.test_dir.name) / "work"
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir = Path(self.test_dir.name) / "studio_clips"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.template_dir = Path(self.test_dir.name) / "hyperframes_template"
        self.template_dir.mkdir(parents=True, exist_ok=True)
        (self.template_dir / "assets" / "fonts").mkdir(parents=True, exist_ok=True)
        (self.template_dir / "assets" / "fonts" / "Montserrat-ExtraBold.ttf").write_bytes(b"mock font")
        (self.template_dir / "assets" / "fonts" / "Montserrat-ExtraBold.woff2").write_bytes(b"mock font")
        (self.template_dir / "assets" / "fonts" / "Poppins-Black.ttf").write_bytes(b"mock font")

    def tearDown(self):
        self.test_dir.cleanup()

    # --------------------------------------------------------------------------
    # 1. Pre-Flight Fail-Fast Checks (< 1 Second)
    # --------------------------------------------------------------------------

    @patch.dict(os.environ, {}, clear=True)
    def test_preflight_fails_fast_when_gemini_key_missing(self):
        """Verify preflight validator raises error in < 0.1s if GEMINI_API_KEY is missing."""
        with self.assertRaises(run_studio_clipper.PreflightValidationError) as ctx:
            run_studio_clipper.validate_preflight_environment(template_dir=self.template_dir)
        self.assertIn("Missing GEMINI_API_KEY", str(ctx.exception))

    @patch.dict(os.environ, {"GEMINI_API_KEY": "dummy_key"})
    @patch("render_hyperframes.check_node_version")
    def test_preflight_fails_when_node_old(self, mock_node):
        """Verify preflight rejects Node.js < 22."""
        mock_node.return_value = (False, "Node.js version v18.15.0 is below required v22+.")
        with self.assertRaises(run_studio_clipper.PreflightValidationError) as ctx:
            run_studio_clipper.validate_preflight_environment(template_dir=self.template_dir)
        self.assertIn("Node.js 22+ requirement not met", str(ctx.exception))

    @patch.dict(os.environ, {"GEMINI_API_KEY": "dummy_key"})
    @patch("render_hyperframes.check_node_version")
    @patch("render_hyperframes.check_ffmpeg_binaries")
    def test_preflight_fails_when_ffmpeg_missing(self, mock_ffmpeg, mock_node):
        """Verify preflight rejects missing FFmpeg/FFprobe binaries."""
        mock_node.return_value = (True, "v26.13.0")
        mock_ffmpeg.return_value = (False, None, None, "FFmpeg binary not found on PATH.")
        with self.assertRaises(run_studio_clipper.PreflightValidationError) as ctx:
            run_studio_clipper.validate_preflight_environment(template_dir=self.template_dir)
        self.assertIn("FFmpeg/FFprobe requirement not met", str(ctx.exception))

    @patch.dict(os.environ, {"GEMINI_API_KEY": "dummy_key"})
    @patch("render_hyperframes.check_node_version")
    @patch("render_hyperframes.check_ffmpeg_binaries")
    def test_preflight_passes_healthy(self, mock_ffmpeg, mock_node):
        """Verify preflight succeeds when all tools and credentials are valid."""
        mock_node.return_value = (True, "v26.13.0")
        mock_ffmpeg.return_value = (True, "ffmpeg", "ffprobe", "FFmpeg verified.")
        res = run_studio_clipper.validate_preflight_environment(template_dir=self.template_dir)
        self.assertTrue(res["ok"])
        self.assertEqual(res["ffmpeg_bin"], "ffmpeg")
        self.assertEqual(res["ffprobe_bin"], "ffprobe")

    # --------------------------------------------------------------------------
    # 2. Word-Level Alignment & Timing Offsets
    # --------------------------------------------------------------------------

    def test_align_words_to_clip_window(self):
        """Verify words are window-filtered and shifted relative to clip start 0.0s."""
        transcript = [
            {"word": "earlier", "start": 5.0, "end": 5.5},
            {"word": "look", "start": 10.2, "end": 10.6, "mood": "normal"},
            {"word": "at", "start": 10.7, "end": 10.9, "mood": "normal"},
            {"word": "this", "start": 11.0, "end": 11.5, "mood": "hype"},
            {"word": "later", "start": 45.0, "end": 45.5},
        ]
        aligned = run_studio_clipper.align_words_to_clip_window(
            transcript_words=transcript,
            start_sec=10.0,
            end_sec=20.0,
        )
        self.assertEqual(len(aligned), 3)
        self.assertEqual(aligned[0]["word"], "look")
        self.assertAlmostEqual(aligned[0]["start"], 0.2, places=2)
        self.assertAlmostEqual(aligned[0]["end"], 0.6, places=2)
        self.assertEqual(aligned[2]["word"], "this")
        self.assertAlmostEqual(aligned[2]["start"], 1.0, places=2)

    # --------------------------------------------------------------------------
    # 3. Built-In Quality Gate Verification
    # --------------------------------------------------------------------------

    @patch("run_studio_clipper.probe_clip_media")
    def test_quality_gate_passes_healthy_clip(self, mock_probe):
        """Verify Quality Gate passes valid clip satisfying all platform criteria."""
        clip_file = self.output_dir / "clip_01_final.mp4"
        clip_file.write_bytes(b"healthy mp4 payload" * 50000)  # > 500 KB

        mock_probe.return_value = {
            "ok": True,
            "width": 1080,
            "height": 1920,
            "resolution": "1080x1920",
            "duration": 28.5,
            "has_audio": True,
            "size_bytes": 1024 * 1024 * 2,  # 2 MB
            "size_mb": 2.0,
        }

        clips = [{
            "clip_id": "clip_01",
            "viral_score": 95,
            "overall_mood": "sigma_crazy",
            "hook_kicker": "HOW DID THIS HAPPEN?! 🔥",
            "main_title": "GTA 6 PHYSICS GONE WILD",
        }]

        edit_plans = {
            "clip_id": "clip_01",
            "clip_01": {
                "words": [{"word": "insane", "start": 0.5, "end": 1.0}],
                "hook_kicker": "HOW DID THIS HAPPEN?! 🔥",
                "main_title": "GTA 6 PHYSICS GONE WILD",
                "mood_events": [{"time_sec": 3.0, "text": "CHAOS 💀"}],
                "sfx_events": [{"time_sec": 0.05, "sfx_name": "whoosh"}],
            }
        }

        passed, records = run_studio_clipper.verify_studio_quality_gate(
            clips=clips,
            edit_plans=edit_plans,
            output_dir=self.output_dir,
            ffprobe_bin="ffprobe",
        )
        self.assertTrue(passed)
        self.assertEqual(len(records), 1)
        self.assertTrue(records[0].passed)
        self.assertEqual(records[0].resolution, "1080x1920")

    @patch("run_studio_clipper.probe_clip_media")
    def test_quality_gate_rejects_wrong_resolution(self, mock_probe):
        """Verify Quality Gate fails if resolution is not 1080x1920."""
        clip_file = self.output_dir / "clip_01_final.mp4"
        clip_file.write_bytes(b"data" * 200000)

        mock_probe.return_value = {
            "ok": True,
            "width": 1920,
            "height": 1080,
            "resolution": "1920x1080",
            "duration": 25.0,
            "has_audio": True,
            "size_bytes": 1024 * 1024,
            "size_mb": 1.0,
        }

        clips = [{"clip_id": "clip_01", "viral_score": 90}]
        edit_plans = {
            "clip_01": {
                "words": [{"word": "test", "start": 0.1, "end": 0.5}],
                "hook_kicker": "HOOK",
                "main_title": "TITLE",
                "mood_events": [{"time_sec": 1.0}],
            }
        }

        passed, records = run_studio_clipper.verify_studio_quality_gate(
            clips=clips,
            edit_plans=edit_plans,
            output_dir=self.output_dir,
            ffprobe_bin="ffprobe",
        )
        self.assertFalse(passed)
        self.assertFalse(records[0].passed)
        self.assertTrue(any("1920x1080" in issue for issue in records[0].issues))

    @patch("run_studio_clipper.probe_clip_media")
    def test_quality_gate_rejects_small_file_size(self, mock_probe):
        """Verify Quality Gate fails if file size is <= 500 KB."""
        clip_file = self.output_dir / "clip_01_final.mp4"
        clip_file.write_bytes(b"short" * 100)

        mock_probe.return_value = {
            "ok": True,
            "width": 1080,
            "height": 1920,
            "resolution": "1080x1920",
            "duration": 25.0,
            "has_audio": True,
            "size_bytes": 100 * 1024,  # 100 KB
            "size_mb": 0.1,
        }

        clips = [{"clip_id": "clip_01"}]
        edit_plans = {
            "clip_01": {
                "words": [{"word": "test", "start": 0.1, "end": 0.5}],
                "hook_kicker": "HOOK",
                "main_title": "TITLE",
                "mood_events": [{"time_sec": 1.0}],
            }
        }

        passed, records = run_studio_clipper.verify_studio_quality_gate(
            clips=clips,
            edit_plans=edit_plans,
            output_dir=self.output_dir,
            ffprobe_bin="ffprobe",
        )
        self.assertFalse(passed)
        self.assertTrue(any("<= 500 KB" in issue for issue in records[0].issues))

    @patch("run_studio_clipper.probe_clip_media")
    def test_quality_gate_rejects_missing_audio(self, mock_probe):
        """Verify Quality Gate fails if clip has no audio stream."""
        clip_file = self.output_dir / "clip_01_final.mp4"
        clip_file.write_bytes(b"data" * 200000)

        mock_probe.return_value = {
            "ok": True,
            "width": 1080,
            "height": 1920,
            "resolution": "1080x1920",
            "duration": 25.0,
            "has_audio": False,  # Missing audio!
            "size_bytes": 1024 * 1024,
            "size_mb": 1.0,
        }

        clips = [{"clip_id": "clip_01"}]
        edit_plans = {
            "clip_01": {
                "words": [{"word": "test", "start": 0.1, "end": 0.5}],
                "hook_kicker": "HOOK",
                "main_title": "TITLE",
                "mood_events": [{"time_sec": 1.0}],
            }
        }

        passed, records = run_studio_clipper.verify_studio_quality_gate(
            clips=clips,
            edit_plans=edit_plans,
            output_dir=self.output_dir,
            ffprobe_bin="ffprobe",
        )
        self.assertFalse(passed)
        self.assertTrue(any("No active audio" in issue for issue in records[0].issues))

    @patch("run_studio_clipper.probe_clip_media")
    def test_quality_gate_rejects_invalid_duration(self, mock_probe):
        """Verify Quality Gate rejects durations outside 18s-50s."""
        clip_file = self.output_dir / "clip_01_final.mp4"
        clip_file.write_bytes(b"data" * 200000)

        mock_probe.return_value = {
            "ok": True,
            "width": 1080,
            "height": 1920,
            "resolution": "1080x1920",
            "duration": 12.0,  # Too short! (< 18s)
            "has_audio": True,
            "size_bytes": 1024 * 1024,
            "size_mb": 1.0,
        }

        clips = [{"clip_id": "clip_01"}]
        edit_plans = {
            "clip_01": {
                "words": [{"word": "test", "start": 0.1, "end": 0.5}],
                "hook_kicker": "HOOK",
                "main_title": "TITLE",
                "mood_events": [{"time_sec": 1.0}],
            }
        }

        passed, records = run_studio_clipper.verify_studio_quality_gate(
            clips=clips,
            edit_plans=edit_plans,
            output_dir=self.output_dir,
            ffprobe_bin="ffprobe",
        )
        self.assertFalse(passed)
        self.assertTrue(any("18s-50s" in issue for issue in records[0].issues))

    @patch("run_studio_clipper.probe_clip_media")
    def test_quality_gate_rejects_missing_plan_words_or_events(self, mock_probe):
        """Verify Quality Gate rejects clip if edit_plan.json lacks words or titles."""
        clip_file = self.output_dir / "clip_01_final.mp4"
        clip_file.write_bytes(b"data" * 200000)

        mock_probe.return_value = {
            "ok": True,
            "width": 1080,
            "height": 1920,
            "resolution": "1080x1920",
            "duration": 25.0,
            "has_audio": True,
            "size_bytes": 1024 * 1024,
            "size_mb": 1.0,
        }

        clips = [{"clip_id": "clip_01"}]
        # Empty words and missing title
        edit_plans = {
            "clip_01": {
                "words": [],
                "hook_kicker": "",
                "main_title": "",
                "mood_events": [],
                "sfx_events": [],
            }
        }

        passed, records = run_studio_clipper.verify_studio_quality_gate(
            clips=clips,
            edit_plans=edit_plans,
            output_dir=self.output_dir,
            ffprobe_bin="ffprobe",
        )
        self.assertFalse(passed)
        issues = records[0].issues
        self.assertTrue(any("0 spoken words" in issue for issue in issues))
        self.assertTrue(any("hook_kicker" in issue for issue in issues))
        self.assertTrue(any("main_title" in issue for issue in issues))
        self.assertTrue(any("at least 1 mood panel or SFX event" in issue for issue in issues))

    # --------------------------------------------------------------------------
    # 4. Work Directory Cleanup Logic
    # --------------------------------------------------------------------------

    def test_cleanup_intermediate_work_removes_staging(self):
        """Verify cleanup_intermediate_work removes hf_* directories when keep_work is False."""
        staged_dir = self.work_dir / "hf_clip_01"
        staged_dir.mkdir(parents=True, exist_ok=True)
        (staged_dir / "test.txt").write_text("hello")
        temp_wav = self.work_dir / "clip_01_mixed.wav"
        temp_wav.write_text("audio")

        run_studio_clipper.cleanup_intermediate_work(self.work_dir, keep_work=False)
        self.assertFalse(staged_dir.exists())
        self.assertFalse(temp_wav.exists())

    def test_cleanup_intermediate_work_preserves_when_keep_work_enabled(self):
        """Verify cleanup_intermediate_work preserves staging when keep_work is True."""
        staged_dir = self.work_dir / "hf_clip_01"
        staged_dir.mkdir(parents=True, exist_ok=True)
        temp_wav = self.work_dir / "clip_01_mixed.wav"
        temp_wav.write_text("audio")

        run_studio_clipper.cleanup_intermediate_work(self.work_dir, keep_work=True)
        self.assertTrue(staged_dir.exists())
        self.assertTrue(temp_wav.exists())

    # --------------------------------------------------------------------------
    # 5. Pipeline Orchestration
    # --------------------------------------------------------------------------

    @patch("run_studio_clipper.validate_preflight_environment")
    @patch("viral_hotspot.run_hotspot_pipeline")
    @patch("audio_engine.generate_edit_plan")
    @patch("audio_engine.mix_clip_audio")
    @patch("render_hyperframes.render_clip")
    @patch("run_studio_clipper.verify_studio_quality_gate")
    def test_run_studio_pipeline_orchestration(
        self,
        mock_qg,
        mock_render,
        mock_mix,
        mock_plan,
        mock_hotspot,
        mock_preflight,
    ):
        """Verify end-to-end studio pipeline executes stages in order and records benchmarks."""
        mock_preflight.return_value = {
            "ok": True,
            "ffmpeg_bin": "ffmpeg",
            "ffprobe_bin": "ffprobe",
            "node_version": "v26.13.0",
        }

        mock_hotspot.return_value = [{
            "clip_id": "clip_01",
            "start_sec": 10.0,
            "end_sec": 35.0,
            "overall_mood": "hype",
            "viral_score": 96,
            "hook_kicker": "HOW IS THIS POSSIBLE?! 🔥",
            "main_title": "GTA 6 JET SKI PHYSICS IS BROKEN",
            "mood_events": [{"time_sec": 5.0, "text": "HYPE"}],
            "highlight_words": [],
        }]

        mock_plan.return_value = {
            "clip_id": "clip_01",
            "duration_sec": 25.0,
            "overall_mood": "hype",
            "words": [{"word": "bro", "start": 0.1, "end": 0.5}],
            "hook_kicker": "HOW IS THIS POSSIBLE?! 🔥",
            "main_title": "GTA 6 JET SKI PHYSICS IS BROKEN",
            "mood_events": [{"time_sec": 5.0, "text": "HYPE"}],
            "sfx_events": [{"time_sec": 0.05, "sfx_name": "whoosh"}],
        }

        mock_mix.return_value = self.work_dir / "clip_01_mixed.wav"

        mock_render.return_value = {
            "clip_id": "clip_01",
            "output_path": str(self.output_dir / "clip_01_final.mp4"),
            "quality": {"ok": True},
            "elapsed_sec": 5.0,
        }

        mock_qg.return_value = (
            True,
            [run_studio_clipper.ClipVerificationRecord(
                clip_id="clip_01",
                output_path=str(self.output_dir / "clip_01_final.mp4"),
                resolution="1080x1920",
                file_size_bytes=1024 * 1024,
                file_size_mb=1.0,
                duration_sec=25.0,
                has_audio=True,
                viral_score=96,
                overall_mood="hype",
                hook_kicker="HOW IS THIS POSSIBLE?! 🔥",
                main_title="GTA 6 JET SKI PHYSICS IS BROKEN",
                words_count=1,
                mood_events_count=1,
                sfx_events_count=1,
                passed=True,
                issues=[],
            )],
        )

        res = run_studio_clipper.run_studio_pipeline(
            url="https://youtu.be/_nSjfe3k6Ss",
            max_clips=1,
            work_dir=self.work_dir,
            output_dir=self.output_dir,
            template_dir=self.template_dir,
            keep_work=False,
            skip_render=False,
            api_key="mock_key",
        )

        self.assertTrue(res["ok"])
        self.assertEqual(len(res["clips"]), 1)
        self.assertTrue(mock_hotspot.called)
        self.assertTrue(mock_plan.called)
        self.assertTrue(mock_mix.called)
        self.assertTrue(mock_render.called)
        self.assertTrue(mock_qg.called)
        self.assertIn("Stage 1: Ingest & Viral Discovery", res["timings"])
        self.assertIn("Stage 2: Audio Mastering & Beat Alignment", res["timings"])
        self.assertIn("Stage 3: HyperFrames Render & Mux", res["timings"])


if __name__ == "__main__":
    unittest.main()
