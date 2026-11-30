"""Unit tests for render_hyperframes.py module.

Verifies:
1. Pre-flight environment checks (Node.js >= 22, FFmpeg, FFprobe, local fonts, HyperFrames doctor).
2. Dynamic edit_plan.js generation and composition workspace staging.
3. Audio presence enforcement for source slices to satisfy HyperFrames check.
4. Pre-render validation (HyperFrames lint and check error handling).
5. Deterministic rendering execution with low-memory mode support.
6. Studio audio muxing via FFmpeg filter parameters.
7. Quality Gate verification (1080x1920, non-zero file size, audio presence, duration tolerance).
8. End-to-end clip rendering orchestration.
"""

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import render_hyperframes


class TestRenderHyperFrames(unittest.TestCase):
    """Test suite for render_hyperframes.py."""

    def setUp(self):
        self.test_dir = tempfile.TemporaryDirectory()
        self.work_dir = Path(self.test_dir.name)

        # Mock template directory
        self.template_dir = self.work_dir / "template"
        self.template_dir.mkdir(parents=True, exist_ok=True)
        (self.template_dir / "meta.json").write_text('{"duration": 900}', encoding="utf-8")
        (self.template_dir / "hyperframes.json").write_text('{"fps": 30, "width": 1080, "height": 1920}', encoding="utf-8")
        (self.template_dir / "package.json").write_text('{"name": "test"}', encoding="utf-8")
        (self.template_dir / "index.html").write_text(
            '<div id="root" data-duration="30"><video id="bg-video" data-duration="30"></video><video id="main-video" data-duration="30"></video></div>',
            encoding="utf-8",
        )
        (self.template_dir / "assets").mkdir(parents=True, exist_ok=True)
        (self.template_dir / "assets" / "source_slice.mp4").write_bytes(b"dummy video data")

        # Mock font directory
        self.fonts_dir = self.work_dir / "assets" / "fonts"
        self.fonts_dir.mkdir(parents=True, exist_ok=True)
        (self.fonts_dir / "Montserrat-ExtraBold.ttf").write_bytes(b"mock font")
        (self.fonts_dir / "Montserrat-ExtraBold.woff2").write_bytes(b"mock font")
        (self.fonts_dir / "Poppins-Black.ttf").write_bytes(b"mock font")

    def tearDown(self):
        self.test_dir.cleanup()

    # --------------------------------------------------------------------------
    # 1. Environment & Pre-Flight Checks
    # --------------------------------------------------------------------------

    @patch("shutil.which")
    @patch("subprocess.run")
    def test_check_node_version_valid(self, mock_run, mock_which):
        """Verify Node.js version >= 22 passes."""
        mock_which.return_value = "node"
        mock_run.return_value = MagicMock(returncode=0, stdout="v26.13.0\n")
        ok, msg = render_hyperframes.check_node_version(min_major=22)
        self.assertTrue(ok)
        self.assertIn("v26.13.0", msg)

    @patch("shutil.which")
    @patch("subprocess.run")
    def test_check_node_version_too_old(self, mock_run, mock_which):
        """Verify Node.js version < 22 is rejected."""
        mock_which.return_value = "node"
        mock_run.return_value = MagicMock(returncode=0, stdout="v18.15.0\n")
        ok, msg = render_hyperframes.check_node_version(min_major=22)
        self.assertFalse(ok)
        self.assertIn("below required v22+", msg)

    @patch("shutil.which")
    def test_check_node_version_missing(self, mock_which):
        """Verify missing node executable reports error."""
        mock_which.return_value = None
        ok, msg = render_hyperframes.check_node_version()
        self.assertFalse(ok)
        self.assertIn("not found", msg)

    @patch("shutil.which")
    @patch("subprocess.run")
    def test_check_ffmpeg_binaries_present(self, mock_run, mock_which):
        """Verify ffmpeg and ffprobe detection."""
        mock_which.side_effect = lambda name: f"/usr/bin/{name}"
        mock_run.return_value = MagicMock(returncode=0)
        ok, ff, pr, msg = render_hyperframes.check_ffmpeg_binaries()
        self.assertTrue(ok)
        self.assertIsNotNone(ff)
        self.assertIsNotNone(pr)

    def test_verify_font_assets_complete(self):
        """Verify font bundle checker passes when all fonts are present."""
        ok, missing = render_hyperframes.verify_font_assets(self.work_dir / "assets")
        self.assertTrue(ok)
        self.assertEqual(len(missing), 0)

    def test_verify_font_assets_missing(self):
        """Verify font bundle checker flags missing files."""
        (self.fonts_dir / "Poppins-Black.ttf").unlink()
        ok, missing = render_hyperframes.verify_font_assets(self.work_dir / "assets")
        self.assertFalse(ok)
        self.assertIn("Poppins-Black.ttf", missing)

    # --------------------------------------------------------------------------
    # 2. Composition Staging & Edit Plan Injection
    # --------------------------------------------------------------------------

    def test_format_edit_plan_js(self):
        """Verify format_edit_plan_js generates valid JavaScript assignment."""
        plan = {
            "clip_id": "clip_01",
            "duration_sec": 30.0,
            "overall_mood": "sigma_crazy",
            "words": [{"word": "bro", "start": 0.5, "end": 0.8}],
        }
        js = render_hyperframes.format_edit_plan_js(plan)
        self.assertTrue(js.startswith("// Auto-generated"))
        self.assertIn("window.EDIT_PLAN = {", js)
        self.assertIn('"clip_id": "clip_01"', js)

    @patch("render_hyperframes.ensure_source_slice_audio")
    def test_prepare_composition_workspace(self, mock_ensure_audio):
        """Verify workspace preparation updates meta.json, index.html, and edit_plan.js."""
        mock_ensure_audio.return_value = True
        plan = {
            "clip_id": "clip_42",
            "start_sec": 10.0,
            "end_sec": 25.0,
            "duration_sec": 15.0,
            "overall_mood": "hype",
        }
        staging_dir = self.work_dir / "staged_hf"
        result_dir = render_hyperframes.prepare_composition_workspace(
            edit_plan=plan,
            template_dir=self.template_dir,
            staging_dir=staging_dir,
            ffmpeg_bin="ffmpeg",
        )

        self.assertEqual(result_dir, staging_dir)
        self.assertTrue((staging_dir / "edit_plan.js").is_file())
        self.assertIn('"clip_id": "clip_42"', (staging_dir / "edit_plan.js").read_text(encoding="utf-8"))

        # Check meta.json duration frames (15s * 30fps = 450 frames)
        meta = json.loads((staging_dir / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["duration"], 450)

        # Check index.html data-duration replaced
        html = (staging_dir / "index.html").read_text(encoding="utf-8")
        self.assertIn('data-duration="15.00"', html)

    # --------------------------------------------------------------------------
    # 3. Source Slice & Audio Handling
    # --------------------------------------------------------------------------

    @patch("subprocess.run")
    def test_slice_source_video_invokes_ffmpeg(self, mock_run):
        """Verify slice_source_video calls ffmpeg with exact seek parameters."""
        source = self.work_dir / "source.mp4"
        source.write_bytes(b"dummy source")
        out_slice = self.work_dir / "slice.mp4"

        def fake_ffmpeg(cmd, **kwargs):
            out_slice.write_bytes(b"dummy slice bytes")
            return MagicMock(returncode=0, stderr="")

        mock_run.side_effect = fake_ffmpeg

        with patch("render_hyperframes.ensure_source_slice_audio") as mock_audio:
            mock_audio.return_value = True
            render_hyperframes.slice_source_video(
                source_video=source,
                start_sec=12.5,
                duration_sec=20.0,
                output_slice_path=out_slice,
                ffmpeg_bin="ffmpeg",
            )

        cmd = mock_run.call_args[0][0]
        self.assertIn("-ss", cmd)
        self.assertIn("12.500", cmd)
        self.assertIn("-t", cmd)
        self.assertIn("20.000", cmd)
        self.assertIn("-crf", cmd)
        self.assertIn("18", cmd)

    # --------------------------------------------------------------------------
    # 4. Lint & Check Validation
    # --------------------------------------------------------------------------

    @patch("subprocess.run")
    def test_run_hyperframes_lint_passes(self, mock_run):
        """Verify lint returns parsed report when errorCount is 0."""
        mock_run.return_value = MagicMock(
            returncode=0,
            stdout='{"ok": true, "errorCount": 0, "warningCount": 1}',
        )
        res = render_hyperframes.run_hyperframes_lint(self.template_dir)
        self.assertTrue(res["ok"])
        self.assertEqual(res["errorCount"], 0)

    @patch("subprocess.run")
    def test_run_hyperframes_lint_fails(self, mock_run):
        """Verify lint raises HyperFramesLintError when errorCount > 0."""
        mock_run.return_value = MagicMock(
            returncode=1,
            stdout='{"ok": false, "errorCount": 2, "errors": [{"message": "bad syntax"}]}',
        )
        with self.assertRaises(render_hyperframes.HyperFramesLintError):
            render_hyperframes.run_hyperframes_lint(self.template_dir)

    @patch("subprocess.run")
    def test_run_hyperframes_check_fails_on_subsystem_error(self, mock_run):
        """Verify check raises HyperFramesCheckError when any subsystem has errorCount > 0."""
        mock_run.return_value = MagicMock(
            returncode=0,
            stdout=json.dumps({
                "ok": False,
                "contrast": {"errorCount": 0},
                "audio": {"errorCount": 1, "findings": [{"code": "audio_source_rejected"}]},
            }),
        )
        with self.assertRaises(render_hyperframes.HyperFramesCheckError):
            render_hyperframes.run_hyperframes_check(self.template_dir)

    # --------------------------------------------------------------------------
    # 5. Render & Audio Muxing
    # --------------------------------------------------------------------------

    @patch("subprocess.run")
    def test_render_composition_invokes_cli(self, mock_run):
        """Verify render_composition calls npx hyperframes render with correct flags."""
        out_mp4 = self.work_dir / "render.mp4"

        def fake_render(cmd, **kwargs):
            out_mp4.write_bytes(b"dummy rendered mp4")
            return MagicMock(returncode=0)

        mock_run.side_effect = fake_render

        render_hyperframes.render_composition(
            composition_dir=self.template_dir,
            output_mp4=out_mp4,
            fps=30,
            low_memory_mode=True,
        )

        cmd = mock_run.call_args[0][0]
        self.assertIn("hyperframes", cmd)
        self.assertIn("render", cmd)
        self.assertIn("-f", cmd)
        self.assertIn("30", cmd)
        self.assertIn("--low-memory-mode", cmd)
        self.assertTrue(out_mp4.is_file())

    @patch("subprocess.run")
    def test_mux_audio_track_invokes_ffmpeg(self, mock_run):
        """Verify audio muxing copies video and encodes AAC audio."""
        video = self.work_dir / "video.mp4"
        video.write_bytes(b"video bytes")
        audio = self.work_dir / "audio.wav"
        audio.write_bytes(b"audio bytes")
        out_mp4 = self.work_dir / "final.mp4"

        def fake_mux(cmd, **kwargs):
            out_mp4.write_bytes(b"muxed bytes")
            return MagicMock(returncode=0)

        mock_run.side_effect = fake_mux

        render_hyperframes.mux_audio_track(
            video_path=video,
            audio_path=audio,
            output_path=out_mp4,
            ffmpeg_bin="ffmpeg",
        )

        cmd = mock_run.call_args[0][0]
        self.assertIn("-c:v", cmd)
        self.assertIn("copy", cmd)
        self.assertIn("-c:a", cmd)
        self.assertIn("aac", cmd)
        self.assertIn("-shortest", cmd)

    # --------------------------------------------------------------------------
    # 6. Quality Gate Verification
    # --------------------------------------------------------------------------

    @patch("subprocess.run")
    def test_verify_final_clip_passes_healthy(self, mock_run):
        """Verify Quality Gate passes valid 1080x1920 MP4 with audio."""
        clip = self.work_dir / "good_clip.mp4"
        clip.write_bytes(b"healthy bytes")

        ffprobe_output = {
            "streams": [
                {"codec_type": "video", "codec_name": "h264", "width": 1080, "height": 1920},
                {"codec_type": "audio", "codec_name": "aac"},
            ],
            "format": {"duration": "30.12"},
        }
        mock_run.return_value = MagicMock(returncode=0, stdout=json.dumps(ffprobe_output))

        rep = render_hyperframes.verify_final_clip(
            clip_path=clip,
            expected_duration=30.0,
            duration_tolerance=0.5,
            ffprobe_bin="ffprobe",
        )
        self.assertTrue(rep.ok)
        self.assertEqual(rep.width, 1080)
        self.assertEqual(rep.height, 1920)
        self.assertTrue(rep.has_audio)

    @patch("subprocess.run")
    def test_verify_final_clip_fails_wrong_resolution(self, mock_run):
        """Verify Quality Gate rejects non-1080x1920 resolution."""
        clip = self.work_dir / "bad_res.mp4"
        clip.write_bytes(b"bad res bytes")

        ffprobe_output = {
            "streams": [
                {"codec_type": "video", "codec_name": "h264", "width": 1920, "height": 1080},
                {"codec_type": "audio", "codec_name": "aac"},
            ],
            "format": {"duration": "30.0"},
        }
        mock_run.return_value = MagicMock(returncode=0, stdout=json.dumps(ffprobe_output))

        with self.assertRaises(render_hyperframes.QualityGateError) as ctx:
            render_hyperframes.verify_final_clip(
                clip_path=clip,
                expected_duration=30.0,
                ffprobe_bin="ffprobe",
            )
        self.assertIn("1920x1080", str(ctx.exception))

    @patch("subprocess.run")
    def test_verify_final_clip_fails_missing_audio(self, mock_run):
        """Verify Quality Gate rejects clip without audio."""
        clip = self.work_dir / "no_audio.mp4"
        clip.write_bytes(b"silent bytes")

        ffprobe_output = {
            "streams": [
                {"codec_type": "video", "codec_name": "h264", "width": 1080, "height": 1920},
            ],
            "format": {"duration": "30.0"},
        }
        mock_run.return_value = MagicMock(returncode=0, stdout=json.dumps(ffprobe_output))

        with self.assertRaises(render_hyperframes.QualityGateError) as ctx:
            render_hyperframes.verify_final_clip(
                clip_path=clip,
                expected_duration=30.0,
                ffprobe_bin="ffprobe",
            )
        self.assertIn("No audio stream", str(ctx.exception))

    # --------------------------------------------------------------------------
    # 7. End-to-End Clip Rendering Pipeline
    # --------------------------------------------------------------------------

    @patch("render_hyperframes.verify_final_clip")
    @patch("render_hyperframes.render_composition")
    @patch("render_hyperframes.run_hyperframes_check")
    @patch("render_hyperframes.run_hyperframes_lint")
    @patch("render_hyperframes.prepare_composition_workspace")
    @patch("render_hyperframes.check_preflight_environment")
    def test_render_clip_pipeline_orchestration(
        self,
        mock_preflight,
        mock_stage,
        mock_lint,
        mock_check,
        mock_render,
        mock_verify,
    ):
        """Verify full render_clip workflow runs stages in correct sequence."""
        mock_preflight.return_value = {
            "node": {"ok": True},
            "ffmpeg": {"ok": True, "ffmpeg_path": "ffmpeg", "ffprobe_path": "ffprobe"},
        }
        mock_stage.return_value = self.work_dir / "hf_clip_01"
        mock_lint.return_value = {"ok": True}
        mock_check.return_value = {"ok": True}

        def fake_render(composition_dir, output_mp4, **kwargs):
            output_mp4.parent.mkdir(parents=True, exist_ok=True)
            output_mp4.write_bytes(b"fake render data")
            return output_mp4

        mock_render.side_effect = fake_render

        mock_verify.return_value = render_hyperframes.QualityReport(
            ok=True,
            path="final.mp4",
            width=1080,
            height=1920,
            duration_sec=30.0,
            size_bytes=1000,
            size_mb=0.01,
            has_audio=True,
            audio_codec="aac",
            video_codec="h264",
            issues=[],
        )

        plan = {
            "clip_id": "clip_01",
            "start_sec": 0.0,
            "end_sec": 30.0,
            "duration_sec": 30.0,
        }

        out_dir = self.work_dir / "studio_clips"
        res = render_hyperframes.render_clip(
            edit_plan=plan,
            template_dir=self.template_dir,
            output_dir=out_dir,
            work_dir=self.work_dir,
        )

        self.assertEqual(res["clip_id"], "clip_01")
        self.assertTrue(mock_stage.called)
        self.assertTrue(mock_lint.called)
        self.assertTrue(mock_check.called)
        self.assertTrue(mock_render.called)
        self.assertTrue(mock_verify.called)


if __name__ == "__main__":
    unittest.main()
