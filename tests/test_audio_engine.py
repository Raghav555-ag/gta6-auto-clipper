"""Unit and Integration Tests for Studio Beat-Synced Audio Engine (audio_engine.py).

Verifies:
1. Auto-generation of starter audio assets (whoosh, pop, boom, hit, funny, sigma_crazy, hype).
2. Automatic preference for custom user audio files over synthetic fallbacks.
3. Beat-grid extraction using librosa with mathematical BPM interval fallback.
4. Mood-based BGM routing (funny, sigma_crazy, hype).
5. Structured edit_plan.json generation adhering to STYLE.md and MOOD_EDITOR_SKILL.md.
6. Studio filtergraph construction (sidechain ducking, adelay, amix=normalize=0, limiter, loudnorm).
7. End-to-end audio mixing execution and vulnerability prevention.
"""

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

import audio_engine


class TestAudioEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.shared_dir = Path(tempfile.mkdtemp(prefix="audio_eng_test_"))
        cls.shared_assets = cls.shared_dir / "assets"
        # Pre-synthesize starter assets once for tests that need them
        cls.shared_manifest = audio_engine.ensure_starter_assets(cls.shared_assets)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.shared_dir, ignore_errors=True)

    def setUp(self):
        self.test_dir = Path(tempfile.mkdtemp(prefix="sub_test_"))
        self.work_dir = self.test_dir / "work"
        self.work_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    # ==========================================================================
    # 1. Asset Setup & Synthesis Tests
    # ==========================================================================

    def test_ensure_starter_assets_creates_all_files(self):
        """Verify that ensure_starter_assets synthesizes all 4 SFX and 3 BGM tracks."""
        sfx_dir = self.shared_assets / "sfx"
        bgm_dir = self.shared_assets / "bgm"

        # Check SFX
        for sfx_name in ["whoosh.wav", "pop.wav", "boom.wav", "hit.wav"]:
            sfx_file = sfx_dir / sfx_name
            self.assertTrue(sfx_file.is_file(), f"Missing SFX file: {sfx_name}")
            self.assertGreater(sfx_file.stat().st_size, 0)

        # Check BGM
        for bgm_name in ["funny.wav", "sigma_crazy.wav", "hype.wav"]:
            bgm_file = bgm_dir / bgm_name
            self.assertTrue(bgm_file.is_file(), f"Missing BGM file: {bgm_name}")
            self.assertGreater(bgm_file.stat().st_size, 0)

        self.assertIn("whoosh", self.shared_manifest["sfx_available"])
        self.assertIn("hit", self.shared_manifest["sfx_available"])

    def test_ensure_starter_assets_idempotency(self):
        """Verify that existing assets are preserved and not re-synthesized."""
        second_result = audio_engine.ensure_starter_assets(self.shared_assets)
        self.assertEqual(len(second_result["generated_sfx"]), 0)
        self.assertEqual(len(second_result["generated_bgm"]), 0)

    def test_prefer_user_assets_over_synthetic(self):
        """Verify custom user dropped audio files take priority."""
        custom_bgm_dir = self.test_dir / "custom_bgm"
        custom_bgm_dir.mkdir(parents=True, exist_ok=True)

        # Drop a custom user music track
        custom_track = custom_bgm_dir / "custom_trap_beat.mp3"
        custom_track.write_text("dummy mp3 header", encoding="utf-8")

        chosen = audio_engine.select_bgm_for_mood("sigma_crazy", custom_bgm_dir)
        self.assertIsNotNone(chosen)

        # Drop a custom track with mood keyword in name
        custom_funny = custom_bgm_dir / "my_funny_soundtrack.wav"
        custom_funny.write_text("dummy wav header", encoding="utf-8")
        chosen_funny = audio_engine.select_bgm_for_mood("funny", custom_bgm_dir)
        self.assertEqual(chosen_funny.name, "my_funny_soundtrack.wav")

    # ==========================================================================
    # 2. Mood Routing Tests
    # ==========================================================================

    def test_select_bgm_for_mood_canonical_mapping(self):
        """Verify canonical moods route to corresponding starter BGM tracks."""
        bgm_dir = self.shared_assets / "bgm"

        funny_track = audio_engine.select_bgm_for_mood("funny", bgm_dir)
        self.assertEqual(funny_track.name, "funny.wav")

        laugh_track = audio_engine.select_bgm_for_mood("laugh", bgm_dir)
        self.assertEqual(laugh_track.name, "funny.wav")

        sigma_track = audio_engine.select_bgm_for_mood("sigma_crazy", bgm_dir)
        self.assertEqual(sigma_track.name, "sigma_crazy.wav")

        hype_track = audio_engine.select_bgm_for_mood("hype", bgm_dir)
        self.assertEqual(hype_track.name, "hype.wav")

        shock_track = audio_engine.select_bgm_for_mood("shock_impact", bgm_dir)
        self.assertEqual(shock_track.name, "hype.wav")

    # ==========================================================================
    # 3. Beat-Grid Extraction Tests
    # ==========================================================================

    def test_extract_beat_grid_with_librosa(self):
        """Verify extract_beat_grid detects tempo and non-empty beats from synthesized BGM."""
        funny_path = self.shared_assets / "bgm" / "funny.wav"

        bpm, beats = audio_engine.extract_beat_grid(funny_path, clip_duration=30.0)
        self.assertGreater(bpm, 90.0)
        self.assertLess(bpm, 150.0)
        self.assertGreater(len(beats), 10)
        # Verify beats are strictly increasing and start near 0s
        self.assertGreaterEqual(beats[0], 0.0)
        for i in range(1, len(beats)):
            self.assertGreater(beats[i], beats[i - 1])

    def test_extract_beat_grid_mathematical_fallback(self):
        """Verify mathematical fallback works when audio file is missing or unreadable."""
        missing_path = self.test_dir / "non_existent.wav"
        bpm, beats = audio_engine.extract_beat_grid(missing_path, clip_duration=10.0, default_bpm=120.0)
        self.assertEqual(bpm, 120.0)
        # 120 BPM = 0.5s interval -> in 10s should have ~21 beats (0.0 to 10.0)
        self.assertGreaterEqual(len(beats), 20)
        self.assertAlmostEqual(beats[1] - beats[0], 0.5, places=2)

    # ==========================================================================
    # 4. SFX Sanitization & Restraint Tests
    # ==========================================================================

    def test_sanitize_sfx_events_opening_whoosh_and_capping(self):
        """Verify opening whoosh at 0.05s is added and cues are clamped to max limit."""
        raw_cues = [
            {"time_sec": 4.0, "sfx": "pop"},
            {"time_sec": 12.0, "sfx": "boom"},
            {"time_sec": 18.0, "sfx": "hit"},
            {"time_sec": 24.0, "sfx": "pop"},
            {"time_sec": 28.0, "sfx": "whoosh"},  # Should be capped by max_sfx
        ]
        sanitized = audio_engine.sanitize_sfx_events(
            raw_cues=raw_cues,
            clip_duration=30.0,
            add_opening_whoosh=True,
            max_sfx=4,
        )
        self.assertEqual(len(sanitized), 4)
        self.assertEqual(sanitized[0].sfx_name, "whoosh")
        self.assertEqual(sanitized[0].time_sec, 0.05)

    def test_sanitize_sfx_events_filters_out_of_bounds(self):
        """Verify cues beyond clip duration are filtered out."""
        raw_cues = [
            {"time_sec": -2.0, "sfx": "pop"},
            {"time_sec": 35.0, "sfx": "boom"},  # Beyond 20s duration
            {"time_sec": 8.0, "sfx": "unknown_sfx"},
        ]
        sanitized = audio_engine.sanitize_sfx_events(raw_cues, clip_duration=20.0)
        # Should contain opening whoosh + the 8.0s cue (mapped to 'pop')
        self.assertEqual(len(sanitized), 2)
        self.assertEqual(sanitized[1].time_sec, 8.0)
        self.assertEqual(sanitized[1].sfx_name, "pop")

    # ==========================================================================
    # 5. Edit Plan Generation Tests
    # ==========================================================================

    def test_generate_edit_plan_structure(self):
        """Verify generate_edit_plan creates compliant edit_plan.json."""
        plan_out = self.work_dir / "edit_plan.json"
        clip_data = {
            "clip_id": "clip_02",
            "start_sec": 20.0,
            "end_sec": 50.0,
            "overall_mood": "hype",
            "hook_kicker": "NO WAY HE SURVIVED?! 🤯",
            "main_title": "GTA 6 MOTORCYCLE ESCAPE 🔥",
            "viral_score": 98,
            "mood_events": [
                {"time_sec": 6.5, "mood": "shock_impact", "text": "INSANE CRASH 💥", "sfx": "hit"}
            ],
        }

        plan = audio_engine.generate_edit_plan(
            clip_data=clip_data,
            assets_dir=self.shared_assets,
            output_path=plan_out,
        )

        self.assertTrue(plan_out.is_file())
        saved_json = json.loads(plan_out.read_text(encoding="utf-8"))

        self.assertEqual(saved_json["clip_id"], "clip_02")
        self.assertEqual(saved_json["duration_sec"], 30.0)
        self.assertEqual(saved_json["overall_mood"], "hype")
        self.assertIn("hype", saved_json["bgm_track"])
        self.assertGreater(len(saved_json["beats_sec"]), 10)
        self.assertEqual(saved_json["audio_mix"]["loudnorm"]["i"], -14.0)

    # ==========================================================================
    # 6. Filtergraph Construction Tests
    # ==========================================================================

    def test_build_studio_filtergraph_contains_required_filters(self):
        """Verify filtergraph includes sidechaincompress, adelay, amix=normalize=0, alimiter, and loudnorm."""
        sfx_items = [
            (self.shared_assets / "sfx" / "whoosh.wav", 0.05),
            (self.shared_assets / "sfx" / "pop.wav", 4.5),
        ]
        fg = audio_engine.build_studio_filtergraph(
            has_bgm=True,
            sfx_files=sfx_items,
            bgm_volume_db=-22.0,
            sfx_volume_db=-16.0,
        )

        self.assertIn("sidechaincompress", fg)
        self.assertIn("threshold=0.03:ratio=4:attack=50:release=350", fg)
        self.assertIn("adelay=50|50", fg)
        self.assertIn("adelay=4500|4500", fg)
        self.assertIn("amix=inputs=4:duration=first:dropout_transition=2:normalize=0", fg)
        self.assertIn("alimiter=limit=0.95", fg)
        self.assertIn("loudnorm=I=-14:TP=-1.5:LRA=11", fg)

    # ==========================================================================
    # 7. End-to-End Audio Mixing Tests (Mock & Real)
    # ==========================================================================

    @patch("audio_engine.subprocess.run")
    def test_mix_clip_audio_command_generation_and_error_handling(self, mock_run):
        """Verify FFmpeg arguments assembly and graceful fallback on non-zero return code."""
        mock_proc = MagicMock()
        mock_proc.returncode = 1
        mock_proc.stderr = "Error during filtergraph initialization"
        mock_run.return_value = mock_proc

        dummy_in = self.work_dir / "input.wav"
        dummy_in.write_text("dummy pcm audio", encoding="utf-8")
        out_wav = self.work_dir / "output.wav"

        res = audio_engine.mix_clip_audio(
            input_path=dummy_in,
            output_path=out_wav,
            start_sec=2.0,
            end_sec=12.0,
            mood="sigma_crazy",
            assets_dir=self.shared_assets,
        )

        self.assertEqual(res, out_wav)
        self.assertTrue(mock_run.called)
        complex_calls = [c[0][0] for c in mock_run.call_args_list if "-filter_complex" in c[0][0]]
        self.assertTrue(len(complex_calls) > 0)
        self.assertIn("pcm_s16le", complex_calls[0])

    def test_mix_clip_audio_real_execution(self):
        """Verify real FFmpeg execution produces a valid, playable WAV output file."""
        # Generate a small 3-second mock voice input WAV
        sr = 22050
        t = np.linspace(0, 3.0, int(3.0 * sr), endpoint=False)
        voice = 0.5 * np.sin(2.0 * np.pi * 320.0 * t)
        input_wav = self.work_dir / "real_voice.wav"
        audio_engine.write_wav(input_wav, voice, sr)

        output_wav = self.work_dir / "real_mixed.wav"

        result_path = audio_engine.mix_clip_audio(
            input_path=input_wav,
            output_path=output_wav,
            start_sec=0.5,
            end_sec=2.5,
            mood="funny",
            sfx_cues=[{"time_sec": 1.0, "sfx": "pop"}],
            assets_dir=self.shared_assets,
        )

        self.assertTrue(result_path.is_file())
        self.assertGreater(result_path.stat().st_size, 500)

        dur = audio_engine.get_audio_duration(result_path)
        self.assertAlmostEqual(dur, 2.0, delta=0.6)


if __name__ == "__main__":
    unittest.main()
