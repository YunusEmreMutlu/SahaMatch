import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.team_assigner.team_classifier import (
    ROLE_INFO,
    TEAM_NAMES,
    TeamClassifier,
    build_pitch_mask,
    enrich_row,
    on_pitch,
)
from src.evaluation.evaluate_metrics import (
    _safe_read_csv,
    _safe_read_json,
    analyze_benchmark,
    analyze_teams,
    analyze_tracking,
    evaluate_ground_truth,
    export_gt_template,
)


class TestTeamClassifier(unittest.TestCase):
    def test_extract_jersey_crop_rejects_tiny_boxes(self):
        clf = TeamClassifier()
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.assertIsNone(clf.extract_jersey_crop(frame, 10, 10, 15, 20))
        crop = clf.extract_jersey_crop(frame, 100, 100, 160, 220)
        self.assertIsNotNone(crop)
        self.assertGreater(crop.size, 0)

    def test_jersey_feature_returns_unit_l2_vector(self):
        clf = TeamClassifier()
        red_bgr = np.full((40, 24, 3), (20, 20, 220), dtype=np.uint8)
        feat = clf.jersey_feature(red_bgr)
        self.assertIsNotNone(feat)
        self.assertEqual(feat.shape, (27,))
        self.assertAlmostEqual(float(np.linalg.norm(feat)), 1.0, places=4)

    def test_fit_teams_separates_two_clear_kits(self):
        clf = TeamClassifier()
        rng = np.random.default_rng(42)
        team_a = np.clip(np.array([0.85] + [0.02] * 26) + rng.normal(0, 0.02, (12, 27)), 0.0, 1.0)
        team_b = np.clip(np.array([0.02, 0.02, 0.85] + [0.02] * 24) + rng.normal(0, 0.02, (12, 27)), 0.0, 1.0)
        X = np.vstack([team_a, team_b])
        X = X / np.linalg.norm(X, axis=1, keepdims=True)

        fitted = clf.fit_teams(X, [10] * len(X))
        self.assertTrue(fitted)
        preds_a = {clf.predict_feature(x) for x in X[:12]}
        preds_b = {clf.predict_feature(x) for x in X[12:]}
        self.assertEqual(len(preds_a), 1)
        self.assertEqual(len(preds_b), 1)
        self.assertEqual(preds_a | preds_b, set(TEAM_NAMES))

    def test_fit_teams_fallback_handles_shaded_split_cluster(self):
        clf = TeamClassifier()
        rng = np.random.default_rng(7)
        a_sun = np.clip(np.array([0.80] + [0.04] * 26) + rng.normal(0, 0.04, (8, 27)), 0.0, 1.0)
        a_shade = np.clip(np.array([0.50, 0.50] + [0.04] * 25) + rng.normal(0, 0.04, (8, 27)), 0.0, 1.0)
        b_kit = np.clip(np.array([0.04, 0.04, 0.80] + [0.04] * 24) + rng.normal(0, 0.04, (10, 27)), 0.0, 1.0)
        X = np.vstack([a_sun, a_shade, b_kit])
        X = X / np.linalg.norm(X, axis=1, keepdims=True)

        self.assertTrue(clf.fit_teams(X, [8] * len(X)))

    def test_fit_teams_rejects_too_few_samples(self):
        clf = TeamClassifier()
        X = [np.eye(27, dtype=np.float32)[i] for i in range(3)]
        self.assertFalse(clf.fit_teams(X, [1, 1, 1]))
        self.assertEqual(clf.predict_feature(X[0]), "Unknown")

    def test_pitch_mask_and_on_pitch(self):
        frame = np.full((360, 640, 3), (40, 160, 40), dtype=np.uint8)
        mask = build_pitch_mask(frame)
        self.assertTrue(on_pitch(mask, frame.shape, 320, 180))
        self.assertFalse(on_pitch(mask, frame.shape, -5, 180))

    def test_enrich_row_maps_role_and_time(self):
        row = pd.Series({"frame": 26, "object_type": "player", "track_id": 7})
        enriched = enrich_row(row, "Takım A", scene_id=2, fps=25.0)
        self.assertEqual(enriched["role"], ROLE_INFO["Takım A"][0])
        self.assertEqual(enriched["team_id"], "A")
        self.assertEqual(enriched["scene_id"], 2)
        self.assertAlmostEqual(enriched["time_seconds"], 1.0, places=5)

class TestEvaluationAndEdgeCases(unittest.TestCase):
    def test_safe_readers_handle_missing_and_empty_files(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            self.assertTrue(_safe_read_csv(td_p / "yok.csv").empty)
            empty_csv = td_p / "empty.csv"
            empty_csv.write_text("\r\n", encoding="utf-8")
            self.assertTrue(_safe_read_csv(empty_csv).empty)

            empty_json = td_p / "empty.json"
            empty_json.write_text("", encoding="utf-8")
            self.assertEqual(_safe_read_json(empty_json), {})

    def test_analyze_tracking_and_teams_metrics(self):
        tr_df = pd.DataFrame([
            {"frame": 1, "object_type": "player", "track_id": 1, "conf": 0.8, "interpolated": False},
            {"frame": 2, "object_type": "player", "track_id": 1, "conf": 0.9, "interpolated": False},
            {"frame": 1, "object_type": "ball", "track_id": -1, "conf": 0.6, "interpolated": False},
            {"frame": 2, "object_type": "ball", "track_id": -1, "conf": 0.5, "interpolated": True},
        ])
        tr = analyze_tracking(tr_df)
        self.assertEqual(tr["total_frames"], 2)
        self.assertEqual(tr["ball_coverage_pct"], 100.0)
        self.assertEqual(tr["ball_interpolation_share_pct"], 50.0)

        tm_df = pd.DataFrame([
            {"frame": 1, "scene_id": 1, "track_id": 1, "team_role": "Takım A"},
            {"frame": 2, "scene_id": 1, "track_id": 2, "team_role": "Takım B"},
            {"frame": 2, "scene_id": 1, "track_id": 3, "team_role": "Unknown"},
            {"frame": 2, "scene_id": 1, "track_id": -1, "team_role": "Ball"},
        ])
        tm = analyze_teams(tm_df)
        self.assertEqual(tm["total_on_pitch_player_rows"], 3)
        self.assertEqual(tm["assigned_team_rows"], 2)
        self.assertAlmostEqual(tm["team_assignment_rate_pct"], 66.67, places=2)

    def test_ground_truth_evaluation_and_confusion_matrix(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            teams_df = pd.DataFrame([
                {"frame": 10, "time_seconds": 0.4, "scene_id": 1, "track_id": 1, "team_role": "Takım A"},
                {"frame": 20, "time_seconds": 0.8, "scene_id": 1, "track_id": 2, "team_role": "Takım B"},
                {"frame": 30, "time_seconds": 1.2, "scene_id": 1, "track_id": 3, "team_role": "Takım A"},
                {"frame": 40, "time_seconds": 1.6, "scene_id": 1, "track_id": 4, "team_role": "Takım B"},
            ])
            gt_path = td_p / "gt.csv"
            cnt = export_gt_template(teams_df, gt_path, sample_size=4)
            self.assertEqual(cnt, 4)

            gt_df = pd.read_csv(gt_path)
            gt_df["true_team_role"] = ["Takım A", "Takım B", "Takım B", "Takım B"]
            gt_df.to_csv(gt_path, index=False)

            res = evaluate_ground_truth(teams_df, gt_path, td_p)
            self.assertEqual(res["samples_evaluated"], 4)
            self.assertEqual(res["accuracy_pct"], 75.0)
            self.assertTrue(Path(res["confusion_matrix_plot"]).is_file())

    def test_benchmark_calculation(self):
        report = {
            "match_slug": "demo",
            "success": True,
            "total_duration_s": 100.0,
            "steps": [
                {"step_name": "1/8", "script": "tracker.py", "status": "ok", "duration_s": 80.0},
                {"step_name": "2/8", "script": "team_classifier.py", "status": "ok", "duration_s": 20.0},
            ],
        }
        bm = analyze_benchmark(report, total_frames=400)
        self.assertEqual(bm["overall_effective_fps"], 4.0)
        self.assertEqual(bm["steps"][0]["share_pct"], 80.0)


class TestPipelineHelpers(unittest.TestCase):
    def test_pipeline_module_imports_and_slugify(self):
        import src.pipeline as pipe

        if hasattr(pipe, "slugify_match_name"):
            slug = pipe.slugify_match_name("Test Maç 2026!")
            self.assertTrue(len(slug) > 0)
            self.assertNotIn(" ", slug)

        if hasattr(pipe, "check_pipeline_environment"):
            status = pipe.check_pipeline_environment()
            self.assertIsInstance(status, (dict, tuple, bool))


class TestProjectOutputsIntegrity(unittest.TestCase):
    def test_default_demo_outputs_exist_and_non_empty(self):
        out_dir = PROJECT_ROOT / "data" / "outputs"
        if not out_dir.is_dir():
            self.skipTest("data/outputs mevcut değil")
        for fname in ("tracking_data.csv", "tracking_with_teams.csv", "player_ratings.csv", "team_ratings.csv"):
            fpath = out_dir / fname
            self.assertTrue(fpath.is_file(), f"Eksik çıktı: {fname}")
            df = _safe_read_csv(fpath)
            self.assertFalse(df.empty, f"Boş CSV çıktısı: {fname}")


if __name__ == "__main__":
    unittest.main(verbosity=2)