import argparse
import os

import cv2
import numpy as np
import pandas as pd

if __package__:
    from . import pitch_analytics as pitch
else:
    import pitch_analytics as pitch

PITCH_LENGTH, PITCH_WIDTH = pitch.PITCH_LENGTH, pitch.PITCH_WIDTH


def parse_interval(text: str) -> tuple[float, float]:
    try:
        start, end = map(float, text.split(":"))
    except ValueError as error:
        raise argparse.ArgumentTypeError("Aralık Başlangıç: Bitiş biçiminde olmalı.") from error
    if not (np.isfinite(start) and np.isfinite(end) and 0 <= start < end):
        raise argparse.ArgumentTypeError("Aralık için 0 <= başlangıç < bitiş olmalı.")
    return start, end


class TacticalAnalyzer:
    """7. Hafta: Pas/Top Kapma olay tespiti, sprint özeti ve doğrulanmış homografi aralığına göre 2D takım ısı haritaları."""

    def __init__(self, max_pass_gap_sec: float = 4.0, sprint_threshold_kmh: float = 20.0):
        self.max_pass_gap_sec = max_pass_gap_sec
        self.sprint_threshold_kmh = sprint_threshold_kmh

    def extract_events(self, poss_df: pd.DataFrame, track_df: pd.DataFrame,
                       excluded_intervals= ()) -> pd.DataFrame:
        """Top kontrolü geçişlerini aday veya belirsiz olarak kaydet"""
        frame_times = track_df.groupby(["scene_id", "frame"])["time_seconds"].first()
        controls = poss_df.loc[
            poss_df["control_status"].eq("observed_control")
            & poss_df["possesing_team"].isin(["A", "B"])
            & poss_df["possesing_player_id"].ge(0)
        ].merge(frame_times.rename("video_time").reset_index(),
                on=["scene_id", "frame"], how="inner")
        controls = controls[np.isfinite(controls["video_time"])].sort_values("frame")

        columns = [
            "event_type", "status", "reason", "scene_id", "time_seconds",
            "from_team", "from_player_id", "to_team", "to_player_id",
            "from_frame", "to_frame", "gap_seconds", "ball_coverage_pct",
            "max_ball_gap_seconds",
        ]
        balls = track_df[track_df["object_type"]. eq("ball")]
        balls = balls.drop_duplicates(["scene_id", "frame"], keep=False)
        reliable = balls[
            balls["interpolated"].astype(str).str.strip().str.lower().isin(["false", "0"])
            & pd.to_numeric(balls["conf"], errors="coerce").ge(.20)
            & np.isfinite(balls["time_seconds"])
        ]
        ball_times = reliable.set_index(["scene_id", "frame"])["time_seconds"]

        segments = []
        for row in controls.itertuples(index=False):
            key = (row.scene_id, row.possesing_team, row.possesing_player_id)
            frame, time = int(row.frame), float(row.video_time)
            if(segments and segments[-1]["key"] == key
                    and frame == segments[-1]["end_frame"] + 1):
                segments[-1].update(end_frame=frame, end_time=time)
            else:
                segments.append(dict(key=key, start_frame=frame, end_frame=frame,
                                     start_time=time, end_time=time))

        events = []
        for previous, current in zip(segments, segments[1:]):
            scene, from_team, from_id = previous["key"]
            to_scene, to_team, to_id = current["key"]
            start, end = previous["end_time"], current["start_time"]
            gap = end - start
            if scene != to_scene or (from_team, from_id) == (to_team, to_id):
                continue
            if not (0 < gap <= self.max_pass_gap_sec):
                continue
            if any(start <= blocked_end and end >= blocked_start
                    for blocked_start, blocked_end in excluded_intervals):
                continue

            first, last = previous["end_frame"], current["start_frame"]
            if last <= first:
                continue
            keys = pd.MultiIndex.from_product([[scene] , range(first, last + 1)])
            observed = ball_times.reindex(keys).to_numpy(dtype=float)
            coverage = np.isfinite(observed).mean()
            observed_times = observed[np.isfinite(observed)]
            max_gap = float(np.max(np.diff(np.r_[start, observed_times, end])))
            if not (np.isfinite(observed[0]) and np.isfinite(observed[-1])):
                reason = "missing_ball_at_endpoint"
            elif gap > 1.5:
                reason = "long_control_gap"
            elif coverage <.65 or max_gap > .25:
                reason = "insufficient_ball_continuity"
            else:
                reason = "observed_ball_continuity"
            events.append({
                "event_type": "PassCandidate" if from_team == to_team else "TurnoverCandidate",
                "status": "candidate" if reason == "observed_ball_continuity" else "uncertain",
                "reason": reason, "scene_id": int(scene), "time_seconds": round(end, 2),
                "from_team": from_team, "from_player_id": int(from_id),
                "to_team": to_team, "to_player_id": int(to_id),
                "from_frame": first, "to_frame": last, "gap_seconds": round(gap, 2),
                "ball_coverage_pct": round(coverage * 100, 1),
                "max_ball_gap_seconds": round(max_gap, 2),
            })
        return pd.DataFrame(events, columns=columns)

    def analyze_sprints(self, stats_df: pd.DataFrame) -> pd.DataFrame:
        """6. Hafta hız/ mesafe çıktısından yüksek hızlı koşu (sprint) adaylarını listeler."""
        if stats_df.empty:
            return stats_df.copy()

        team_roles = {"Takım A", "Takım B", "Kaleci A", "Kaleci B"}
        filtered = stats_df[
            stats_df["team_role"].isin(team_roles)
            & (stats_df["max_speed_kmh"] >= self.sprint_threshold_kmh)
        ].copy()
        return filtered.sort_values("max_speed_kmh", ascending=False)

    @staticmethod
    def draw_pitch_canvas(scale: int = 10) -> np.ndarray:
        """105x68 metrelik standart futbol sahası görseli oluşturur (1050x680 piksel)."""
        w = int(PITCH_LENGTH * scale)
        h = int(PITCH_WIDTH * scale)
        pitch = np.full((h, w, 3) , (34, 110, 44), dtype=np.uint8)

        stripe_w = w // 14
        for i in range(0, 14, 2):
            pitch[:, i * stripe_w: (i + 1) * stripe_w] = (40, 122, 50)

        white = (240, 240, 240)
        lw = 2

        cv2.rectangle(pitch, (0, 0), (w - 1, h - 1), white, lw)
        cv2.line(pitch, (w // 2, 0), (w // 2, h), white, lw)
        cv2.circle(pitch, (w // 2, h // 2), int(9.15 * scale), white, lw)
        cv2.circle(pitch, (w // 2, h // 2), 4, white, -1)

        pen_w = int(16.5 * scale)
        pen_y1 = int(13.84 * scale)
        pen_y2 = int(54.16 * scale)
        cv2.rectangle(pitch, (0, pen_y1),(pen_w, pen_y2), white, lw)
        cv2.rectangle(pitch, (w - pen_w, pen_y1), (w, pen_y2), white, lw)

        six_w = int(5.5 * scale)
        six_y1 = int(24.84 * scale)
        six_y2 = int(43.16 * scale)
        cv2.rectangle(pitch, (0, six_y1), (six_w,six_y2), white, lw)
        cv2.rectangle(pitch, (w - six_w, six_y1 ), (w,six_y2), white, lw)

        cv2.circle(pitch, (int(11.0 * scale), h // 2), 4, white, -1)
        cv2.circle(pitch, (w - int(11.0 * scale), h // 2), 4, white, -1)

        return pitch

    @staticmethod
    def team_density(track_df, matrices, team_id, scale=10):
        grid = np.zeros((round(PITCH_WIDTH * scale), round(PITCH_LENGTH * scale)), np.float32)
        team = track_df[(track_df["object_type"] == "player") & (track_df["team_id"] == team_id)]
        count = 0
        for number, rows in team.groupby("frame"):
            points = rows[["cx", "cy"]].to_numpy(dtype=np.float64).reshape(-1, 1, 2)
            xy = cv2.perspectiveTransform(points, matrices[number])[:, 0]
            valid = ((0 <= xy[:, 0]) & (xy[:, 0] < PITCH_LENGTH)
                     & (0 <= xy[:, 1]) & (xy[:, 1] < PITCH_WIDTH))
            pixels = (xy[valid] * scale).astype(int)
            np.add.at(grid, (pixels[:, 1], pixels[:, 0]),1)
            count += len(pixels)
        sigma = 3.2 * scale
        return cv2.GaussianBlur(grid, (0, 0),sigmaX=sigma, sigmaY=sigma), count

    def draw_heatmap(self, density, common_max, title, subtitle):
        canvas = self.draw_pitch_canvas()
        if common_max > 0:
            norm = density / common_max
            colored = cv2.applyColorMap(np.uint8(np.clip(norm * 255, 0, 255)), cv2.COLORMAP_JET)
            alpha = np.clip(norm * 1.45, 0, .78)[..., None]
            canvas = np.uint8(canvas * (1 - alpha) + colored * alpha)
        header = np.full((70, canvas.shape[1], 3), 25, dtype=np.uint8)
        cv2.putText(header, title, (18, 27), cv2.FONT_HERSHEY_SIMPLEX, .75, (245, 245, 245), 2)
        cv2.putText(header, subtitle, (18, 54), cv2.FONT_HERSHEY_SIMPLEX, .56, (220, 220, 220), 1)
        return np.vstack([header, canvas])

    @staticmethod
    def heatmap_matrices(video_path, calib_path, track_df):
        H, reference_frame, side = pitch.load_or_calibrate_homography(
            video_path, calib_path, frame_no=1, side = "right", recalibrate=False
        )
        ref_scenes = track_df.loc[track_df["frame"] == reference_frame, "scene_id"].unique()
        if len(ref_scenes) != 1:
            raise ValueError("Kalibrasyon karesinin takip CSV'sinde tek bir scene_id kaydı olmalı.")
        scene_rows = track_df[track_df["scene_id"] == ref_scenes[0]]
        cap = cv2.VideoCapture(video_path)
        try:
            if not cap.isOpened():
                raise RuntimeError(f"Video Açılamadı: {video_path}")
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not np.isfinite(fps) or fps <= 0:
                raise ValueError("Video FPS bilgisi geçersiz.")
            if hasattr(pitch,"track_calibration"):
                matrices = pitch.track_calibration(cap, H, reference_frame, side, fps, scene_rows)
            else:
                count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                aligned = pitch.aligned_frames(cap, H, reference_frame, side, fps, count)
                available = set(scene_rows["frame"])
                start = end = reference_frame
                while start - 1 in aligned and start - 1 in available:
                    start -= 1
                while end + 1 in aligned and end + 1 in available:
                    end += 1
                matrices = dict.fromkeys(range(start, end + 1), H)
        finally:
            cap.release()
        return scene_rows[scene_rows["frame"].isin(matrices)], matrices, fps


def run_tactical_analysis(
        video_path:str,
        poss_csv: str,
        track_csv: str,
        stats_csv:str,
        calib_path:str,
        output_events_csv:str,
        output_sprints_csv: str,
        output_heatmap_img: str,
        sprint_threshold_kmh: float = 20.0,
        excluded_intervals=(),
):
    if not os.path.isfile(poss_csv):
        raise FileNotFoundError(f"Possesion CSV bulunamadı: {poss_csv}")
    if not os.path.isfile(track_csv):
        raise FileNotFoundError(f"Tracking CSV bulunamadı: {track_csv}")

    poss_df = pd.read_csv(poss_csv)
    track_df = pd.read_csv(track_csv)
    analyzer = TacticalAnalyzer(sprint_threshold_kmh=sprint_threshold_kmh)

    # 1. Pas ve top kapma analizi
    print("Taktiksel olaylar (Pas / Top Kapma) analiz ediliyor...")
    events_df = analyzer.extract_events(poss_df, track_df, excluded_intervals)
    os.makedirs(os.path.dirname(output_events_csv) or ".", exist_ok=True)
    events_df.to_csv(output_events_csv, index=False)

    print("\n--- 7.Hafta Taktiksel Olay Özeti ---")
    candidates = events_df[events_df["status"] == "candidate"]
    for team in ("A", "B"):
        passes = candidates[candidates["event_type"] == "PassCandidate"]
        turnovers = candidates[candidates["event_type"] == "TurnoverCandidate"]
        print(f"Takım {team} pas adayı: {passes['from_team'].eq(team).sum()}")
        print(f"Takım {team} top kaybı adayı: {turnovers['from_team'].eq(team).sum()}")
    print(f"Belirsiz geçiş: {events_df['status'].eq('uncertain').sum()}")
    for start, end in excluded_intervals:
        print(f"Oyun dışı bırakılan aralık: {start:.2f}-{end:.2f} sn")
    if not events_df.empty:
        print(events_df.head(10).to_string(index=False))

    # 2. Sprint Özeti (6. Hafta hız/ mesafe verisinden)
    if os.path.isfile(stats_csv):
        stats_df = pd.read_csv(stats_csv)
        sprints_df = analyzer.analyze_sprints(stats_df)
        os.makedirs(os.path.dirname(output_sprints_csv) or ".", exist_ok=True)
        sprints_df.to_csv(output_sprints_csv, index=False)

        print(f"\n--- Sprint Özeti ( maks. >={sprint_threshold_kmh:.1f} km/sa,) ---")
        if sprints_df.empty:
            print("Bu eşik üzerinde sprint kaydı bulunamadı.")
        else:
            print(sprints_df.head(10).to_string(index=False))
        print(f"Sprint CSV: {output_sprints_csv}")
    else:
        print(f"\nUyarı: {stats_csv} bulunamadı, sprint özeti atlandı.")

    # 3. 2D Takım Isı Haritaları (Doğrulanmış Hizalı Aralık)
    if os.path.isfile(calib_path) and os.path.isfile(video_path):
        aligned_df, matrices, fps = analyzer.heatmap_matrices(video_path, calib_path, track_df)
        start, end = min(matrices), max(matrices)
        density_a, count_a = analyzer.team_density(aligned_df, matrices, "A")
        density_b, count_b = analyzer.team_density(aligned_df, matrices, "B")
        common_max = max(density_a.max(), density_b.max())
        scope = f"Kare {start}-{end} | {len(matrices) / fps:.2f} sn | Ortak renk olcegi"
        map_a = analyzer.draw_heatmap(density_a, common_max, "Takim A - Kesit yerlesimi",
                                      f"{scope} | {count_a} konum kaydi")
        map_b = analyzer.draw_heatmap(density_b, common_max, "Takim B - Kesit yerlesimi",
                                      f"{scope} | {count_b} konum kaydi")
        combined = np.vstack([map_a, map_b])
        os.makedirs(os.path.dirname(output_heatmap_img) or ".", exist_ok=True)
        if not cv2.imwrite(output_heatmap_img, combined):
            raise RuntimeError(f"Isı Haritası kaydedilemedi: {output_heatmap_img}")
        print(f"Isı haritası kesiti:{scope}")
        print(f"Isı Haritası Kaydedildi: {output_heatmap_img}")
    else:
        print(f"\nUyarı: {calib_path} veya {video_path} bulunamadı, ısı haritası atlandı.")

    print(f"Olaylar CSV: {output_events_csv}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SahaMatch 7. Hafta Taktiksel Analiz (Pas, Sprint ve Isı Haritası)")
    parser.add_argument("--video", default="data/processed_videos/test_match_analytics.mp4")
    parser.add_argument("--poss-csv", default="data/outputs/analytics_possesion.csv")
    parser.add_argument("--track-csv", default="data/outputs/tracking_with_teams.csv")
    parser.add_argument("--stats-csv", default="data/outputs/analytics_player_stats.csv")
    parser.add_argument("--calib-path", default="data/outputs/homography.json")
    parser.add_argument("--output-events-csv", default="data/outputs/analytics_events.csv")
    parser.add_argument("--output-sprints-csv", default="data/outputs/analytics_sprints.csv")
    parser.add_argument("--output-heatmap", default="data/outputs/analytics_heatmap.png")
    parser.add_argument("--sprint-threshold", type=float, default=20.0, help="Sprint eşiği (km/s)")
    parser.add_argument("--exclude-seconds", type=parse_interval, action="append", default=[],
                        metavar="BASLANGIC:BITIS", help="Oyun dışı video aralığı, saniye")
    args = parser.parse_args()

    run_tactical_analysis(
        args.video,
        args.poss_csv,
        args.track_csv,
        args.stats_csv,
        args.calib_path,
        args.output_events_csv,
        args.output_sprints_csv,
        args.output_heatmap,
        sprint_threshold_kmh = args.sprint_threshold,
        excluded_intervals=args.exclude_seconds,
    )





