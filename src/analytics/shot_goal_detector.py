import argparse
import os

import cv2
import numpy as np
import pandas as pd


def parse_interval(text: str) -> tuple[float, float]:
    try:
        start, end = map(float, text.split(":"))
    except ValueError as error:
        raise argparse.ArgumentTypeError("Aralık BASLANGIC:BITIS biçiminde olmalı.") from error
    if not (np.isfinite(start) and np.isfinite(end) and 0 <= start < end):
        raise argparse.ArgumentTypeError("Aralık için 0 <= başlangıç < bitiş olmalı.")
    return start, end


class ShotGoalDetector:
    """
    7. Hafta: Top hızı/ivmesi, kale yönelimi ve pozisyon devamlılığı üzerinden
    Şut ve Gol adaylarını tespit eder; pas/top kaybı verileriyle birleşik olay günlüğü oluşturur.
    """

    def __init__(
        self,
        min_ball_conf: float = 0.20,
        min_shot_speed_bh: float = 4.2,
        min_shot_accel_bh: float = 8.0,
        cooldown_sec: float = 2.5,
        shooter_lookback_sec: float = 1.2,
    ):
        self.min_ball_conf = min_ball_conf
        self.min_shot_speed_bh = min_shot_speed_bh
        self.min_shot_accel_bh = min_shot_accel_bh
        self.cooldown_sec = cooldown_sec
        self.shooter_lookback_sec = shooter_lookback_sec

    @staticmethod
    def _estimate_camera_shifts(track_df: pd.DataFrame) -> dict[tuple[int, int], tuple[float, float]]:
        """Aynı sahnede ardışık karelerdeki oyuncu yer değiştirmelerinin medyanından kamera kaymasını tahmin eder."""
        players = track_df[(track_df["object_type"] == "player") & (track_df["track_id"] >= 0)].copy()
        players = players.sort_values(["scene_id", "track_id", "frame"])
        players["prev_frame"] = players.groupby(["scene_id", "track_id"])["frame"].shift(1)
        players["dx"] = players.groupby(["scene_id", "track_id"])["cx"].diff()
        players["dy"] = players.groupby(["scene_id", "track_id"])["cy"].diff()

        consecutive = players[players["frame"] - players["prev_frame"] == 1]
        if consecutive.empty:
            return {}

        med = consecutive.groupby(["scene_id", "frame"])[["dx", "dy"]].median()
        return {
            (int(scene), int(frame)): (float(row["dx"]), float(row["dy"]))
            for (scene, frame), row in med.iterrows()
        }

    @staticmethod
    def _frame_player_heights(track_df: pd.DataFrame) -> dict[int, float]:
        """Her karedeki ortanca oyuncu yüksekliğini (piksel) hesaplar (zoom'dan bağımsız ölçek için)."""
        players = track_df[track_df["object_type"] == "player"].copy()
        players["h"] = players["y2"] - players["y1"]
        players = players[players["h"] > 10]
        if players.empty:
            return {}
        return players.groupby("frame")["h"].median().to_dict()

    @staticmethod
    def _wide_angle_frames(
            track_df: pd.DataFrame,
            min_players: int = 6,
            min_height: float = 35.0,
            max_height: float = 180.0,
    ) -> set[int]:
        """Yalnızca geniş açılı oyun karelerini seçer (yakın çekimleri eler)."""
        players = track_df[track_df["object_type"] == "player"].copy()
        players["h"] = players["y2"] - players["y1"]
        players = players[players["h"] > 10]
        if players.empty:
            return set()
        stats = players.groupby("frame")["h"].agg(["count", "median"])
        valid = stats[
            (stats["count"] >= min_players)
            & (stats["median"].between(min_height, max_height))
            ]
        return set(valid.index.astype(int))

    def _find_shooter(
        self,
        scene_id: int,
        shot_frame: int,
        shot_time: float,
        ball_x: float,
        ball_y: float,
        poss_df: pd.DataFrame,
        track_df: pd.DataFrame,
        player_heights: dict[int, float],
    ) -> tuple[str, int, str]:
        """Şutu çeken oyuncuyu önce son onaylı top kontrolünden, yoksa en yakın oyuncudan eşler."""
        # 1. Son onaylı top taşıyıcıya bak
        if not poss_df.empty:
            sub_poss = poss_df[
                (poss_df["scene_id"] == scene_id)
                & (poss_df["frame"] <= shot_frame)
                & (poss_df["control_status"] == "observed_control")
                & (poss_df["possesing_team"].isin(["A", "B"]))
                & (poss_df["possesing_player_id"] >= 0)
            ]
            if not sub_poss.empty:
                last_row = sub_poss.sort_values("frame").iloc[-1]
                last_frame = int(last_row["frame"])
                t_rows = track_df.loc[track_df["frame"] == last_frame, "time_seconds"]
                last_time = float(t_rows.iloc[0]) if not t_rows.empty else shot_time
                if 0.0 <= (shot_time - last_time) <= self.shooter_lookback_sec:
                    return str(last_row["possesing_team"]), int(last_row["possesing_player_id"]), "possession_match"

        # 2. Yedek: şut başlangıcına yakın karelerdeki en yakın oyuncu
        nearby_players = track_df[
            (track_df["scene_id"] == scene_id)
            & (track_df["object_type"] == "player")
            & (track_df["team_id"].isin(["A", "B"]))
            & (track_df["track_id"] >= 0)
            & (track_df["frame"].between(shot_frame - 3, shot_frame))
        ]
        if nearby_players.empty:
            return "Unknown", -1, "no_shooter_found"

        ref_h = player_heights.get(shot_frame, 90.0)
        dists = np.hypot(nearby_players["cx"] - ball_x, nearby_players["cy"] - ball_y)
        best_idx = dists.idxmin()
        if float(dists.loc[best_idx]) <= 1.8 * ref_h:
            best = nearby_players.loc[best_idx]
            return str(best["team_id"]), int(best["track_id"]), "nearest_player_fallback"

        return "Unknown", -1, "no_shooter_found"

    def detect(
        self,
        track_df: pd.DataFrame,
        poss_df: pd.DataFrame,
        frame_width: int = 1920,
        frame_height: int = 1080,
        excluded_intervals=(),
    ) -> pd.DataFrame:
        """Top hareket vektörlerinden Şut ve Gol adaylarını tespit eder."""
        columns = [
            "event_type", "status", "reason", "scene_id", "frame", "time_seconds",
            "team_id", "player_id", "target_goal_side", "ball_speed_bh_s",
            "ball_accel_bh_s2", "goal_zone_entry", "scene_cut_delay_s",
        ]

        balls = track_df[track_df["object_type"] == "ball"].copy()
        balls = balls.drop_duplicates(["scene_id", "frame"], keep=False)
        balls = balls[
            balls["interpolated"].astype(str).str.strip().str.lower().isin(["false", "0"])
            & pd.to_numeric(balls["conf"], errors="coerce").ge(self.min_ball_conf)
            & np.isfinite(balls["time_seconds"])
        ].sort_values(["scene_id", "frame"])

        wide_frames = self._wide_angle_frames(track_df)
        balls = balls[balls["frame"].isin(wide_frames)]

        if balls.empty:
            return pd.DataFrame(columns=columns)

        cam_shifts = self._estimate_camera_shifts(track_df)
        player_heights = self._frame_player_heights(track_df)
        scene_end_times = track_df.groupby("scene_id")["time_seconds"].max().to_dict()

        raw_shots = []

        for scene_id, group in balls.groupby("scene_id"):
            scene_id = int(scene_id)
            group = group.sort_values("frame").reset_index(drop=True)
            if len(group) < 3:
                continue

            frames = group["frame"].to_numpy(dtype=int)
            times = group["time_seconds"].to_numpy(dtype=float)
            cx = group["cx"].to_numpy(dtype=float)
            cy = group["cy"].to_numpy(dtype=float)

            # Kamera hareketinden arındırılmış hız vektörü (oyuncu boyu / saniye)
            vx_bh = np.zeros(len(group), dtype=float)
            vy_bh = np.zeros(len(group), dtype=float)
            speed_bh = np.zeros(len(group), dtype=float)
            accel_bh = np.zeros(len(group), dtype=float)

            for i in range(1, len(group)):
                df_gap = frames[i] - frames[i - 1]
                dt = times[i] - times[i - 1]
                if df_gap <= 0 or df_gap > 8 or dt <= 1e-4:
                    continue

                cam_dx, cam_dy = 0.0, 0.0
                for f_step in range(frames[i - 1] + 1, frames[i] + 1):
                    sdx, sdy = cam_shifts.get((scene_id, f_step), (0.0, 0.0))
                    cam_dx += sdx
                    cam_dy += sdy

                rel_dx = (cx[i] - cx[i - 1]) - cam_dx
                rel_dy = (cy[i] - cy[i - 1]) - cam_dy
                ref_h = max(player_heights.get(frames[i], 90.0), 30.0)

                vx_bh[i] = (rel_dx / ref_h) / dt
                vy_bh[i] = (rel_dy / ref_h) / dt
                speed_bh[i] = float(np.hypot(vx_bh[i], vy_bh[i]))
                if speed_bh[i - 1] > 0:
                    accel_bh[i] = (speed_bh[i] - speed_bh[i - 1]) / dt

            # Şut adaylarını tara
            for i in range(1, len(group)):
                t_now = float(times[i])
                if any(b_start <= t_now <= b_end for b_start, b_end in excluded_intervals):
                    continue

                spd = float(speed_bh[i])
                acc = float(accel_bh[i])
                vx = float(vx_bh[i])
                x_norm = cx[i] / float(frame_width)
                y_norm = cy[i] / float(frame_height)

                # Aşırı imkansız sıçramaları (yanlış top tespiti) ele
                if spd > 28.0:
                    continue

                # Kale yönelimi ve yatay hareket baskınlığı kontrolü
                if spd < self.min_shot_speed_bh:
                    continue
                if abs(vx) < 0.45 * spd:
                    continue

                target_side = "right" if vx > 0 else "left"
                # Top hücum yapılan yarı sahada / kale yönünde ilerlemeli
                in_attacking_zone = (
                    (target_side == "right" and x_norm >= 0.45)
                    or (target_side == "left" and x_norm <= 0.55)
                )
                if not in_attacking_zone:
                    continue

                # İleri pencere (0.0 - 2.0 sn): top kale bölgesine ulaşıyor mu?
                future_mask = (times >= t_now) & (times <= t_now + 2.0)
                future_x = cx[future_mask] / float(frame_width)
                future_y = cy[future_mask] / float(frame_height)

                if target_side == "right":
                    goal_entry = bool(np.any((future_x >= 0.70) & (future_y >= 0.12) & (future_y <= 0.85)))
                else:
                    goal_entry = bool(np.any((future_x <= 0.30) & (future_y >= 0.12) & (future_y <= 0.85)))

                # Şut sonrası sahne kesiti gecikmesi (gol sevinci / tekrar geçiş sinyali)
                scene_end_t = float(scene_end_times.get(scene_id, t_now))
                scene_cut_delay = round(max(0.0, scene_end_t - t_now), 2)

                team_id, player_id, shooter_src = self._find_shooter(
                    scene_id, int(frames[i]), t_now, cx[i], cy[i], poss_df, track_df, player_heights
                )

                # Güven durumu sınıflandırması
                strong_shot = (
                    (acc >= self.min_shot_accel_bh or spd >= self.min_shot_speed_bh * 1.35)
                    and goal_entry
                    and player_id >= 0
                )
                status = "candidate" if strong_shot else "uncertain"
                if strong_shot:
                    reason = f"high_speed_towards_{target_side}_goal|{shooter_src}"
                elif not goal_entry:
                    reason = "high_speed_without_goal_zone_entry"
                elif player_id < 0:
                    reason = "unlinked_shooter"
                else:
                    reason = "moderate_shot_signal"

                raw_shots.append({
                    "event_type": "ShotCandidate",
                    "status": status,
                    "reason": reason,
                    "scene_id": scene_id,
                    "frame": int(frames[i]),
                    "time_seconds": round(t_now, 2),
                    "team_id": team_id,
                    "player_id": int(player_id),
                    "target_goal_side": target_side,
                    "ball_speed_bh_s": round(spd, 2),
                    "ball_accel_bh_s2": round(acc, 2),
                    "goal_zone_entry": goal_entry,
                    "scene_cut_delay_s": scene_cut_delay,
                })

        if not raw_shots:
            return pd.DataFrame(columns=columns)

        # Aynı şut pozisyonu için cooldown ile en güçlü tepe kaydı seç
        raw_df = pd.DataFrame(raw_shots).sort_values("time_seconds").reset_index(drop=True)
        dedup_events = []
        cluster = [raw_df.iloc[0].to_dict()]

        def finalize_cluster(items: list[dict]):
            # candidate olanı, sonra hızı yüksek olanı seç
            best = max(items, key=lambda r: (1 if r["status"] == "candidate" else 0, r["ball_speed_bh_s"]))
            dedup_events.append(best)

            # Gol adayı değerlendirmesi: kale bölgesine giriş + kısa sürede pozisyon sonlanması/kesiti
            if best["goal_zone_entry"] and best["scene_cut_delay_s"] <= 7.0:
                goal_status = "candidate" if (best["status"] == "candidate" and best["scene_cut_delay_s"] <= 4.5) else "uncertain"
                goal_reason = (
                    "goal_zone_entry_with_play_stop"
                    if goal_status == "candidate"
                    else "goal_zone_entry_delayed_cut"
                )
                dedup_events.append({
                    "event_type": "GoalCandidate",
                    "status": goal_status,
                    "reason": goal_reason,
                    "scene_id": best["scene_id"],
                    "frame": best["frame"],
                    "time_seconds": best["time_seconds"],
                    "team_id": best["team_id"],
                    "player_id": best["player_id"],
                    "target_goal_side": best["target_goal_side"],
                    "ball_speed_bh_s": best["ball_speed_bh_s"],
                    "ball_accel_bh_s2": best["ball_accel_bh_s2"],
                    "goal_zone_entry": True,
                    "scene_cut_delay_s": best["scene_cut_delay_s"],
                })

        for idx in range(1, len(raw_df)):
            row = raw_df.iloc[idx].to_dict()
            prev = cluster[-1]
            if row["scene_id"] == prev["scene_id"] and (row["time_seconds"] - prev["time_seconds"]) <= self.cooldown_sec:
                cluster.append(row)
            else:
                finalize_cluster(cluster)
                cluster = [row]
        finalize_cluster(cluster)

        return pd.DataFrame(dedup_events, columns=columns)


def build_unified_event_log(pass_events_df: pd.DataFrame, shot_goal_df: pd.DataFrame) -> pd.DataFrame:
    """Pas, Top Kaybı, Şut ve Gol kayıtlarını tek bir kronolojik olay günlüğünde birleştirir."""
    rows = []

    if not pass_events_df.empty:
        for _, r in pass_events_df.iterrows():
            rows.append({
                "event_type": r["event_type"],
                "status": r["status"],
                "reason": r["reason"],
                "scene_id": int(r["scene_id"]),
                "frame": int(r["to_frame"]),
                "time_seconds": float(r["time_seconds"]),
                "team_id": str(r["from_team"]),
                "player_id": int(r["from_player_id"]),
                "target_team_id": str(r["to_team"]),
                "target_player_id": int(r["to_player_id"]),
                "detail": f"gap={r['gap_seconds']}s, ball_cov={r['ball_coverage_pct']}%",
            })

    if not shot_goal_df.empty:
        for _, r in shot_goal_df.iterrows():
            rows.append({
                "event_type": r["event_type"],
                "status": r["status"],
                "reason": r["reason"],
                "scene_id": int(r["scene_id"]),
                "frame": int(r["frame"]),
                "time_seconds": float(r["time_seconds"]),
                "team_id": str(r["team_id"]),
                "player_id": int(r["player_id"]),
                "target_team_id": "None",
                "target_player_id": -1,
                "detail": (
                    f"side={r['target_goal_side']}, spd={r['ball_speed_bh_s']}bh/s, "
                    f"cut={r['scene_cut_delay_s']}s"
                ),
            })

    columns = [
        "event_id", "event_type", "status", "reason", "scene_id", "frame",
        "time_seconds", "team_id", "player_id", "target_team_id", "target_player_id", "detail",
    ]
    if not rows:
        return pd.DataFrame(columns=columns)

    unified = pd.DataFrame(rows).sort_values(["time_seconds", "frame", "event_type"]).reset_index(drop=True)
    unified.insert(0, "event_id", range(1, len(unified) + 1))
    return unified[columns]


def run_shot_goal_pipeline(
    video_path: str,
    track_csv: str,
    poss_csv: str,
    pass_events_csv: str,
    output_shots_csv: str,
    output_unified_csv: str,
    min_shot_speed_bh: float = 4.2,
    excluded_intervals=(),
):
    if not os.path.isfile(track_csv):
        raise FileNotFoundError(f"Tracking CSV bulunamadı: {track_csv}")

    frame_w, frame_h = 1920, 1080
    if os.path.isfile(video_path):
        cap = cv2.VideoCapture(video_path)
        if cap.isOpened():
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if w > 0 and h > 0:
                frame_w, frame_h = w, h
        cap.release()

    track_df = pd.read_csv(track_csv)
    poss_df = pd.read_csv(poss_csv) if os.path.isfile(poss_csv) else pd.DataFrame()
    pass_events_df = pd.read_csv(pass_events_csv) if os.path.isfile(pass_events_csv) else pd.DataFrame()

    detector = ShotGoalDetector(min_shot_speed_bh=min_shot_speed_bh)
    shot_goal_df = detector.detect(
        track_df, poss_df, frame_width=frame_w, frame_height=frame_h, excluded_intervals=excluded_intervals
    )

    os.makedirs(os.path.dirname(output_shots_csv) or ".", exist_ok=True)
    shot_goal_df.to_csv(output_shots_csv, index=False)

    unified_df = build_unified_event_log(pass_events_df, shot_goal_df)
    os.makedirs(os.path.dirname(output_unified_csv) or ".", exist_ok=True)
    unified_df.to_csv(output_unified_csv, index=False)

    print("\n--- 7. Hafta Şut ve Gol Analizi Özeti ---")
    shots = shot_goal_df[shot_goal_df["event_type"] == "ShotCandidate"]
    goals = shot_goal_df[shot_goal_df["event_type"] == "GoalCandidate"]
    print(f"Şut Adayı (candidate): {shots['status'].eq('candidate').sum()} | Belirsiz: {shots['status'].eq('uncertain').sum()}")
    print(f"Gol Adayı (candidate): {goals['status'].eq('candidate').sum()} | Belirsiz: {goals['status'].eq('uncertain').sum()}")

    if not shot_goal_df.empty:
        print("\nTespit Edilen Şut ve Gol Kayıtları:")
        print(shot_goal_df[[
            "event_type", "status", "scene_id", "time_seconds",
            "team_id", "player_id", "target_goal_side", "ball_speed_bh_s", "scene_cut_delay_s"
        ]].to_string(index=False))

    print(f"\nBirleşik Olay Günlüğü Toplam Kayıt: {len(unified_df)}")
    print(f"Şut/Gol CSV: {output_shots_csv}")
    print(f"Birleşik Olay Günlüğü CSV: {output_unified_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SahaMatch 7. Hafta Şut/Gol Tespiti ve Birleşik Olay Günlüğü")
    parser.add_argument("--video", default="data/processed_videos/test_match_analytics.mp4")
    parser.add_argument("--track-csv", default="data/outputs/tracking_with_teams.csv")
    parser.add_argument("--poss-csv", default="data/outputs/analytics_possesion.csv")
    parser.add_argument("--pass-events-csv", default="data/outputs/analytics_events.csv")
    parser.add_argument("--output-shots-csv", default="data/outputs/analytics_shots_goals.csv")
    parser.add_argument("--output-unified-csv", default="data/outputs/match_event_log.csv")
    parser.add_argument("--min-shot-speed", type=float, default=4.2, help="Minimum şut hızı (oyuncu boyu/sn)")
    parser.add_argument(
        "--exclude-seconds", type=parse_interval, action="append", default=[],
        metavar="BASLANGIC:BITIS", help="Oyun dışı video aralığı, saniye"
    )
    args = parser.parse_args()

    run_shot_goal_pipeline(
        args.video,
        args.track_csv,
        args.poss_csv,
        args.pass_events_csv,
        args.output_shots_csv,
        args.output_unified_csv,
        min_shot_speed_bh=args.min_shot_speed,
        excluded_intervals=args.exclude_seconds,
    )