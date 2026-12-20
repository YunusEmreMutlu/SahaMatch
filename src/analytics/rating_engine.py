import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

#9. Hafta Raporu ile uyumlu ağırlık katsayıları (Toplam = 1.00)
METRIC_WEIGHTS = {
    "passing_score": 0.25,
    "shooting_score": 0.20,
    "goal_score": 0.20,
    "possession_score": 0.15,
    "activity_score": 0.20,
}

# Aday (candidate) ve belirsiz (uncertain) olayların etki katsayıları
STATUS_WEIGHTS = {
    "candidate": 1.0,
    "uncertain": 0.35,
}

# 0-100 alt skor doygunluk referansları (kesit/maç içi üst eşik)
EVENT_BENCHMARKS = {
    "effective_passes": 2.0,
    "effective_shots": 1.0,
    "effective_goals": 1.0,
    "possession_seconds": 1.5,
}


def classify_matchmaking_tier(team_overall: float) -> str:
    """Takım Overall puanına göre eşleştirme seviye grubunu belirler."""
    if team_overall >= 75.0:
        return "İleri"
    if team_overall >= 60.0:
        return "Orta"
    return "Başlangıç"

def assess_match_balance(overall_a: float, overall_b: float) -> str:
    """İki takımın güç puanı farkına göre eşleşme dengesini değerlendirir."""
    diff = abs(overall_a - overall_b)
    if diff <= 5.0:
        return "Dengeli eşleşme"
    if diff <= 12.0:
        return "Kabul edilebilir Fark"
    return "Dengesiz eşleşme"

class RatingEngine:
    """9. Hafta: İstatistik Motoru ve Dinamik 'Overall' Puanlama Algoritması.
    Oyuncu/takım istatistiklerini birleştirir, 0-100 Overall ve eşleştirme seviyesi üretir"""

    def __init__(
            self,
            weights: dict[str, float] | None = None,
            base_rating: float = 45.0,
            min_frames_for_rating: int = 25,
    ):
        self.weights = weights or dict(METRIC_WEIGHTS)
        total_w = sum(self.weights.values())
        if not np.isclose(total_w, 1.0, atol=1e-4):
            raise ValueError(f"Ağırlık katsayılarının toplamı 1.0 olmalıdır (şu an: {total_w:.3f}).")
        self.base_rating = base_rating
        self.min_frames_for_rating = min_frames_for_rating

    @staticmethod
    def _estimate_fps(track_df: pd.DataFrame) -> float:
        """Takip CSV'sindeki zaman damgalarından yaklaşık FPS değerini çıkarır."""
        frames = track_df[["frame", "time_seconds"]].drop_duplicates("frame").sort_values("frame")
        df_diff = frames["frame"].diff()
        dt_diff = frames["time_seconds"].diff()
        valid = dt_diff[(df_diff == 1) & (dt_diff > 0)]
        if valid.empty:
            return 25.0
        med_dt = float(valid.median())
        return round(1.0 / med_dt, 2) if med_dt > 0 else 25.0

    @staticmethod
    def _compute_player_activity(track_df: pd.DataFrame, fps: float) -> pd.DataFrame:
        """Her (scene_id, track_id) oyuncusu için sahada kalma süresini ve kameradan arındırılmış göreli hareket yoğunluğuu hesaplar."""
        players = track_df[
            (track_df["object_type"] == "player")
            & (track_df["team_id"].isin(["A", "B"]))
            & (track_df["track_id"] >= 0)
        ].copy()

        if players.empty:
            return pd.DataFrame(columns=[
                "scene_id","track_id", "team_id", "team_role",
                "frames_seen", "active_seconds", "rel_movement_bh_s",
            ])

        players["h"] = (players["y2"] - players["y1"]).clip(lower=20.0)
        players = players.sort_values(["scene_id", "track_id", "frame"])
        players["prev_frame"] = players.groupby(["scene_id", "track_id"])["frame"].shift(1)
        players["dx"] = players.groupby(["scene_id", "track_id"])["cx"].diff()
        players["dy"] = players.groupby(["scene_id", "track_id"])["cy"].diff()
        players["dt"] = players.groupby(["scene_id", "track_id"])["time_seconds"].diff()

        # Kamera Kaymasını aynı karedeki tüm oyuncuların medyan hareketinden tahmin et
        consecutive = players[players["frame"] - players["prev_frame"] == 1].copy()
        if not consecutive.empty:
            cam_med = (
                consecutive.groupby(["scene_id", "frame"])[["dx", "dy"]]
                .median()
                .rename(columns={"dx":"cam_dx", "dy":"cam_dy"})
                .reset_index()
            )
            consecutive = consecutive.merge(cam_med, on=["scene_id","frame"], how="left")
            rel_dx = consecutive["dx"] - consecutive["cam_dx"].fillna(0.0)
            rel_dy = consecutive["dy"] - consecutive["cam_dy"].fillna(0.0)
            valid_dt = consecutive["dt"].where(consecutive["dt"] > 1e-4, 1.0 / fps)
            consecutive["rel_speed_bh_s"]= (np.hypot(rel_dx, rel_dy) / consecutive["h"]) / valid_dt
            # Aşırı takip sıçramalarını kırp
            consecutive["rel_speed_bh_s"] = consecutive["rel_speed_bh_s"].clip(upper=6.0)
            move_agg = (
                consecutive.groupby(["scene_id", "track_id"])["rel_speed_bh_s"]
                .mean()
                .rename("rel_movement_bh_s")
            )
        else:
            move_agg = pd.Series(dtype=float, name="rel_movement_bh_s")

        base_agg = (
            players.groupby(["scene_id", "track_id"])
            .agg(
                team_id=("team_id", lambda s: s.mode().iloc[0]),
                team_role=("team_role", lambda s: s.mode().iloc[0]),
                frames_seen=("frame", "nunique"),
                t_min=("time_seconds", "min"),
                t_max=("time_seconds", "max"),
            )
            .reset_index()
        )
        base_agg["active_seconds"] = (base_agg["frames_seen"] / fps).round(2)
        base_agg = base_agg.merge(move_agg.reset_index(), on=["scene_id", "track_id"], how="left")
        base_agg["rel_movement_bh_s"] = base_agg["rel_movement_bh_s"].fillna(0.0).round(3)

        return base_agg[[
            "scene_id", "track_id", "team_id", "team_role",
            "frames_seen", "active_seconds", "rel_movement_bh_s",
        ]]

    @staticmethod
    def _aggregate_possession(poss_df: pd.DataFrame, fps: float) -> pd.DataFrame:
        """Onaylı top kontrolü (observed_control) karelerini oyuncu bazında toplar."""
        columns = ["scene_id", "track_id", "possession_frames", "possession_seconds"]
        if poss_df.empty:
            return pd.DataFrame(columns=columns)

        obs = poss_df[
            (poss_df["control_status"] == "observed_control")
            & (poss_df["possesing_team"].isin(["A", "B"]))
            & (poss_df["possesing_player_id"] >= 0)
        ]
        if obs.empty:
            return pd.DataFrame(columns=columns)

        agg = (
            obs.groupby(["scene_id", "possesing_player_id"])["frame"]
            .nunique()
            .reset_index()
            .rename(columns={"possesing_player_id":"track_id", "frame":"possession_frames"})
        )
        agg["possession_seconds"] = (agg["possession_frames"] / fps).round(2)
        return agg[columns]

    @staticmethod
    def _aggregate_events(event_log_df: pd.DataFrame) -> pd.DataFrame:
        """Birleşik olay günlüğündeki pas, şut, gol ve top kaybı katkılarını oyuncu bazında toplar"""
        cols = [
            "scene_id", "track_id",
            "passes_confirmed", "passes_uncertain", "passes_received_eff",
            "shots_confirmed", "shots_uncertain",
            "goals_confirmed", "goals_uncertain",
            "turnovers_lost_eff", "turnovers_won_eff",
        ]
        if event_log_df.empty:
            return pd.DataFrame(columns=cols)

        stats: dict[tuple[int, int], dict[str, float]] = {}

        def ensure(scene_id: int, track_id: int) -> dict[str, float]:
            key = (scene_id, track_id)
            if key not in stats:
                stats[key] = {c: 0.0 for c in cols[2:]}
            return stats[key]

        for _, row in event_log_df.iterrows():
            scene_id = int(row["scene_id"])
            etype = str(row["event_type"])
            status = str(row["status"])
            w = STATUS_WEIGHTS.get(status, 0.35)

            pid = int(row["player_id"]) if pd.notna(row["player_id"]) else -1
            tpid = int(row["target_player_id"]) if pd.notna(row["target_player_id"]) else -1

            if etype == "PassCandidate":
                if pid >= 0:
                    rec = ensure(scene_id, pid)
                    if status == "candidate":
                        rec["passes_confirmed"] += 1
                    else:
                        rec["passes_uncertain"] += 1
                if tpid >= 0:
                    ensure(scene_id, tpid)["passes_received_eff"] += w

            elif etype == "ShotCandidate" and pid >= 0:
                rec = ensure(scene_id, pid)
                if status == "candidate":
                    rec["shots_confirmed"] += 1
                else:
                    rec["shots_uncertain"] += 1

            elif etype == "GoalCandidate" and pid >= 0:
                rec = ensure(scene_id, pid)
                if status == "candidate":
                    rec["goals_confirmed"] += 1
                else:
                    rec["goals_uncertain"] += 1

            elif etype == "TurnoverCandidate":
                if pid >= 0:
                    ensure(scene_id, pid)["turnovers_lost_eff"] += w
                if tpid >= 0:
                    ensure(scene_id, tpid)["turnovers_won_eff"] += w

        if not stats:
            return pd.DataFrame(columns=cols)

        rows = []
        for(scene_id, track_id), vals in stats.items():
            item = {"scene_id": scene_id, "track_id": track_id}
            item.update(vals)
            rows.append(item)
        return pd.DataFrame(rows, columns=cols)

    @staticmethod
    def _minmax_0_100(series: pd.Series) -> pd.Series:
        """Scikit-learn MinMaxScaler ile bir metriği 0-100 aralığına normalize eder."""
        if series.empty:
            return series
        if series.nunique(dropna=True) <= 1:
            return pd.Series(50.0 if float(series.iloc[0]) > 0 else 0.0, index=series.index)
        scaler = MinMaxScaler(feature_range=(0.0, 100.0))
        scaled = scaler.fit_transform(series.to_numpy(dtype=float).reshape(-1, 1)).ravel()
        return pd.Series(scaled, index=series.index)

    def compute_ratings(
            self,
            track_df: pd.DataFrame,
            poss_df: pd.DataFrame,
            event_log_df: pd.DataFrame,
            kinematics_df: pd.DataFrame | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
        """Oyuncu Overall tablosu, takım Overall tablosu ve özet sözlüğü döndürür."""
        fps = self._estimate_fps((track_df))
        activity_df = self._compute_player_activity(track_df, fps)
        poss_agg = self._aggregate_possession(poss_df, fps)
        ev_agg = self._aggregate_events(event_log_df)

        merged = activity_df.merge(poss_agg, on=["scene_id", "track_id"], how="left")
        merged = merged.merge(ev_agg, on=["scene_id", "track_id"], how="left")

        zero_cols = [
            "possession_frames", "possession_seconds",
            "passes_confirmed", "passes_uncertain", "passes_received_eff",
            "shots_confirmed", "shots_uncertain",
            "goals_confirmed", "goals_uncertain",
            "turnovers_lost_eff", "turnovers_won_eff",
        ]
        for col in zero_cols:
            merged[col] = merged[col].fillna(0.0)

        # 6.2/8. Hafta doğrulanmış kinematik verisi varsa ekle
        if kinematics_df is not None and not kinematics_df.empty:
            kin_cols = ["scene_id","track_id", "total_distance_m", "max_speed_kmh", "avg_speed_kmh"]
            avail = [c for c in kin_cols if c in kinematics_df.columns]
            merged = merged.merge(kinematics_df[avail], on=["scene_id", "track_id"], how="left")
        else:
            merged["total_distance_m"] = np.nan
            merged["max_speed_kmh"] = np.nan
            merged["avg_speed_kmh"] = np.nan

        # Çok kısa gürültü takipleri ele (ancak olay veya top kontrolü olan oyuncuyu koru)
        has_signal = (
            (merged["possession_frames"] > 0)
            | (merged["passes_confirmed"] + merged["passes_uncertain"] > 0)
            | (merged["shots_confirmed"] + merged["shots_uncertain"] > 0)
            | (merged["goals_confirmed"] + merged["goals_uncertain"] > 0)
            | (merged["total_distance_m"].notna())
        )
        merged = merged[(merged["frames_seen"] >= self.min_frames_for_rating) | has_signal].copy()

        if merged.empty:
            return pd.DataFrame(), pd.DataFrame(), {}

        # Etkin olay katkıları
        merged["effective_passes"] = (
            merged["passes_confirmed"] * STATUS_WEIGHTS["candidate"]
            + merged["passes_uncertain"] * STATUS_WEIGHTS["uncertain"]
            + merged["passes_received_eff"] * 0.25
        )
        merged["effective_shots"] = (
            merged["shots_confirmed"] * STATUS_WEIGHTS["candidate"]
            + merged["shots_uncertain"] * STATUS_WEIGHTS["uncertain"]
        )
        merged["effective_goals"] = (
            merged["goals_confirmed"] * STATUS_WEIGHTS["candidate"]
            + merged["goals_uncertain"] * STATUS_WEIGHTS["uncertain"]
        )

        # 0-100 Alt Metrik Skorları
        merged["passing_score"] = (
                (merged["effective_passes"] / EVENT_BENCHMARKS["effective_passes"]).clip(0.0, 1.0) * 100.0
        )
        merged["shooting_score"] = (
                (merged["effective_shots"] / EVENT_BENCHMARKS["effective_shots"]).clip(0.0, 1.0) * 100.0
        )
        merged["goal_score"] = (
                (merged["effective_goals"] / EVENT_BENCHMARKS["effective_goals"]).clip(0.0, 1.0) * 100.0
        )
        merged["possession_score"] = (
                (merged["possession_seconds"] / EVENT_BENCHMARKS["possession_seconds"]).clip(0.0, 1.0) * 100.0
        )

        # Saha içi aktiflik: sahada kalma süresi (%45) + göreli hareket yoğunluğu (%55)
        dur_norm = self._minmax_0_100(np.log1p(merged["active_seconds"]))
        mov_norm = self._minmax_0_100(merged["rel_movement_bh_s"])
        activity_score = 0.45 * dur_norm + 0.55 * mov_norm

        # Doğrulanmış hız/mesafe ölçümü olan oyunculara küçük pozitif kalite bonusu
        if merged["avg_speed_kmh"].notna().any():
            speed_bonus = (merged["avg_speed_kmh"].fillna(0.0) / 20.0).clip(0.0, 1.0) * 10.0
            activity_score = (activity_score + speed_bonus).clip(0.0, 100.0)
        merged["activity_score"] = activity_score

        # Ağırlıklı Performans Skoru (0-100)
        weighted_perf = sum(merged[col] * w for col, w in self.weights.items())

        # Top kapma bonusu / Top kaybı cezası
        turnover_adj = (merged["turnovers_won_eff"] * 2.5 - merged["turnovers_lost_eff"] * 2.5).clip(-8.0, 6.0)

        # Dinamik Oyuncu Overall (0-100)
        impact_span = 100.0 - self.base_rating
        merged["overall_rating"] = (
                self.base_rating + (weighted_perf / 100.0) * impact_span + turnover_adj
        ).clip(0.0, 100.0)

        # Okunabilir yuvarlama ve veri güven etiketi
        int_cols = [
            "frames_seen", "possession_frames",
            "passes_confirmed", "passes_uncertain",
            "shots_confirmed", "shots_uncertain",
            "goals_confirmed", "goals_uncertain",
        ]
        for c in int_cols:
            merged[c] = merged[c].astype(int)

        score_cols = [
            "passing_score", "shooting_score", "goal_score",
            "possession_score", "activity_score", "overall_rating",
        ]
        for c in score_cols:
            merged[c] = merged[c].round(1)

        def label_confidence(row) -> str:
            confirmed = row["passes_confirmed"] + row["shots_confirmed"] + row["goals_confirmed"]
            if confirmed > 0 and row["possession_frames"] > 0:
                return "Yuksek (Olay + Kontrol)"
            if confirmed > 0 or row["possession_frames"] > 0:
                return "Orta (Kismi Aksiyon)"
            return "Dusuk (Yalnizca Hareket)"

        merged["rating_basis"] = merged.apply(label_confidence, axis=1)
        merged = merged.sort_values(
            ["overall_rating", "possession_seconds", "active_seconds"], ascending=False
        ).reset_index(drop=True)

        # Takım Overall ve Eşleştirme Seviyesi Tablosu
        obs_poss = poss_df[
            (poss_df["control_status"] == "observed_control")
            & (poss_df["possesing_team"].isin(["A", "B"]))
            ] if not poss_df.empty else pd.DataFrame()
        total_obs_poss = len(obs_poss)
        poss_coverage_pct = round(100.0 * total_obs_poss / len(poss_df), 1) if len(poss_df) > 0 else 0.0

        team_rows = []
        for team_id in ("A", "B"):
            tdf = merged[merged["team_id"] == team_id]
            if tdf.empty:
                continue

            weights_time = tdf["active_seconds"].clip(lower=0.1).to_numpy(dtype=float)
            # Süre ağırlıklı oyuncu ortalaması
            weighted_team_ovr = float(np.average(tdf["overall_rating"], weights=weights_time))
            simple_mean_ovr = float(tdf["overall_rating"].mean())
            top5_ovr = float(tdf["overall_rating"].head(5).mean())

            team_poss_frames = int((obs_poss["possesing_team"] == team_id).sum()) if total_obs_poss > 0 else 0
            team_poss_pct = round(100.0 * team_poss_frames / total_obs_poss, 1) if total_obs_poss > 0 else 0.0

            # Takım Overall: Oyuncu ortalaması (%70) + İlk 5 etkili oyuncu çekirdeği (%30)
            team_overall = round(float(np.clip(0.70 * weighted_team_ovr + 0.30 * top5_ovr, 0.0, 100.0)), 1)
            tier = classify_matchmaking_tier(team_overall)

            team_rows.append({
                "team_id": team_id,
                "team_name": f"Takım {team_id}",
                "player_tracks_evaluated": len(tdf),
                "possession_pct_observed": team_poss_pct,
                "passes_confirmed": int(tdf["passes_confirmed"].sum()),
                "passes_uncertain": int(tdf["passes_uncertain"].sum()),
                "shots_confirmed": int(tdf["shots_confirmed"].sum()),
                "shots_uncertain": int(tdf["shots_uncertain"].sum()),
                "goals_confirmed": int(tdf["goals_confirmed"].sum()),
                "goals_uncertain": int(tdf["goals_uncertain"].sum()),
                "avg_passing_score": round(float(tdf["passing_score"].mean()), 1),
                "avg_shooting_score": round(float(tdf["shooting_score"].mean()), 1),
                "avg_goal_score": round(float(tdf["goal_score"].mean()), 1),
                "avg_possession_score": round(float(tdf["possession_score"].mean()), 1),
                "avg_activity_score": round(float(tdf["activity_score"].mean()), 1),
                "simple_mean_overall": round(simple_mean_ovr, 1),
                "top5_overall": round(top5_ovr, 1),
                "team_overall": team_overall,
                "matchmaking_tier": tier,
            })
        team_df = pd.DataFrame(team_rows)

        # Eşleşme Dengesi Özeti
        balance_info = {}
        if len(team_df) == 2:
            ovr_a = float(team_df.loc[team_df["team_id"] == "A", "team_overall"].iloc[0])
            ovr_b = float(team_df.loc[team_df["team_id"] == "B", "team_overall"].iloc[0])
            balance_info = {
                "team_a_overall": ovr_a,
                "team_b_overall": ovr_b,
                "overall_gap": round(abs(ovr_a - ovr_b), 1),
                "balance_assessment": assess_match_balance(ovr_a, ovr_b),
            }

        summary = {
            "fps_estimated": fps,
            "weights": self.weights,
            "base_rating": self.base_rating,
            "tier_thresholds": {"Baslangic": "< 60.0", "Orta": "60.0 - 74.9", "Ileri": ">= 75.0"},
            "possession_coverage_pct": poss_coverage_pct,
            "evaluated_player_tracks": int(len(merged)),
            "teams": team_rows,
            "matchmaking": balance_info,
            "top_players": merged.head(5)[[
                "scene_id", "track_id", "team_id", "active_seconds",
                "possession_seconds", "passes_confirmed", "shots_confirmed",
                "overall_rating", "rating_basis",
            ]].to_dict(orient="records"),
            "disclaimer": (
                "Kisa yayin kesitinde sahne kesimleri nedeniyle ID surekliligi kesintili oldugundan "
                "puanlar takip parcasi (scene_id, track_id) bazinda prototip olarak hesaplanmistir."
            ),
        }

        return merged, team_df, summary

def run_rating_engine(
    track_csv: str,
    poss_csv: str,
    event_log_csv: str,
    stats_csv: str,
    output_players_csv: str,
    output_teams_csv: str,
    output_summary_json: str,
    min_frames: int = 25,
):
    if not os.path.isfile(track_csv):
        raise FileNotFoundError(f"Tracking CSV bulunamadı: {track_csv}")

    track_df = pd.read_csv(track_csv)
    poss_df = pd.read_csv(poss_csv) if os.path.isfile(poss_csv) else pd.DataFrame()
    event_log_df = pd.read_csv(event_log_csv) if os.path.isfile(event_log_csv) else pd.DataFrame()
    kinematics_df = pd.read_csv(stats_csv) if os.path.isfile(stats_csv) else pd.DataFrame()

    engine = RatingEngine(min_frames_for_rating=min_frames)
    players_df, teams_df, summary = engine.compute_ratings(
        track_df, poss_df, event_log_df, kinematics_df
    )

    os.makedirs(os.path.dirname(output_players_csv) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(output_teams_csv) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(output_summary_json) or ".", exist_ok=True)

    players_df.to_csv(output_players_csv, index=False)
    teams_df.to_csv(output_teams_csv, index=False)
    with open(output_summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n--- 9. Hafta İstatistik Motoru & Overall Özeti ---")
    if not teams_df.empty:
        print("\n[Takım Overall & Eşleştirme Seviyesi]")
        print(teams_df[[
            "team_name", "player_tracks_evaluated", "possession_pct_observed",
            "passes_confirmed", "shots_confirmed", "team_overall", "matchmaking_tier",
        ]].to_string(index=False))

    if summary.get("matchmaking"):
        mm = summary["matchmaking"]
        print(
            f"\nEşleşme Değerlendirmesi: Takım A ({mm['team_a_overall']}) vs "
            f"Takım B ({mm['team_b_overall']}) | Fark: {mm['overall_gap']} -> {mm['balance_assessment']}"
        )

    if not players_df.empty:
        print("\n[En Yüksek Overall Puanlı İlk 10 Oyuncu Takip Parçası]")
        print(players_df.head(10)[[
            "scene_id", "track_id", "team_id", "active_seconds",
            "passing_score", "shooting_score", "possession_score",
            "activity_score", "overall_rating", "rating_basis",
        ]].to_string(index=False))

    print(f"\nOyuncu Overall CSV: {output_players_csv}")
    print(f"Takım Overall CSV:  {output_teams_csv}")
    print(f"Özet JSON:          {output_summary_json}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SahaMatch 9. Hafta İstatistik Motoru ve Overall Puanlama")
    parser.add_argument("--track-csv", default="data/outputs/tracking_with_teams.csv")
    parser.add_argument("--poss-csv", default="data/outputs/analytics_possesion.csv")
    parser.add_argument("--event-log", default="data/outputs/match_event_log.csv")
    parser.add_argument("--stats-csv", default="data/outputs/analytics_player_stats.csv")
    parser.add_argument("--output-players-csv", default="data/outputs/player_ratings.csv")
    parser.add_argument("--output-teams-csv", default="data/outputs/team_ratings.csv")
    parser.add_argument("--output-summary-json", default="data/outputs/match_summary.json")
    parser.add_argument("--min-frames", type=int, default=25, help="Değerlendirme için en az görünme karesi")
    args = parser.parse_args()

    run_rating_engine(
        args.track_csv,
        args.poss_csv,
        args.event_log,
        args.stats_csv,
        args.output_players_csv,
        args.output_teams_csv,
        args.output_summary_json,
        min_frames=args.min_frames,
    )