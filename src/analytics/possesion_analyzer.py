import argparse
import os

import cv2
import numpy as np
import pandas as pd


class PossesionAnalyzer:
    """6. Hafta (Bölüm 1) Oyuncu-top yakınlığına göre canlı topa sahip olma (Possesion) ve top taşıyıcı analizi. """

    def __init__(self, control_ratio: float = 0.85, max_unassigned_frames: int=45,
                 fps: float = 60.0, min_ball_conf: float=0.20 ):
        self.control_ratio = control_ratio
        self.fps = fps
        self.max_unassigned_frames = round(max_unassigned_frames * fps / 60)
        self.confirmation_frames = max(2, round(.05 * fps))
        self.min_ball_conf = min_ball_conf

    def analyze(self, df: pd.DataFrame) -> tuple[dict[int, dict], dict]:
        """tracking_with_teams.csv verisini kare kare işleyerek her kare için topa sahip olan takımı ve oyuncuyu belirler."""
        players_by_frame = {
            int(f): rows for f, rows in
            df[df["object_type"] == "player" ].groupby("frame")
        }
        balls_by_frame ={
            int(f): rows for f, rows in
            df[df["object_type"] == "ball" ].groupby("frame")
        }
        scenes_by_frame = df.groupby("frame")["scene_id"].first().to_dict()
        frame_states = {}
        team_frames = {"A": 0, "B": 0}
        last_team =None
        last_touch_frame = None
        pending_key = None
        pending_frames = 0
        last_scene = None
        previous_frame = None
        status_counts = {"observed_control": 0, "held": 0, "unknown": 0}

        for frame_idx in sorted(df["frame"].unique()):
            frame_idx = int(frame_idx)
            scene_id = scenes_by_frame[frame_idx]
            if (scene_id != last_scene or previous_frame is None
                    or frame_idx != previous_frame + 1):
                last_team = None
                last_touch_frame = None
                pending_key = None
                pending_frames = 0
            last_scene = scene_id
            previous_frame = frame_idx

            balls = balls_by_frame.get(frame_idx)
            players = players_by_frame.get(frame_idx)
            team = None
            player_id = -1
            carrier_pos = None
            status = "unknown"
            reason = "ball_missing"
            nearest = None
            observed_ball = False

            if balls is not None and len(balls) == 1:
                ball = balls.iloc[0]
                is_interpolated = str(ball.get("interpolated", False)).strip().lower() == "true"
                confidence = pd.to_numeric(ball.get("conf"), errors="coerce")
                observed_ball = (not is_interpolated and pd.notna(confidence)
                                 and confidence >= self.min_ball_conf)
                reason = "ball_uncertain" if not observed_ball else "no_nearby_player"
                if observed_ball and players is not None and len(players):
                    bx, by = float(ball["cx"]), float(ball["cy"])
                    ranked = []
                    for _, player in players.iterrows():
                        height = float(player["y2"]) - float(player["y1"])
                        if height <= 0:
                            continue
                        distance = np.hypot(bx - float(player["cx"]),
                                            by - float(player["cy"])) / height
                        ranked.append((float(distance), player))
                    ranked.sort(key=lambda item:item[0])
                    if ranked and ranked[0][0] <= self.control_ratio:
                        distance, candidate = ranked[0]
                        if(candidate["team_id"] in ("A", "B")
                                and int(candidate["track_id"]) >= 0
                                and candidate.get("role","player") in
                                ("player", "goalkeeper", "kaleci")):
                            #İki rakip veya belirsiz kişi birbirine eşit yakınsa
                            # tek kareden kontrol atama.
                            ambiguous = any(
                                other["team_id"] != candidate["team_id"]
                                and other_distance - distance < .10
                                for other_distance, other in ranked[1:]
                            )
                            if not ambiguous:
                                nearest = candidate
                                reason = "candidate_pending"
                            else:
                                reason = "ambiguous_player"
                        else:
                            reason = "unknown_or_official_nearest"
            elif balls is not None and len(balls) > 1:
                reason = "multiple_ball_records"

            if nearest is not None:
                key = (str(nearest["team_id"]), int(nearest["track_id"]))
                pending_frames = pending_frames + 1 if key == pending_key else 1
                pending_key = key
                if pending_frames >= self.confirmation_frames:
                    team, player_id = key
                    carrier_pos = int(nearest["cx"]), int(nearest["cy"])
                    last_team = team
                    last_touch_frame = frame_idx
                    status = "observed_control"
                    reason = "nearby_player_confirmed"
                    team_frames[team] += 1
            else:
                pending_key = None
                pending_frames = 0

            #Kısa süreli hafıza takımsal hafıza: sadece gözlenen top serbestken.
            # Bu kareler kontrol yüzdesine ve oyuncu ID'sine eklenmez.
            if status == "unknown" and observed_ball and reason =="no_nearby_player":
                if(last_team is not None and last_touch_frame is not None
                        and frame_idx - last_touch_frame <= self.max_unassigned_frames):
                    team = last_team
                    status = "held"
                    reason = "short_team_memory"
            if status == "unknown" and (
                    not observed_ball or reason in ("ambiguous_player", "unknown_or_official_nearest")):
                last_team = None
                last_touch_frame = None

            status_counts[status] += 1
            confirmed = team_frames["A"] + team_frames["B"]
            analyzed = len(frame_states) + 1
            frame_states[frame_idx] = {
                "frame": frame_idx,
                "scene_id": scene_id,
                "possesing_team": team or "None",
                "possesing_player_id": player_id,
                "carrier_pos": carrier_pos,
                "control_status": status,
                "reason": reason,
                "pct_a": round(100 * team_frames["A"] / confirmed, 1) if confirmed else None,
                "pct_b": round(100 * team_frames["B"] / confirmed, 1) if confirmed else None,
                "coverage_pct": round(100 * confirmed / analyzed, 1)
            }

        confirmed = team_frames["A"] + team_frames["B"]
        summary = {
            "team_a_frames": team_frames["A"],
            "team_b_frames": team_frames["B"],
            "team_a_pct": round(100 * team_frames["A"] / confirmed, 1) if confirmed else None,
            "team_b_pct": round(100 * team_frames["B"] / confirmed, 1) if confirmed else None,
            "confirmed_frames": confirmed,
            "held_frames": status_counts["held"],
            "unknown_frames": status_counts["unknown"],
            "analyzed_frames": len(frame_states),
        }
        return frame_states, summary


def draw_possesion_hud(frame: np.ndarray, state: dict):
    """Videonun üst ortasına canlı topa sahip olma barı çizer."""
    h, w = frame.shape[:2]
    bar_w, bar_h = 420, 26
    x1 = (w-bar_w)//2
    y1 = 20

    #Yarı saydam arka plan paneli
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1 - 20, y1 - 10), (x1 + bar_w + 20, y1 + bar_h + 54), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    pct_a = state["pct_a"]
    pct_b = state["pct_b"]
    if pct_a is None or pct_b is None:
        cv2.rectangle(frame, (x1, y1), (x1 + bar_w, y1 + bar_h), (100, 100, 100), -1)
        cv2.putText(frame, "Yeterli kontrol verisi yok", (x1, y1 + bar_h + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, .55, (220, 220, 220), 2)
        return
    split_x = x1 + int(bar_w * (pct_a / 100.0))

    #Takım A (Mavi / Turkuaz) ve Takım B (Yeşil) barları
    cv2.rectangle(frame, (x1,y1), (split_x, y1 + bar_h), (255, 140, 0), -1)
    cv2.rectangle(frame, (split_x, y1), (x1 + bar_w, y1 + bar_h), (0, 200, 0), -1)
    cv2.rectangle(frame, (x1,y1), (x1 + bar_w, y1 + bar_h), (255, 255, 255), 1)

    #Yüzde yazıları
    cv2.putText(
        frame, f"Takim A: %{pct_a: .1f}", (x1, y1 + bar_h + 22),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 180, 80), 2
    )
    cv2.putText(
        frame, f"Takim B: %{pct_b: .1f}", (x1+ bar_w - 145, y1 + bar_h + 22),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 255, 80), 2
    )

    cv2.putText(frame, f"Kontrol kapsama: %{state.get('coverage_pct',0):.1f}",
                (x1, y1 + bar_h + 44), cv2.FONT_HERSHEY_SIMPLEX, .5,(220, 220, 220), 1)

    #Topa sahip olan oyuncunun ayağına vurgu halkası
    if state["carrier_pos"] is not None:
        cx, cy = state["carrier_pos"]
        ring_color = (255, 140, 0) if state["possesing_team"] == "A" else (0, 255, 0)
        cv2.ellipse(frame, (cx, cy), (22, 8), 0 , 0, 360, ring_color, 3)

def run_possesion_pipeline(video_path: str, input_csv: str, output_video: str, output_csv: str ):
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video bulunamadı: {video_path}")
    if not os.path.isfile(input_csv):
        raise FileNotFoundError(f"CSV bulunamadı: {input_csv}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Video açılamadı: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        cap.release()
        raise RuntimeError(f"Video FPS Bilgisi geçersiz.")
    df = pd.read_csv(input_csv)
    analyzer = PossesionAnalyzer(control_ratio = 0.85, max_unassigned_frames = 45, fps=fps)
    frame_states, summary = analyzer.analyze(df)

    #Kare bazlı sahiplik verisini CSV'ye kaydet
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    export_rows = [
        {k: v for k, v in st.items() if k != "carrier_pos"}
        for st in frame_states.values()
    ]
    pd.DataFrame(export_rows).to_csv(output_csv, index=False)

    #Videoya HUD çiz
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    os.makedirs(os.path.dirname(output_video) or ".", exist_ok=True)
    out = cv2.VideoWriter(output_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    last_state = {"pct_a": 50.0, "pct_b": 50.0, "carrier_pos": None,
                  "possesing_team": None, "coverage_pct": None}
    frame_idx = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1

            state = frame_states.get(frame_idx)
            if state is not None:
                last_state = state
                draw_possesion_hud(frame, state)
            else:
                #Analiz dışı(yakın çekim vb.) karelerde son yüzdeyi koru ama halka çizme
                hud_only = dict(last_state, carrier_pos=None)
                draw_possesion_hud(frame, hud_only)

            out.write(frame)
            if frame_idx % 100 == 0 or frame_idx == total_frames:
                print(f"6.Hafta Analiz: {frame_idx}/{total_frames} kare")

    finally:
        cap.release()
        out.release()

    print("\n--- 6. Hafta Topa Sahip olma özeti ---")
    print(f"Takım A: %{summary['team_a_pct']} ({summary['team_a_frames']}) kare)")
    print(f"Takım B: %{summary['team_b_pct']} ({summary['team_b_frames']}) kare)")
    print(f"Kontrol kaniti: {summary['confirmed_frames']} / {summary['analyzed_frames']} kare; "
          f"hafiza: {summary['held_frames']}; belirsiz: {summary['unknown_frames']}")
    print(f"Video: {output_video}\nCSV: {output_csv}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SahaMatch 6.Hafta Topa Sahip olma Analizi")
    parser.add_argument("--video",default="data/processed_videos/test_match_teams.mp4")
    parser.add_argument("--input-csv",default="data/outputs/tracking_with_teams.csv")
    parser.add_argument("--output-video",default="data/processed_videos/test_match_analytics.mp4")
    parser.add_argument("--output-csv",default="data/outputs/analytics_possesion.csv")
    args = parser.parse_args()

    run_possesion_pipeline(args.video, args.input_csv, args.output_video, args.output_csv)

