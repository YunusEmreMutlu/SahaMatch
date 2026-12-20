import argparse
import os

import cv2
import numpy as np
import pandas as pd


EVENT_PRIORITY = {
    "GoalCandidate": 3,
    "ShotCandidate": 2,
    "PassCandidate": 1,
    "TurnoverCandidate": 0,
}

STATUS_PRIORITY = {
    "candidate": 2,
    "uncertain": 1,
}

EVENT_TITLES = {
    "GoalCandidate": "GOL ADAYI",
    "ShotCandidate": "ŞUT ADAYI",
    "PassCandidate": "PAS ADAYI",
    "TurnoverCandidate": "TOP KAYBI",
}

EVENT_ACCENT_BGR = {
    "GoalCandidate": (0, 215, 255), # Altin sarisi
    "ShotCandidate": (0, 140, 255), # Turuncu
    "PassCandidate": (80, 220, 100), # Yesil
    "TurnoverCandidate": (90, 90, 240), # Kirmizi
}

def format_mmss(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    return f"{total // 60:02d}:{total % 60:02d}"

def format_team_player(team_id: object, player_id: object) -> str:
    team_str = "Belirsiz Takim" if pd.isna(team_id) or str(team_id) in ("", "Unknown", "None") else f"Takim {team_id}"
    try:
        pid = int(player_id)
    except (TypeError, ValueError):
        pid = -1
    player_str = f"Oyuncu Id: {pid}" if pid >= 0 else "Oyuncu: Belirsiz"
    return f"{team_str} | {player_str}"


def select_highlight_events(
        event_log_df: pd.DataFrame,
        include_uncertain_shots: bool = False,
) -> pd.DataFrame:
    """Olay günlüğünden özet klibe alınacak şut ve gol kayıtlarını seçer.
    Varsayılan: Tüm Gol adayları + Onaylı (candidate) Şut adayları"""
    if event_log_df.empty:
        return event_log_df.copy()

    sg = event_log_df[event_log_df["event_type"].isin(["GoalCandidate", "ShotCandidate"])].copy()
    if sg.empty:
        return sg

    if include_uncertain_shots:
        selected = sg
    else:
        selected = sg[
            (sg["event_type"] == "GoalCandidate")
            | ((sg["event_type"] == "ShotCandidate") & (sg["status"] == "candidate"))
        ]
        # Hiç onaylı şut/ gol yoksa boş video üretmemek için tüm şut adaylarına düş
        if selected.empty:
            selected = sg

    return selected.sort_values(["time_seconds", "frame"]).reset_index(drop=True)

def build_clip_intervals(
        events_df: pd.DataFrame,
        video_duration: float,
        pre_sec: float = 4.0,
        post_sec: float = 2.5,
        merge_gap_sec: float = 0.5,
) -> list[dict]:
    """Seçilen olayların öncesi/sonrası aralıklarını hesaplar ve çakışan (veya aynı saniyedeki) olayları tek bir klipte birleştirir. """
    if events_df.empty:
        return []

    raw_clips = []
    for row in events_df.to_dict(orient="records"):
        t = float(row["time_seconds"])
        start_s = max(0.0, t - pre_sec)
        end_s = min(video_duration, t + post_sec)
        if end_s <= start_s:
            continue
        raw_clips.append({
            "start_s": start_s,
            "end_s": end_s,
            "events": [row],
        })
    if not raw_clips:
        return []

    raw_clips.sort(key=lambda c: c["start_s"])
    merged = [raw_clips[0]]

    for clip in raw_clips[1:]:
        prev = merged[-1]
        if clip["start_s"] <= prev["end_s"] + merge_gap_sec:
            prev["end_s"] = max(prev["end_s"], clip["end_s"])
            prev["events"].extend(clip["events"])
        else:
            merged.append(clip)

    final_clips = []
    for idx, clip in enumerate(merged, start=1):
        # En yüksek öncelikli olayı ana başlık olarak seç (Gol > Şut, candidate > uncertain)
        primary = max(
            clip["events"],
            key=lambda e: (
                EVENT_PRIORITY.get(str(e["event_type"]), 0),
                STATUS_PRIORITY.get(str(e["status"]), 0),
            ),
        )
        event_ids = ",".join(str(int(e["event_id"])) for e in clip["events"] if "event_id" in e)
        final_clips.append({
            "clip_index": idx,
            "start_s": round(clip["start_s"], 2),
            "end_s": round(clip["end_s"], 2),
            "duration_s": round(clip["end_s"] - clip["start_s"], 2),
            "event_time_s": round(float(primary["time_seconds"]), 2),
            "event_type": str(primary["event_type"]),
            "status": str(primary["status"]),
            "scene_id": int(primary["scene_id"]),
            "team_id": "Unknown" if pd.isna(primary["team_id"]) else str(primary["team_id"]),
            "player_id": int(primary["player_id"]) if not pd.isna(primary["player_id"]) else -1,
            "event_ids": event_ids,
        })
    return final_clips

def create_title_card(
        width: int,
        height: int,
        clip_info: dict,
        total_clips: int,
) -> np.ndarray:
    """Birleşik özet videosunda klipler arasında temiz bir geçiş kartı çizer."""
    card = np.full((height, width, 3), (22, 26, 32), dtype=np.uint8)
    accent = EVENT_ACCENT_BGR.get(clip_info["event_type"], (220, 220, 220))

    # Üst ve sol vurgu şeridi
    cv2.rectangle(card, (0, 0), (width, 8), accent, -1)
    bar_x = int(width * 0.08)
    bar_y1 = int(height * 0.34)
    bar_y2 = int(height * 0.66)
    cv2.rectangle(card, (bar_x, bar_y1), (bar_x + 10, bar_y2), accent, -1)

    title = EVENT_TITLES.get(clip_info["event_type"], clip_info["event_type"].upper())
    status_label = "ONAYLI" if clip_info["status"] == "candidate" else "BELIRSIZ"
    actor_line = format_team_player(clip_info["team_id"], clip_info["player_id"])
    time_line = f"Mac Zamani: {format_mmss(clip_info['event_time_s'])} | Klip Süresi: {clip_info['duration_s']:.1f} sn"

    tx = bar_x + 34
    cv2.putText(card, "SAHAMATCH | OTOMATİK MAC OZETI", (tx, bar_y1 + 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.78, (175, 185, 195), 2)
    cv2.putText(card, f"KLIP {clip_info['clip_index']} / {total_clips} : {title} ({status_label})",
                (tx, bar_y1 + 105), cv2.FONT_HERSHEY_SIMPLEX, 1.35, (250, 250, 250), 3)
    cv2.putText(card, actor_line, (tx, bar_y1 + 165),
                cv2.FONT_HERSHEY_SIMPLEX, 0.95, accent, 2)
    cv2.putText(card, time_line, (tx, bar_y1 + 215),
                cv2.FONT_HERSHEY_SIMPLEX, 0.78, (210, 215, 220), 2)

    return card

def draw_clip_overlay(
        frame: np.ndarray,
        clip_info: dict,
        total_clips: int,
        current_sec: float,
) -> np.ndarray:
    """Klip karesinin sol alt köşesine oyuncu ve aksiyon  bigi bandı ekler."""
    h, w = frame.shape[:2]
    accent = EVENT_ACCENT_BGR.get(clip_info["event_type"], (220, 220, 220))

    box_w = min(620, int(w * 0.45))
    box_h = 78
    x1, y2 = 20, h-20
    x2, y1 =x1+box_w, y2-box_h

    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (18, 22, 28), -1)
    cv2.addWeighted(overlay, 0.76 , frame, 0.24, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x1 + 7, y2), accent, -1)

    title = EVENT_TITLES.get(clip_info["event_type"], clip_info["event_type"].upper())
    status_label = "Onayli" if clip_info["status"] == "candidate" else "Belirsiz"
    top_line = f"OZET {clip_info['clip_index']} / {total_clips} | {title} ({status_label})"
    bottom_line = f"{format_team_player(clip_info['team_id'], clip_info['player_id'])} | {format_mmss(current_sec)}"

    cv2.putText(frame, top_line, (x1 +18, y1 + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.68, accent, 2)
    cv2.putText(frame, bottom_line, (x1 + 18, y1 + 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 240, 240), 1)
    return frame

def generate_highlights(
        video_path: str,
        event_log_csv: str,
        output_reel_path: str,
        clips_dir: str,
        manifest_csv: str,
        pre_sec: float = 4.0,
        post_sec: float = 2.5,
        card_sec: float = 1.0,
        include_uncertain_shots: bool = False,
):
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video bulunamadı: {video_path}")
    if not os.path.isfile(event_log_csv):
        raise FileNotFoundError(f"Birleşik olay günlüğü bulunamadı: {event_log_csv}")

    event_log_df = pd.read_csv(event_log_csv)
    selected_df = select_highlight_events(event_log_df, include_uncertain_shots=include_uncertain_shots)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Video açılamadı: {video_path}")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Video FPS bilgisi geçersiz.")

        video_duration = total_frames / fps
        clips = build_clip_intervals(
            selected_df,
            video_duration = video_duration,
            pre_sec = pre_sec,
            post_sec = post_sec,
        )

        if not clips:
            print("Özet klip üretilecek uygun şut/ gol olayı bulunamadı.")
            return

        os.makedirs(os.path.dirname(output_reel_path) or ".", exist_ok=True)
        os.makedirs(clips_dir, exist_ok=True)
        os.makedirs(os.path.dirname(manifest_csv) or ".", exist_ok=True)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        reel_writer = cv2.VideoWriter(output_reel_path, fourcc, fps, (width, height))
        if not reel_writer.isOpened():
            raise RuntimeError (f"Özet videosu açılamadı: {output_reel_path}")

        card_frames = max(0, int(round(fps * card_sec)))
        manifest_rows = []

        try:
            for clip in clips:
                short_tag = "goal" if clip["event_type"] == "GoalCandidate" else "shot"
                clip_filename = f"clip_{clip['clip_index']:02d}_{short_tag}_{int(round(clip['event_time_s']))}s.mp4"
                clip_path = os.path.join(clips_dir, clip_filename)

                clip_writer = cv2.VideoWriter(clip_path, fourcc, fps, (width, height))
                if not clip_writer.isOpened():
                    raise RuntimeError(f"Tekil klip yazılamadı: {clip_path}")

                #Birleşik özet videosuna geçiş kartı ekle
                if card_frames > 0:
                    card_img = create_title_card(width, height, clip, len(clips))
                    for _ in range(card_frames):
                        reel_writer.write(card_img)

                start_frame = max(0, int(round(clip["start_s"] * fps)))
                end_frame = min(total_frames - 1, int(round(clip["end_s"] * fps)))

                cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
                written = 0

                try:
                    for f_idx in range(start_frame, end_frame + 1):
                        ret, frame = cap.read()
                        if not ret:
                            break
                        current_sec = f_idx / fps
                        annotated = draw_clip_overlay(frame, clip, len(clips), current_sec)
                        clip_writer.write(annotated)
                        reel_writer.write(annotated)
                        written += 1
                finally:
                    clip_writer.release()

                row = dict(clip)
                row["clip_file"] = clip_path.replace("\\", "/")
                row["written_frames"] = written
                manifest_rows.append(row)
                print(
                    f"[Klip {clip['clip_index']}/{len(clips)}] {clip['event_type']} ({clip['status']}) | "
                    f"{clip['start_s']:.2f}s - {clip['end_s']:.2f}s ({written} kare) -> {clip_path}"
                )
        finally:
            reel_writer.release()
    finally:
        cap.release()

    manifest_df = pd.DataFrame(manifest_rows)
    manifest_df.to_csv(manifest_csv, index=False)

    print("\n--- 8. Hafta Otomatik Maç Özeti Tamamlandı ---")
    print(f"Üretilen Klip Sayısı: {len(manifest_df)}")
    print(f"Birleşik Özet Video:  {output_reel_path}")
    print(f"Tekil Klipler:        {clips_dir}")
    print(f"Özet Manifest CSV:    {manifest_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SahaMatch 8. Hafta Otomatik Maç Özeti Klip Üretici")
    parser.add_argument("--video", default="data/processed_videos/test_match_analytics.mp4")
    parser.add_argument("--event-log", default="data/outputs/match_event_log.csv")
    parser.add_argument("--output-reel", default="data/processed_videos/match_highlights.mp4")
    parser.add_argument("--clips-dir", default="data/processed_videos/highlights")
    parser.add_argument("--manifest-csv", default="data/outputs/highlights_manifest.csv")
    parser.add_argument("--pre-sec", type=float, default=4.0, help="Olay öncesi alınacak saniye")
    parser.add_argument("--post-sec", type=float, default=2.5, help="Olay sonrası alınacak saniye")
    parser.add_argument("--card-sec", type=float, default=1.0, help="Klipler arası başlık kartı süresi (sn)")
    parser.add_argument(
        "--include-uncertain-shots",
        action="store_true",
        help="Belirsiz (uncertain) şut adaylarını da özet klibe dahil et",
    )
    args = parser.parse_args()

    generate_highlights(
        args.video,
        args.event_log,
        args.output_reel,
        args.clips_dir,
        args.manifest_csv,
        pre_sec=args.pre_sec,
        post_sec=args.post_sec,
        card_sec=args.card_sec,
        include_uncertain_shots=args.include_uncertain_shots,
    )