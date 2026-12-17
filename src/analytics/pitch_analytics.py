import argparse
import json
import os

import cv2
import numpy as np
import pandas as pd

#Standart FIFA saha ölçüleri (metre)
PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0

#Ceza SAhası köşe koordinatları (Saat yönünde: Sol-Üst, Sağ-Üst,Sağ-Alt, Sol_Alt)
# Genişlik: 40.32m -> y: 13.84m ile 54.16m arası | Derinlik 16.5m
PENALTY_BOX_PRESETS = {
    "right": np.array([
        [88.5, 13.84], #1. Sol-Üst (saha içi köşe)
        [105.0, 13.84], #2. Sağ-Üst (kale çizgisi)
        [105.0, 54.16], #3. Sağ-Alt (kale çizgisi)
        [88.5, 54.16], #4. Sol-Alt (saha içi köşe)
    ], dtype=np.float32),
    "left": np.array([
        [0.0, 13.84], #1. Sol-Üst (kale çizgisi)
        [16.5, 13.84], #2. Sağ-Üst (saha içi köşe)
        [16.5, 54.16], #3. Sağ-Alt (saha içi köşe)
        [0.0, 54.16], #4. Sol-Alt (kale çzigisi)
    ], dtype=np.float32),
}

def calibrate_homography_interactive(video_path: str, frame_no: int, side:str, save_path: str):
    """Kullanıcıdan ceza sahasının 4 köşesini tıklamasını isteyip homografi matrisini hesaplar. """
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_no - 1))
    ret, frame = cap.read()
    cap.release()

    if not ret:
        raise RuntimeError(f"Kalibrasyon karesi okunamadı:kare {frame_no}")

    clicked_points = []
    display = frame.copy()
    labels = ["1: Sol-Ust", "2: Sag-Ust", "3: Sag-Alt", "4: Sol-Alt"]

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicked_points) < 4:
            clicked_points.append([x, y])
            cv2.circle(display, (x, y), 6, (0, 255, 255), -1)
            cv2.putText(
                display, labels[len(clicked_points) - 1], (x + 8, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2
            )
            cv2.imshow("Saha kalibrasyonu (4 koseye tikla - R: Sifirla, Enter: Onayla)", display)

    win_name = "Saha kalibrasyonu (4 koseye tikla - R: Sifirla, Enter: Onayla)"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, 1280, 720)
    cv2.setMouseCallback(win_name, on_mouse)

    print(f"\n[Kalibrasyon] '{side}' ceza sahasının 4 köşesine saat yönünde tıkla:")
    print("1: Sol-Ust -> 2: Sağ-Üst -> 3: Sag-Alt -> 4: Sol-Alt")
    print("Yanlış tıklarsan 'R' ile sıfırla, 4 nokta bitince 'Enter' veya 'Space' tuşuna bas.")

    while True:
        cv2.imshow(win_name, display)
        key = cv2.waitKey(20) & 0xFF
        if key in (ord("r"), ord("R")):
            clicked_points.clear()
            display = frame.copy()
        elif key in (13, 32) and len (clicked_points) == 4: #Enter veya Space
            break
        elif key == 27: #ESC
            cv2.destroyAllWindows()
            raise SystemExit("Kalibrasyon iptal edildi.")

    cv2.destroyAllWindows()

    src_pts = np.array(clicked_points, dtype=np.float32)
    dst_pts = PENALTY_BOX_PRESETS[side]
    H, _ = cv2.findHomography(src_pts, dst_pts)

    validate_calibration(H, frame_no, side)
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump({"side": side, "frame": frame_no, "matrix": H.tolist()}, f, indent=2)
    print(f"Homografi matrisi kaydedildi: {save_path}")
    return H, frame_no, side

def validate_calibration(H, frame_no, side):
    if(H is None or H.shape != (3, 3) or not np.isfinite(H).all()
            or np.linalg.matrix_rank(H) != 3 or frame_no < 1 or side not in PENALTY_BOX_PRESETS):
        raise ValueError("Geçersiz homografi kaydı. --recalibrate ile yeniden kalibre et.")


def load_or_calibrate_homography(video_path, calib_path,frame_no, side, recalibrate):
    if recalibrate or not os.path.isfile(calib_path):
        return calibrate_homography_interactive(video_path, frame_no, side, calib_path)
    with open(calib_path, "r", encoding="utf-8") as source:
        data = json.load(source)
    H = np.asarray(data["matrix"], dtype=np.float64)
    frame_no, side =int(data["frame"]), data["side"]
    validate_calibration(H, frame_no, side)
    print(f"Kalibrasyon: {calib_path}, kare {frame_no}, kale {side}")
    return H, frame_no, side


def alignment_image(frame):
    height, width = frame.shape[:2]
    small = cv2.resize(frame,(640, round(height * 640 / width)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)


def boundary_templates(reference, H, side, frame_shape):
    """Ceza sahası ve altıpas köşelerinin çevresinden görüntü yamaları al"""
    goal_x = 105.0 if side == "right" else 0.0
    inner_x = 99.5 if side == "right" else 5.5
    goal_area = np.array([(x, y) for x in (goal_x, inner_x) for y in (24.84, 43.16)])
    points = np.vstack((PENALTY_BOX_PRESETS[side], goal_area))
    corners = cv2.perspectiveTransform(points.reshape(-1, 1, 2), np.linalg.inv(H))[:,0]
    scale = np.array([reference.shape[1] / frame_shape[1], reference.shape[0] / frame_shape[0]])
    templates = []
    radius, search_margin = 10, 5
    for x, y in np.rint(corners * scale).astype(int):
        margin = radius + search_margin
        if not (margin <= x < reference.shape[1] - margin and margin <= y < reference.shape[0] - margin):
            continue
        patch = reference[y - radius:y + radius + 1, x - radius:x + radius + 1]
        if patch.std() >= 9:
            templates.append((x, y, patch, radius, search_margin))
    return templates


def camera_aligned(gray, templates):
    if len(templates) < 4:
        return False
    stable = 0
    for x, y, patch, radius, search_margin in templates:
        margin = radius + search_margin
        region = gray[y - margin:y + margin + 1, x - margin:x + margin + 1]
        matches = cv2.matchTemplate(region, patch, cv2.TM_CCOEFF_NORMED)
        _, correlation, _, (dx, dy) = cv2.minMaxLoc(matches)
        if correlation >= 0.80 and np.hypot(dx - search_margin, dy - search_margin) <= 1.5:
            stable += 1
    return stable >= max(4, np.ceil(0.75 * len(templates)))


def aligned_frames(cap, H, reference_frame, side, fps, total_frames):
    """Referansın iki yanındaki kısa, kesintisiz ve hizalı bölümü bul."""
    cap.set(cv2.CAP_PROP_POS_FRAMES, reference_frame - 1)
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError(f"Kalibrasyon karesi okunamadı:{reference_frame}")
    reference = alignment_image(frame)
    templates = boundary_templates(reference, H, side, frame.shape)
    radius = round(2 * fps)
    first = max(1, reference_frame - radius)
    last = reference_frame + radius
    if total_frames > 0:
        last = min(total_frames, last)
    cap.set(cv2.CAP_PROP_POS_FRAMES, first - 1)
    aligned = {reference_frame}
    for number in range(first, last + 1):
        ok, current = cap.read()
        if not ok:
            break
        if number != reference_frame and camera_aligned(alignment_image(current), templates):
            aligned.add(number)
    start = end = reference_frame
    while start - 1 in aligned:
        start -= 1
    while end + 1 in aligned:
        end += 1
    return range(start, end + 1)


def compute_kinematics(df: pd.DataFrame, H:np.ndarray, max_speed_kmh: float = 38.0):
    """Piksel koordinatlarını metreye çevirir; oyuncu bazlı mesafe ve hız istatistiklerini hesaplar."""
    df = df.copy()
    points = df[["cx", "cy" ]].to_numpy(dtype=np.float64)
    homogeneous = np.column_stack((points, np.ones(len(points)))) @ H.T
    with np.errstate(divide="ignore", invalid="ignore"):
        df[["pitch_x", "pitch_y"]] = homogeneous[:, :2] / homogeneous[:, 2, None]
    df["speed_kmh"] = np.nan

    in_pitch = (df["pitch_x"].between(0, PITCH_LENGTH) & df["pitch_y"].between(0, PITCH_WIDTH))
    players = df[(df["object_type"] == "player") & in_pitch & (df["track_id"] >= 0)]
    columns = ["scene_id", "track_id", "team_role", "frames_seen", "measured_seconds",
               "total_distance_m", "max_speed_kmh", "avg_speed_kmh"]
    stats_rows = []
    for(scene_id, track_id), group in players.groupby(["scene_id", "track_id"]):
        group = group.sort_values("frame").drop_duplicates(subset="frame", keep=False)
        distances, times, speeds = [],[],[]
        for _, run in group.groupby(group["frame"].diff().ne(1).cumsum()):
            if len(run) < 5:
                continue
            xy = run[["pitch_x", "pitch_y"]].rolling(5, center=True, min_periods=1).mean().to_numpy()
            dx, dy = np.diff(xy, axis=0).T
            step = np.hypot(dx, dy)
            dt = np.diff(run["time_seconds"].to_numpy(dtype=float))
            with np.errstate(divide="ignore", invalid="ignore"):
                speed = 3.6 * step / dt
            valid = np.isfinite(speed) & (dt > 0) & (speed <= max_speed_kmh)
            df.loc[run.index[1:], "speed_kmh"] = np.where(valid, speed, np.nan)
            distances.extend(step[valid])
            times.extend(dt[valid])
            speeds.extend(speed[valid])
        if speeds:
            distance, duration = sum(distances), sum(times)
            stats_rows.append({
                "scene_id": int(scene_id),
                "track_id": int(track_id),
                "team_role": group["team_role"].iloc[0],
                "frames_seen": len(group),
                "measured_seconds": round(duration, 2),
                "total_distance_m": round(distance, 1),
                "max_speed_kmh": round(max(speeds), 1),
                "avg_speed_kmh": round(3.6 * distance / duration, 1),
            })
    return df, pd.DataFrame(stats_rows, columns=columns).sort_values("total_distance_m", ascending=False)


def draw_2d_radar(frame: np.ndarray, frame_rows: pd.DataFrame | None, radar_w: int = 360, radar_h: int = 230):
    """Videonun alt ortasına 2D kuşbakışı taktik radar çizer."""
    h, w = frame.shape[:2]
    x0 = (w - radar_w) // 2
    y0 = h - radar_h - 18

    # Yarı saydam yeşil saha zemini
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0,y0), (x0+radar_w, y0+radar_h), (25,95,35), -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)

    # Saha çizgileri ( dış çerçeve, orta çizgi, orta yuvarlak, ceza sahaları)
    white = (235, 235, 235)
    cv2.rectangle(frame, (x0,y0), (x0+radar_w, y0+radar_h), white, 2)
    cv2.line(frame, (x0 + radar_w // 2, y0), (x0 + radar_w // 2, y0 + radar_h), white, 1)
    cv2.circle(frame, (x0 + radar_w // 2, y0 + radar_h // 2), int (radar_w * (9.15 / PITCH_LENGTH)), white, 1)

    box_w_px = int(radar_w * (16.5 / PITCH_LENGTH))
    box_y1 = y0 + int(radar_h * (13.84 / PITCH_WIDTH))
    box_y2 = y0 + int(radar_h * (54.16 / PITCH_WIDTH))
    cv2.rectangle(frame, (x0, box_y1), (x0 + box_w_px, box_y2), white, 1)
    cv2.rectangle(frame, (x0 + radar_w - box_w_px, box_y1), (x0+ radar_w, box_y2), white, 1)

    if frame_rows is None or frame_rows.empty:
        return

    color_map = {
        "A": (255, 140, 0),
        "B": (0, 255, 0),
    }

    for _, row in frame_rows.iterrows():
        px, py = row["pitch_x"], row["pitch_y"]
        #Saha sınırları dışına aşırı taşan noktaları radara basma
        if not (0 <= px <= PITCH_LENGTH and 0 <= py <= PITCH_WIDTH):
            continue

        rx = x0 + int(np.clip(px / PITCH_LENGTH, 0.0, 1.0) * radar_w)
        ry = y0 + int(np.clip(py / PITCH_WIDTH, 0.0, 1.0) * radar_h)

        if row["object_type"] == "ball":
            cv2.circle(frame, (rx, ry), 5, (0, 165, 255), -1)
            cv2.circle(frame, (rx, ry), 6, (255, 255, 255), 1)
        else:
            c = color_map.get(str(row["team_id"]), (200, 200, 200))
            cv2.circle(frame, (rx, ry), 5, c, -1)
            cv2.circle(frame, (rx, ry), 6, (0, 0, 0), 1)


def run_pitch_analytics(
        video_path: str,
        input_csv: str,
        output_video: str,
        output_stats_csv: str,
        calib_path:str,
        calib_frame: int,
        side: str,
        recalibrate: bool,
):
    H, reference_frame, side = load_or_calibrate_homography(
        video_path, calib_path, calib_frame, side, recalibrate
    )
    df = pd.read_csv(input_csv)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Video Açılamadı: {video_path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    try:
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Video FPS bilgisi geçersi.")
        valid_frames = aligned_frames(cap, H, reference_frame, side, fps, total_frames)
        reference_scenes = df.loc[df["frame"] == reference_frame, "scene_id"].unique()
        if len(reference_scenes) != 1:
            raise ValueError("Kalibrasyon karesinin takip CSV'sinde tek bir scene_id kaydı olmalı.")
        scene = reference_scenes[0]
        #CSV sahne sınırını ek bir güvenlik koşulu olarak uygula.
        valid_scene_frames = set(df.loc[df["scene_id"] == scene, "frame"])
        start = end = reference_frame
        while start -1 in valid_frames and start - 1 in valid_scene_frames:
            start -= 1
        while end +1 in valid_frames and end +1 in valid_scene_frames:
            end += 1
        valid_frames = range(start, end + 1)
        print(f"Onaylanan radar aralığı: {start}-{end} ({len(valid_frames)} kare).")
        subset = df[df["frame"].between(start, end)]
        enriched_df, stats_df = compute_kinematics(subset, H)
        rows_by_frame = {int(f): rows for f, rows in enriched_df.groupby("frame")}
        if not cap.set(cv2.CAP_PROP_POS_FRAMES, 0):
            raise RuntimeError("Video başa alınamadı.")
        os.makedirs(os.path.dirname(output_video) or ".", exist_ok=True)
        out = cv2.VideoWriter(output_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        if not out.isOpened():
            out.release()
            raise RuntimeError(f"Radar videosu yazılamadı: {output_video}")
    except Exception:
        cap.release()
        raise

    frame_idx = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1

            if frame_idx in valid_frames:
                draw_2d_radar(frame, rows_by_frame.get(frame_idx))

            out.write(frame)
            if frame_idx % 100 == 0 or frame_idx == total_frames:
                print(f"6.Hafta (Bölüm 2) Radar: {frame_idx} / {total_frames} kare")
    finally:
        cap.release()
        out.release()


    os.makedirs(os.path.dirname(output_stats_csv) or ".", exist_ok=True)
    stats_df.to_csv(output_stats_csv, index=False)
    if stats_df.empty:
        print("Hız/ Mesafe için en az 5 ardışık geçerli oyuncu konumu bulunamadı.")
    print("\n--- Oyuncu Hız & Mesafe Özeti (ilk 10) ---")
    print(stats_df.head(10).to_string(index=False))
    print(f"\nVideo: {output_video}\nİstatistik CSV: {output_stats_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SahaMatch 6.Hafta (Bölüm 2) 2D Saha & Hız/Mesafe Analizi")
    parser.add_argument("--video", default="data/processed_videos/test_match_analytics.mp4")
    parser.add_argument("--input-csv", default="data/outputs/tracking_with_teams.csv")
    parser.add_argument("--output-video", default="data/processed_videos/test_match_radar.mp4")
    parser.add_argument("--output-stats-csv", default="data/outputs/analytics_player_stats.csv")
    parser.add_argument("--calib-path", default="data/outputs/homography.json")
    parser.add_argument("--calib-frame", type=int, default=30, help="Ceza Sahasının net göründüğü kare numarası")
    parser.add_argument("--side", choices=["left","right"],default="right", help = "Hangi ceza sahasına tıklanacağı")
    parser.add_argument("--recalibrate", action="store_true", help="Mevcut kalibrasyonu yoksayıp yeniden tıkla")
    args = parser.parse_args()

    run_pitch_analytics(
        args.video, args.input_csv, args.output_video, args.output_stats_csv,
        args.calib_path, args.calib_frame, args.side, args.recalibrate
    )


