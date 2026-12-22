import os
from collections import deque
import cv2
import numpy as np
import pandas as pd
import argparse

from ultralytics import YOLO


class MatchTracker:
    MAX_INTERPOLATION_SECONDS = 0.15
    SCENE_CHANGE_THRESHOLD = 35.0
    DETECTION_CONFIDENCE = 0.15
    BALL_ACQUIRE_CONFIDENCE =0.20
    IMAGE_SIZE = 1280
    BALL_MAX_SPEED = 1800.0
    BALL_POSITION_TOLERANCE = 15.0


    def __init__(self, model_path: str ="yolo11s.pt"):
        """4.Hafta: ByteTrack ile Oyuncu Takibi, Sahne Filtresi Ve Aktif Top Seçimi"""

        self.model = YOLO(model_path)
        self.target_classes = [0,32]
        self.fps = 30.0
        self.frame_scale = 1.0
        self.max_interpolation_gap = round(self.fps * self.MAX_INTERPOLATION_SECONDS)

        self.ball_trail = deque(maxlen=12)
        self._reset_ball_tracking()

    def _reset_ball_tracking(self):
        self.last_ball_pos = None
        self.ball_velocity = np.zeros(2, dtype=float)
        self.ball_missing_frames = 0
        self.previous_candidates = []
        self.previous_player_positions = {}
        self.ball_trail.clear()

    def _is_wide_shot(self, frame, min_green_ratio: float = 0.22) -> bool:
        """Tüm karedeki yeşil saha oranına bakarak yakın çekim/ gol sevinci/tribün sahnelerini tespit eder"""
        #Hız için görüntüyü küçülterek analiz et
        small =cv2.resize(frame, (320, 180))
        hsv = cv2.cvtColor(small , cv2.COLOR_BGR2HSV)
        lower_green = np.array([30, 35, 35])
        upper_green = np.array([85, 255, 255])
        mask = cv2.inRange(hsv, lower_green, upper_green)
        green_ratio = np.sum(mask > 0)/(small.shape[0] * small.shape[1])
        return green_ratio >= min_green_ratio

    def _is_on_pitch(self, frame,x1,y1,x2,y2) -> bool:
        """Oyuncunun ayak tabanındaki zemininm yeşil olup olmadığını kontrol eder"""
        h_frame, w_frame, _ = frame.shape
        feet_y = y2
        feet_x = int((x1+x2) / 2)

        y_start, y_end = max(0, feet_y - 10), min(h_frame, feet_y + 15)
        x_start, x_end = max(0, feet_x - 15), min(w_frame, feet_x + 15)

        patch = frame[y_start:y_end, x_start:x_end]
        if patch.size == 0:
            return True

        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([30, 35, 35]), np.array([85, 255, 255]))
        green_ratio = np.sum(mask > 0)/(patch.shape[0] * patch.shape[1])
        return green_ratio >= 0.12

    def _ball_gate(self, frame_steps):
        elapsed = frame_steps / self.fps
        return self.frame_scale * (self.BALL_POSITION_TOLERANCE
                                   + self.BALL_MAX_SPEED * elapsed)

    def _pitch_contour(self, frame):
        # Oyun Alanının yaklaşık çim konturu. Top havada olabileceği için
        # bu bilgiyi kesin eleme yerine aday puanında kullanıyoruz
        small =cv2.resize(frame, (480, 270), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small , cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([30, 35, 35]), np.array([85, 255, 255]))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        contour = max(contours, key=cv2.contourArea)
        return contour if cv2.contourArea(contour) >= mask.size * .12 else None

    def _annotate_ball_candidates(self, frame, candidates, players):
        height, width = frame.shape[:2]
        positions = {
            row["track_id"]: np.array([row["cx"], row["cy"]], dtype=float)
            for row in players if row["track_id"] >= 0
        }
        shifts = [
            position - self.previous_player_positions[track_id]
            for track_id, position in positions.items()
            if track_id in self.previous_player_positions
        ]
        #Çok sayıda ortak oyuncunun ortanca hareketi kamera kaymasını
        # yaklaşık temsil eder. Az Örnek varsa sıfır kabul edilir.
        camera_shift = np.median(shifts, axis=0) if len(shifts) >= 4 else np.zeros(2)
        self.previous_player_positions = positions
        contour = self._pitch_contour(frame) if candidates else None

        for candidate in candidates:
            center = np.asarray(candidate["center"], dtype=float)
            support = 0.0
            for player in players:
                foot = np.array([player["cx"], player["cy"]], dtype=float)
                player_height = max(1, player["y2"] - player["y1"])
                distance = np.linalg.norm(center - foot) / player_height
                support = max (support, float(np.clip(1 - distance / 2.5, 0,1)))
            candidate["player_support"] = support

            if contour is None:
                candidate["pitch_support"] = .5
            else:
                point = (float(center[0] * 480 / width), float(center[1] * 270 / height))
                distance = cv2.pointPolygonTest(contour, point, True)
                candidate["pitch_support"] = float(np.clip((distance + 4) / 12 , 0, 1))

            candidate["seen_previous"]= False
            candidate["motion_support"] = 0.0
            if self.previous_candidates:
                previous = min(
                    self.previous_candidates,
                    key=lambda item: np.linalg.norm(center - np.asarray(item["center"]))
                )
                delta = center - np.asarray(previous["center"])
                if np.linalg.norm(delta) <= self._ball_gate(1):
                    candidate["seen_previous"] = True
                    relative_speed = np.linalg.norm(delta - camera_shift) * self.fps / self.frame_scale
                    candidate["motion_support"] = float(np.clip(relative_speed / 140, 0, 1))

        #Sadece hemen önceki karedeki adaylarla eşleştirme yapılır.
        self.previous_candidates = candidates

    @staticmethod
    def _context_score(candidate):
        return (.50 * candidate["player_support"]
                + .30 * candidate["motion_support"]
                + .15 * candidate["pitch_support"]
                + .15 * candidate["conf"])

    def _select_active_ball(self,candidates):
        """Hareket ve saha bağlamına göre aktif top adayını seç"""
        chosen = None
        steps = self.ball_missing_frames + 1
        if self.last_ball_pos is not None:
            previous = np.asarray(self.last_ball_pos, dtype=float)
            predicted = previous + self.ball_velocity * (steps / self.fps)
            gate = self._ball_gate(steps)
            plausible = [
                candidate for candidate in candidates
                if np.linalg.norm(np.asarray(candidate["center"]) - previous) <= gate
                and(candidate["pitch_support"] >= .5
                    or candidate["player_support"] >= .12
                    or candidate ["motion_support"] >= .25)
            ]
            if plausible:
                chosen = min(
                    plausible,
                    key= lambda candidate: (
                        np.linalg.norm(np.asarray(candidate["center"]) - predicted) / gate
                        - .35 * self._context_score(candidate)
                    ),
                )
                measured_velocity = (np.asarray(chosen["center"]) - previous) * self.fps / steps
                self.ball_velocity = .5 * self.ball_velocity + .5 * measured_velocity
                speed = float(np.linalg.norm(self.ball_velocity))
                max_speed = self.BALL_MAX_SPEED * self.frame_scale
                if speed > max_speed:
                    self.ball_velocity *= max_speed /speed
            else:
                self.ball_missing_frames += 1
                if self.ball_missing_frames <= self.max_interpolation_gap:
                    return None
                # Uzun kayıptan sonra eski iz ile yeni aday arasında bağ kurma.
                self.last_ball_pos = None
                self.ball_velocity = np.zeros(2, dtype=float)
                self.ball_trail.clear()

        if chosen is None:
            #Tek başına yüksek güvenlikli sabit bir yedek topa kilitlenme.
            # Oyuncu yakınlığı ya da sahadaki hareket yeni başlangıcı desteklemeli.
            eligible = [
                c for c in candidates
                if c["conf"] >= self.BALL_ACQUIRE_CONFIDENCE and c["seen_previous"]
                   and (c["player_support"] >= .20
                        or (c["motion_support"] >= .45 and c["pitch_support"] >= .20))
            ]
            if not eligible:
                return None
            chosen = max(eligible, key= self._context_score)
            self.ball_trail.clear()
            self.ball_velocity = np.zeros(2, dtype=float)

        self.last_ball_pos = chosen["center"]
        self.ball_missing_frames = 0
        self.ball_trail.append(chosen["center"])
        return chosen

    def _interpolate_ball_gap(self, previous, current):
        if previous is None:
            return []

        frame_step = current["frame"] - previous["frame"]
        if not 1 <= frame_step - 1 <= self.max_interpolation_gap:
            return []

        records = []
        for offset in range(1,frame_step):
            fraction = offset / frame_step
            record = {
                "frame": previous["frame"] + offset,
                "object_type": "ball",
                "track_id": 0,
                "conf": None,
                "interpolated": True,
            }

            for coordinate in ("x1","y1","x2","y2", "cx", "cy"):
                start = previous[coordinate]
                end = current[coordinate]
                record[coordinate] = round(start + fraction * (end - start))
            records.append(record)
        return records


    def process_video(self, input_path: str, output_video_path: str, output_csv_path: str):
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"Video bulunamadı: {input_path}")

        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise RuntimeError(f"Video Açılamadı: {input_path}")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps =cap.get(cv2.CAP_PROP_FPS) or 30.0
        if not np.isfinite(fps) or fps <= 0:
            cap.release()
            raise RuntimeError("Video FPS bilgisi geçersiz.")
        self.fps = fps
        self.frame_scale = width / 1920.0
        self.max_interpolation_gap = max(1, round(fps * self.MAX_INTERPOLATION_SECONDS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        os.makedirs(os.path.dirname(output_video_path), exist_ok=True)
        os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

        tracking_records = []
        processed_frames = 0
        skipped_frames = 0
        no_ball_candidates = 0
        rejected_ball_frames = 0
        selected_ball_frames = 0
        self._reset_ball_tracking()
        previous_ball = None
        previous_thumbnail = None
        frame_idx = 0

        print(f"4. Hafta Takip Başlatıldı: {input_path}")
        print(f"Çözünürlük: {width}x{height} | FPS: {fps:.1f} | Toplam Kare: {total_frames}")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1

            thumbnail = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
            if previous_thumbnail is not None:
                change = cv2.absdiff(thumbnail, previous_thumbnail).mean()
                if change >= self.SCENE_CHANGE_THRESHOLD:
                    self._reset_ball_tracking()
                    previous_ball = None

            previous_thumbnail = thumbnail

            # Yakın çekim veya gol sevinciyse analizi duraklat

            if not self._is_wide_shot(frame):
                skipped_frames += 1
                self._reset_ball_tracking()
                previous_ball = None
                cv2.putText(
                    frame,
                    "Yakın Aci / Analiz Duraklatildi",
                    (30, 45),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 200, 255),
                    2
                )
                out.write(frame)
                continue

            processed_frames += 1
            results = self.model.track(
                source=frame,
                persist=True,
                tracker="bytetrack.yaml",
                conf=0.15,
                classes=self.target_classes,
                imgsz=1280,
                verbose=False
            )

            ball_candidates = []
            frame_players = []
            if results[0].boxes is not None:
                for box in results[0].boxes:
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    box_h = y2 - y1
                    track_id = int(box.id[0]) if box.id is not None else -1

                    #Oyuncu takibi

                    if cls_id == 0:
                        if conf <0.35:
                            continue
                        if not (0.035 <= (box_h / height) <= 0.35):
                            continue
                        if not self._is_on_pitch(frame, x1, y1, x2, y2):
                            continue

                        # Veriyi CSV listesine ekle
                        frame_players.append({
                            "frame": frame_idx,
                            "object_type": "player",
                            "track_id": track_id,
                            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                            "cx": int((x1 + x2) / 2),
                            "cy":y2, #Oyuncunun sahaya bastığı nokta(ayak)
                            "conf": round(conf, 3),
                            "interpolated": False,
                        })

                    elif cls_id == 32:
                        ball_candidates.append({
                            "bbox":(x1, y1, x2, y2),
                            "center": (int((x1 + x2) / 2), int((y1 + y2) / 2)),
                            "conf": conf
                        })

            # Renk ve saha hesabı çizim yapılmamış ham karede çalışır
            self._annotate_ball_candidates(frame, ball_candidates, frame_players)
            tracking_records.extend(frame_players)
            for player in frame_players:
                x1, y1, x2, y2 = (player[key] for key in ("x1", "y1", "x2", "y2"))
                track_id = player["track_id"]
                color = (0, 255, 0)
                label = f"ID: {track_id}" if track_id != -1 else "Oyuncu"
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.rectangle(frame, (x1, max(y1 - 22, 0)), (x1 + 70, y1), color, -1)
                cv2.putText(frame, label, (x1 + 4, max(y1-6, 14)),
                            cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 2)

            active_ball = self._select_active_ball(ball_candidates)
            if not ball_candidates:
                no_ball_candidates += 1
            elif active_ball is None:
                rejected_ball_frames += 1
            if active_ball is not None:
                selected_ball_frames += 1
                bx1, by1, bx2,by2 = active_ball["bbox"]
                bcx, bcy = active_ball["center"]

                ball_record = {
                    "frame": frame_idx,
                    "object_type": "ball",
                    "track_id": 0,
                    "x1":bx1, "y1":by1, "x2":bx2, "y2":by2,
                    "cx": bcx, "cy": bcy,
                    "conf": round(active_ball["conf"], 3),
                    "interpolated": False,
                }

                if len(self.ball_trail) > 1:
                    tracking_records.extend(
                        self._interpolate_ball_gap(previous_ball, ball_record)
                    )
                tracking_records.append(ball_record)
                previous_ball = ball_record

                #Top izi(trail) çizimi
                for i in range(1, len(self.ball_trail)):
                    cv2.line(frame, self.ball_trail[i - 1],self.ball_trail[i],(0,165, 255), 2)

                    #Aktif top noktası

                cv2.circle(frame,(bcx, bcy),7,(0,140,255),-1)
                cv2.circle(frame,(bcx, bcy),9,(255,255,255),2)

            out.write(frame)

            if frame_idx % 100 == 0 or frame_idx == total_frames:
                print(f"İlerleme: {frame_idx}/{total_frames} kare işlendi.")

        cap.release()
        out.release()

        #Takip verilerini CSV olarak kaydet

        columns = [
            "frame", "object_type","track_id", "x1","y1","x2","y2",
            "cx", "cy", "conf", "interpolated"
        ]

        df = pd.DataFrame(tracking_records, columns=columns)
        df = df.sort_values("frame", kind = "stable")
        df.to_csv(output_csv_path, index=False)
        interpolated_frames = int(((df["object_type"] == "ball") & (df["interpolated"] == True)).sum())
        print(f"Top takip özeti: analiz={processed_frames}, atlanan={skipped_frames}, "
              f"takip çıktısında aday yok={no_ball_candidates}, aday doğrulanmadı={rejected_ball_frames},"
              f"seçilen={selected_ball_frames}, interpolasyon={interpolated_frames}")
        print(f"Tamamlandı!\nVideo: {output_video_path}\nVeri: {output_csv_path} ({len(df)} kayıt)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SahaMatch YOLO + ByteTrack Takip Modülü")
    parser.add_argument("--video", default="data/raw_videos/test_match.mp4")
    parser.add_argument("--output-video", default="data/processed_videos/test_match_tracked.mp4")
    parser.add_argument("--output-csv", default="data/outputs/tracking_data.csv")
    args = parser.parse_args()

    INPUT_VIDEO = args.video
    OUTPUT_VIDEO = args.output_video
    OUTPUT_CSV = args.output_csv

    tracker = MatchTracker(model_path="yolo11s.pt")
    tracker.process_video(INPUT_VIDEO, OUTPUT_VIDEO, OUTPUT_CSV)


