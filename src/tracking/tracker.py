import os
from collections import deque
import cv2
import numpy as np
import pandas as pd

from ultralytics import YOLO


class MatchTracker:
    MAX_BALL_STEP_PX = 70
    MAX_INTERPOLATION_GAP = 3
    SCENE_CHANGE_THRESHOLD = 35.0


    def __init__(self, model_path: str ="yolo11n.pt"):
        """4.Hafta: ByteTrack ile Oyuncu Takibi, Sahne Filtresi Ve Aktif Top Seçimi"""
        self.model = YOLO(model_path)
        self.target_classes = [0,32]

        self.ball_trail = deque(maxlen=12)
        self._reset_ball_tracking()

    def _reset_ball_tracking(self):
        self.last_ball_pos = None
        self.ball_missing_frames = 0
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

    def _select_active_ball(self, candidates):
        """Birden fazla top adayı varsa (penaltı noktası, saha kenarı yedek toplar vb.)
        1. Uzun Süre aynı pikselde kıpırdamadan duran sabit noktaları eler.
        2. Önceki karedeki aktif top konumuna en tutarlı adayı seçer"""

        if not candidates:
            self.ball_missing_frames += 1
            if self.ball_missing_frames >= 8:
                self.ball_trail.clear()
            if self.ball_missing_frames >= 20:
                self.last_ball_pos = None

            return None

        chosen = None
        if self.last_ball_pos is not None:
            last_x, last_y = self.last_ball_pos
            best_dist =self.MAX_BALL_STEP_PX

            for candidate in candidates:
                x, y = candidate["center"]
                distance = np.hypot(x - last_x, y - last_y)
                if distance < best_dist:
                    chosen = candidate
                    best_dist = distance


        if chosen is None:
            chosen = max(candidates, key=lambda candidate: candidate["conf"])
            self.ball_trail.clear()

        self.last_ball_pos = chosen["center"]
        self.ball_missing_frames = 0
        self.ball_trail.append(chosen["center"])
        return chosen

    def _interpolate_ball_gap(self, previous, current):
        if previous is None:
            return []

        frame_step = current["frame"] - previous["frame"]
        if not 1 <= frame_step - 1 <= self.MAX_INTERPOLATION_GAP:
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
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        os.makedirs(os.path.dirname(output_video_path), exist_ok=True)
        os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

        tracking_records = []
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
                        tracking_records.append({
                            "frame": frame_idx,
                            "object_type": "player",
                            "track_id": track_id,
                            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                            "cx": int((x1 + x2) / 2),
                            "cy":y2, #Oyuncunun sahaya bastığı nokta(ayak)
                            "conf": round(conf, 3),
                            "interpolated": False,
                        })

                        #Çizim: Temiz kutu ve sabit ID etiketi
                        color = (0, 255, 0)
                        label = f"ID: {track_id}" if track_id != -1 else "Oyuncu"
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        cv2.rectangle(frame, (x1, max(y1 - 22, 0)), (x1+ 70, y1), color, -1)
                        cv2.putText(
                            frame,
                            label,
                            (x1 + 4, max(y1 - 6, 14)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (0, 0, 0),
                            2
                        )

                        #Top adaylarını topla
                    elif cls_id == 32:
                        ball_candidates.append({
                            "bbox":(x1, y1, x2, y2),
                            "center": (int((x1 + x2) / 2), int((y1 + y2) / 2)),
                            "conf": conf
                        })

                #Tek aktif Topu seç ve Çiz
            active_ball = self._select_active_ball(ball_candidates)
            if active_ball is not None:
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
        print(f"Tamamlandı!\nVideo: {output_video_path}\nVeri: {output_csv_path} ({len(df)} kayıt)")

if __name__ == "__main__":
    INPUT_VIDEO ="data/raw_videos/test_match.mp4"
    OUTPUT_VIDEO ="data/processed_videos/test_match_tracked.mp4"
    OUTPUT_CSV ="data/outputs/tracking_data.csv"

    tracker = MatchTracker(model_path="yolo11n.pt")
    tracker.process_video(INPUT_VIDEO, OUTPUT_VIDEO, OUTPUT_CSV)



