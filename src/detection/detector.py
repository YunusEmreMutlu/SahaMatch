import os
import cv2
import numpy as np
from ultralytics import YOLO

class MatchDetector:
    def __init__(self, model_path: str = "yolo11s.pt"):
#    YOLO modelini yükler. ilk çalıştırmada model ağırlıkları otomatik indirilir.
#  COCO veri setinde: 0--> person (oyuncu / hakem / kaleci)
# 32 --> sports ball (futbol topu)
        self.model = YOLO(model_path)
        self.target_classes = [0,32]
    def _is_on_pitch(self, frame, x1, y1, x2, y2)   -> bool:
        """Kişinin ayak bastığı noktanın sahanın yeşil çimi üzerinde olup olmadığını kontrol eder.
        Kamera açısı değişşe bile tribündeki seyircileri dinamik olarak eler"""
        h_frame, w_frame, _ = frame.shape
        feet_y = y2
        feet_x = int((x1+x2)/2)

        # Ayakların 15 piksel alt ve üstünden küçük bir örnek alan al
        sample_y1 = max(0, feet_y - 10)
        sample_y2 = min(h_frame, feet_y + 15)
        sample_x1 = max(0, feet_x - 15)
        sample_x2 = min(w_frame, feet_x + 15)

        patch = frame[sample_y1:sample_y2, sample_x1:sample_x2]
        if patch.size == 0:
            return True

        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        lower_green = np.array([30, 35, 35])
        upper_green = np.array([85, 255, 255])
        mask = cv2.inRange(hsv, lower_green, upper_green)

        green_ratio =np.sum(mask > 0) / (patch.shape[0] * patch.shape[1])
        return green_ratio > 0.12

    def process_video(self, input_path: str, output_path: str):
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"Video Bulunamadı: {input_path}")

        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise RuntimeError(f"Video Açılamadı: {input_path}")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        fourcc =cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        print(f"Dinamik tespit başlatıldı: {input_path}")
        print(f"Çözünürlük: {width}x{height} | FPS: {fps:.1f} | Toplam Kare: {total_frames}")

        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1

#             Sadece oyuncu (0) ve top (32) sınıflarını tespit et

            results = self.model.predict(
                source=frame,
                conf=0.15,
                classes=self.target_classes,
                imgsz=1280,
                verbose=False
            )

            for box in results[0].boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                x1,y1,x2,y2 = map(int, box.xyxy[0])
                box_h = y2 - y1


                if cls_id == 0:
                    if conf < 0.35:
                        continue

                    if(box_h / height) < 0.035:
                        continue

                    if not self._is_on_pitch(frame, x1, y1, x2, y2):
                        continue

                    color=(0,255,0) #Oyuncu: Yeşil
                    label = f"Oyuncu {conf:.2f}"

                    cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
                    cv2.putText(
                    frame,
                    label,
                    (x1, max(y1-6, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2
                    )
                elif cls_id == 32:
                    color=(0,165,255)
                    label = f"Top {conf:.2f}"
                    center_x = int((x1+x2)/2)
                    center_y = int((y1+y2)/2)
                    cv2.circle(frame,(center_x,center_y),6,color,-1)
                    cv2.putText(frame, label, (x1, max(y1-6, 15)),cv2.FONT_HERSHEY_SIMPLEX,0.5,color,2)
            out.write(frame)

            if frame_idx % 100 == 0 or frame_idx == total_frames:
                print(f"İlerleme: {frame_idx}/{total_frames} kare işlendi.")

        cap.release()
        out.release()
        print(f"Tamamlandı! Çıktı Kaydedildi: {output_path}")

if __name__ == "__main__":
    INPUT_VIDEO ="data/raw_videos/test_match.mp4"
    OUTPUT_VIDEO ="data/processed_videos/test_match_detected.mp4"

    detector = MatchDetector(model_path="yolo11s.pt")
    detector.process_video(INPUT_VIDEO, OUTPUT_VIDEO)

