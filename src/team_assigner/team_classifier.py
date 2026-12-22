import argparse
import os

import cv2
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

TEAM_NAMES = ("Takım A", "Takım B")
ROLE_INFO = {
    "Takım A": ("player", "A"),
    "Takım B": ("player", "B"),
    "Kaleci A": ("kaleci", "A"),
    "Kaleci B": ("kaleci", "B"),
    "Referee": ("referee", None),
    "Unknown": ("unknown", None),
    "Ball": ("ball", None),
}
ROLE_COLORS = {
    "Takım A": (255, 140, 0),
    "Takım B": (0, 255, 0),
    "Kaleci A": (255, 140, 0),
    "Kaleci B": (0, 255, 0),
    "Referee": (0, 230, 255),
    "Unknown": (200, 200, 200),
}

class TeamClassifier:
    """5. Hafta: Oyuncu forma bölgesinden renk çıkarımı ve K- Means ile Takım A/ Takım B/ Hakem Sınıflandırması."""

    def __init__(self):
        self.references ={}
        self.team_kmeans = None
        self.team_labels_map = {}
        self.cluster_limits = {}


    def extract_jersey_crop(self, frame, x1, y1, x2, y2):
        """Oyuncu kutusunun üst-orta gövde kısmını (forma bölgesi) kırpar.
         Baş ve alt bacak/çim bölgesini dışarıda bırakır."""

        h, w = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        box_w, box_h = x2 - x1, y2 - y1

        if box_w < 8 or box_h < 15:
            return None
        return frame[y1 + int(box_h * .20):y1 + int(box_h * .55), x1 + int(box_w * .22):x2 - int(box_w * .22)]

    def jersey_feature(self, crop):
        if crop is None or crop.size == 0:
            return None
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hue, sat, val = hsv.reshape(-1, 3).astype(np.int16).T
        #Formanın rengi ne olursa olsun koru yeşilde bir takım rengi olabilir.
        if len(hue) < 8:
            return None
        # 12 renk tonu, düşük/yüksek doygunluk için iki ayrı kutular;
        #Ayrıca koyu, gri ve beyaz pikseller. Desenli forma iki renk taşır.
        bins = ((hue + 7) % 180) // 15 + 12 * (sat >= 145)
        bins[val < 65] = 24
        bins[(sat < 55) & (val >= 65) & (val < 155)] = 25
        bins[(sat < 55) & (val >= 155)] = 26
        hist =np.bincount(bins, minlength=27).astype(np.float32)
        return np.sqrt(hist/ hist.sum())

    def add_reference(self, label, feature):
        if feature is not None:
            self.references.setdefault(label, []).append(feature)

    def reference_distances(self, feature):
        return sorted(
            (min(float(np.linalg.norm(feature - sample)) for sample in samples), label)
            for label, samples in self.references.items()
        )

    def reference_role(self, feature):
        distances = self.reference_distances(feature)
        if not distances:
            return "Unknown"
        distance, label = distances[0]
        #Benzer forma veya gürültülü kırpma varsa zorla sınıflandırma yapma
        if distance > .83:
            return "Unknown"
        if len(distances) > 1 and distances[1][0] - distance < .08:
            return "Unknown"
        return label

    def fit_teams(self, track_features, track_weights=None):
        features = list(track_features)
        weights = list(track_weights) if track_weights is not None else [1] * len(features)
        self.team_kmeans = None
        self.team_labels_map = {}
        self.cluster_limits = {}
        if self.references:
            # İsteğe bağlı, bu videodan kullanıcı tarafından seçilen referanslar.
            samples = [feature for feature in features
                       if self.reference_role(feature) in TEAM_NAMES]
            for label in TEAM_NAMES:
                samples.extend(self.references.get(label, []))
            if len(samples) < 4:
                return False
            data = np.array(samples)
            model = KMeans(n_clusters=2, n_init=10, random_state=42).fit(data)
            centers = model.cluster_centers_
            if np.linalg.norm(centers[0] - centers[1]) < .12:
                return False
            costs = np.array([
                [np.mean([np.linalg.norm(center - ref)
                          for ref in self.references[label]])
                 for label in TEAM_NAMES] for center in centers
            ])
            selected = [0, 1] if costs[0, 0] + costs[1, 1] <= costs[1, 0] + costs[0, 1] else [1, 0]
        else:
            # Renk sayısını baştan ikiye zorlama: kaleci, hakem ve diğer kişiler
            # farklı kümeler oluşturabilir. Ancak k>2 geçersiz kalırsa tüm videoyu
            # Unknown yapmak yerine geçerli k=2 adayına düş.
            if len(features) < 4:
                return False
            data = np.array(features)
            weights = np.array(weights, dtype=float)
            unique_count = len(np.unique(data, axis=0))
            max_k = min(5, unique_count, len(data) - 1)
            best_score = -np.inf
            model = None
            selected = None
            k2_fallback = None

            for k in range(2, max_k + 1):
                candidate = KMeans(n_clusters=k, n_init=10, random_state=42)
                candidate.fit(data, sample_weight=weights)
                if len(np.unique(candidate.labels_)) != k:
                    continue
                raw_sil = silhouette_score(
                    data,
                    candidate.labels_,
                    sample_size=min(1500, len(data)),
                    random_state=42,
                )
                score = raw_sil - .04 * (k - 2)
                counts = np.bincount(candidate.labels_, minlength=k)
                support = np.bincount(candidate.labels_, weights=weights, minlength=k)
                cand_selected = list(np.argsort(-support, kind="stable")[:2])
                a, b = cand_selected
                other = [i for i in range(k) if i not in cand_selected]
                center_dist = float(np.linalg.norm(
                    candidate.cluster_centers_[a] - candidate.cluster_centers_[b]
                ))

                if k == 2:
                    k2_fallback = (raw_sil, candidate, cand_selected, counts, support, center_dist)

                # İki baskın takım koşulunu döngü içinde doğrula
                if counts[a] < 2 or counts[b] < 2 or support[b] < .20 * support[a]:
                    continue
                if other and max(support[i] for i in other) >= .75 * support[b]:
                    continue
                if center_dist < .16:
                    continue

                if score > best_score:
                    best_score, model, selected = score, candidate, cand_selected

            if model is None or best_score < .10:
                if k2_fallback is not None:
                    raw_sil, cand, cand_sel, counts, support, center_dist = k2_fallback
                    a, b = cand_sel
                    if (
                        raw_sil >= .06
                        and counts[a] >= 2
                        and counts[b] >= 2
                        and support[b] >= .18 * support[a]
                        and center_dist >= .15
                    ):
                        model, selected, best_score = cand, cand_sel, raw_sil

            if model is None or selected is None:
                return False

            print(
                f"Seçilen küme sayısı k={model.n_clusters}, skor={best_score:.3f}, "
                f"merkez mesafesi={np.linalg.norm(model.cluster_centers_[selected[0]] - model.cluster_centers_[selected[1]]):.3f}"
            )

        self.team_kmeans = model
        self.team_labels_map = {cluster: label for cluster, label in zip(selected, TEAM_NAMES)}
        for cluster in selected:
            members = data[model.labels_ == cluster]
            distances = np.linalg.norm(members - model.cluster_centers_[cluster], axis=1)
            if len(distances):
                self.cluster_limits[int(cluster)] = float(np.clip(
                    np.quantile(distances, .90) + .18, .35, .83))
        return True

    def predict_feature(self, feature):
        if feature is None:
            return "Unknown"
        reference =self.reference_role(feature)
        if self.references and reference not in TEAM_NAMES:
            return reference
        if self.team_kmeans is None:
            return "Unknown"
        distances = np.linalg.norm(self.team_kmeans.cluster_centers_ - feature, axis=1)
        order = np.argsort(distances)
        nearest = int(order[0])
        if nearest not in self.team_labels_map:
            return "Unknown"
        if (distances[nearest] > self.cluster_limits.get(nearest, .83)
            or distances[order[1]] - distances[nearest] < .06):
            return "Unknown"
        role =self.team_labels_map[nearest]
        if self.references and  role != reference:
            return "Unknown"
        return role

def build_pitch_mask(frame):
    """En büyük bağlantılı çim alanının konturunu doldur."""
    small = cv2.resize(frame, (480, 270), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, np.array([30, 35, 35]), np.array([85, 255, 255]))
    kernel = np.ones((7, 7), dtype=np.uint8)
    green = cv2.morphologyEx(green, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(green, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(green)
    if contours:
        contour = max(contours, key=cv2.contourArea)
        if cv2.contourArea(contour) >= green.size * .12:
            cv2.drawContours(mask, [contour], -1, 255, cv2.FILLED)
    return mask


def on_pitch(mask, frame_shape, x,y):
    h, w = frame_shape[:2]
    mh, mw = mask.shape
    if not (0 <= x < w and 0 <= y <= h):
        return False
    gx = min(mw - 1, int(x * mw / w))
    gy = min(mh - 1, int(y * mh / h))
    patch= mask[max(0, gy - 3):gy + 4, max(0, gx - 3):gx + 4]
    return float(np.mean(patch > 0)) >= .25


def group_rows(df, object_type):
    return {int(frame): rows for frame, rows in
            df[df["object_type"] == object_type].groupby("frame")}


def box_from_row(row):
    return tuple(int(row[k]) for k in ("x1", "y1", "x2", "y2"))


def load_kit_references(reference_csv, players):
    """İsteğe bağlı csv: frame,track_id,team_role; kutuyu takip csv' sinden al"""
    if reference_csv is None:
        return {}, set()
    table = pd.read_csv(reference_csv)
    required = {"frame", "track_id", "team_role"}
    if not required.issubset(table.columns):
        raise ValueError("Referans CSV sütünları: frame, track_id, team_role")
    allowed = {"Takım A", "Takım B", "Kaleci A", "Kaleci B", "Referee"}
    labels = set(table["team_role"])
    if not set(TEAM_NAMES).issubset(labels) or not labels.issubset(allowed):
        raise ValueError("Takım A ve Takım B referansları gerekli; özel roller isteğe bağlı.")
    frames = {}
    for _, row in table.iterrows():
        frame_idx = int(row["frame"])
        track_id = int(row["track_id"])
        records = players.get(frame_idx)
        if records is None or track_id < 0:
            raise ValueError (f"Referans bulunamadı: kare {frame_idx}, ID {track_id}")
        matches = records[records["track_id"] == track_id]
        if len(matches) != 1:
            raise ValueError (f"Referans tekil değil veya yok: kare {frame_idx}, ID {track_id}")
        frames.setdefault(frame_idx, []).append((row["team_role"], box_from_row(matches.iloc[0])))
    return frames, labels


def run_team_assignment_demo(video_path, csv_path, output_video_path,
                            output_csv_path, reference_csv = None):
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video bulunamadı: {video_path}")
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Takip CSV bulunamadı: {csv_path}")
    df = pd.read_csv(csv_path)
    players = group_rows(df, "player")
    balls = group_rows(df, "ball")
    reference_frames, expected_references = load_kit_references(reference_csv, players)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Video açılamadı: {video_path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        cap.release()
        raise RuntimeError("Video FPS bilgisi geçersiz.")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    classifier = TeamClassifier()
    # 1. Aşama: Tam videodan seyrek renk örnekleri, sahne ve saha filtresi.
    print("Takım renk kümeleri için örnekler toplanıyor...")
    track_samples = {}
    accepted = {}
    scenes = {}
    scene_id = 1
    previous_thumbnail = None
    stride = max(1, round(fps / 10))
    frame_idx = 0
    rejected = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        thumbnail = cv2.resize(frame, (64, 36), interpolation = cv2.INTER_AREA)
        if previous_thumbnail is not None and cv2.absdiff(thumbnail, previous_thumbnail).mean() >= 35:
            scene_id += 1
        previous_thumbnail = thumbnail
        scenes[frame_idx] = scene_id
        for label, box in reference_frames.get(frame_idx, []):
            classifier.add_reference(label,classifier.jersey_feature(
                classifier.extract_jersey_crop(frame, *box)))
        rows = players.get(frame_idx)
        if rows is None:
            continue
        mask = build_pitch_mask(frame)
        for index, row in rows.iterrows():
            box = box_from_row(row)
            x1, y1, x2, y2 = box
            if not on_pitch(mask, frame.shape, (x1 + x2) // 2, y2):
                rejected += 1
                continue
            track_id = int(row["track_id"])
            key = (scene_id, track_id) if track_id >= 0 else None
            accepted[index] = key
            if key is not None and (frame_idx - 1) % stride == 0:
                feature = classifier.jersey_feature(classifier.extract_jersey_crop(frame, *box))
                if feature is not None:
                    track_samples.setdefault(key, []).append(feature)
    cap.release()
    missing = expected_references - set(classifier.references)
    if missing:
        raise RuntimeError (f"Forma referansları okunamadı: {sorted(missing)}")
    means = {key:np.mean(samples, axis=0) for key, samples in track_samples.items()}
    fitted = classifier.fit_teams(means.values(),
                                  [len(track_samples[key]) for key in means])
    #Çok kareden oylama: bir takip parçası boyunca etiket sabittir.
    roles = {}
    for key, samples in track_samples.items():
        labels = [classifier.predict_feature(feature) for feature in samples]
        counts = {label: labels.count(label) for label in set(labels)}
        winner = max(counts, key=counts.get)
        roles[key] = winner if counts[winner] > len(labels) / 2 else "Unknown"
    print(f"Takım kümeleme: {fitted}; saha dışı elenen kayhıt: {rejected}")
    if not reference_csv:
        print("Otomatik mod: kaleci/ hakem rolleri renklerinden kesin belirlenemez; belirsiz kişiler Unknown kalabilir.")

    # Aşama 2: Etiketleri ham kareye çiz ve özgün koordinatları zenginleştirir.
    cap = cv2.VideoCapture(video_path)
    for path in (output_video_path, output_csv_path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    out = cv2.VideoWriter(output_video_path, cv2.VideoWriter_fourcc(*"mp4v"),
                          fps, (width, height))
    if not cap.isOpened() or not out.isOpened():
        cap.release()
        out.release()
        raise RuntimeError("Video girdi veya çıktı dosyası açılamadı.")
    enriched = []
    frame_idx = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1
            scene_id = scenes[frame_idx]
            rows = players.get(frame_idx)
            if rows is not None:
                for index, row in rows.iterrows():
                    if index not in accepted:
                        continue
                    key = accepted[index]
                    role = roles.get(key,"Unknown")
                    track_id = int(row["track_id"])
                    x1, y1, x2, y2 = box_from_row(row)
                    color = ROLE_COLORS[role]
                    label = f"ID: {track_id} | {role}" if track_id >= 0 else role
                    cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
                    cv2.putText(frame, label, (x1,max(y1-6, 15)),
                                cv2.FONT_HERSHEY_SIMPLEX, .5, color, 2)
                    enriched.append(enrich_row(row, role, scene_id, fps))
            rows = balls.get(frame_idx)
            if rows is not None:
                for _, row in rows.iterrows():
                    cv2.circle(frame, (int(row["cx"]), int(row["cy"])), 7, (0, 140, 255), -1)
                    enriched.append(enrich_row(row, "Ball", scene_id, fps))
            out.write(frame)
            if frame_idx % 100 == 0 or frame_idx == total_frames:
                print(f"5.Hafta: {frame_idx} / {total_frames} kare")
    finally:
        cap.release()
        out.release()
    columns = list(df.columns) + [name for name in
        ("team_role", "role", "team_id", "scene_id", "time_seconds") if name not in df.columns]
    pd.DataFrame(enriched, columns=columns).to_csv(output_csv_path, index=False)
    print(f"5. Hafta tamamlandı!\nVideo: {output_video_path}\nCSV: {output_csv_path}")


def enrich_row(row, label, scene_id, fps):
    record = row.to_dict()
    role, team =ROLE_INFO[label]
    record.update(team_role=label, role=role, team_id=team ,scene_id=scene_id,
                  time_seconds=round((int(row["frame"]) - 1) / fps, 6))
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SahaMatch takım ve rol sınıflandırması")
    parser.add_argument("--video", default="data/raw_videos/test_match.mp4")
    parser.add_argument("--tracking-csv", default="data/outputs/tracking_data.csv")
    parser.add_argument("--output-video", default="data/processed_videos/test_match_teams.mp4")
    parser.add_argument("--output-csv", default="data/outputs/tracking_with_teams.csv")
    parser.add_argument("--references", help="İsteğe bağlı frame, track_id,team_role CSV dosyası")
    args = parser.parse_args()
    run_team_assignment_demo(args.video, args.tracking_csv, args.output_video, args.output_csv,reference_csv=args.references)







