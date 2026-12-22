import argparse
from pathlib import Path

import cv2
import pandas as pd

KEY_MAP = {
    ord("a"): "Takım A",
    ord("A"): "Takım A",
    ord("b"): "Takım B",
    ord("B"): "Takım B",
    ord("u"): "Unknown",
    ord("U"): "Unknown",
    ord("r"): "Referee",
    ord("R"): "Referee",
    ord("k"): "Kaleci A",
    ord("K"): "Kaleci A",
    ord("l"): "Kaleci B",
    ord("L"): "Kaleci B",
}


def main():
    parser = argparse.ArgumentParser(description="SahaMatch Hızlı Ground-Truth Etiketleme Aracı")
    parser.add_argument("--video", default="data/raw_videos/test_match.mp4")
    parser.add_argument("--tracking-csv", default="data/outputs/tracking_with_teams.csv")
    parser.add_argument("--template-csv", default="data/evaluation/full_match/team_ground_truth_template.csv")
    parser.add_argument("--output-csv", default="data/evaluation/full_match/team_ground_truth_labeled.csv")
    args = parser.parse_args()

    tpl_path = Path(args.template_csv)
    out_path = Path(args.output_csv)
    src_csv = out_path if out_path.is_file() else tpl_path

    gt_df = pd.read_csv(src_csv)
    if "true_team_role" not in gt_df.columns:
        gt_df["true_team_role"] = ""
    gt_df["true_team_role"] = gt_df["true_team_role"].fillna("").astype(str)

    track_df = pd.read_csv(args.tracking_csv)
    players_df = track_df[track_df["team_role"] != "Ball"].copy()
    box_lookup = {}
    for _, r in players_df.iterrows():
        box_lookup[(int(r["frame"]), int(r["track_id"]))] = (
            int(r["x1"]), int(r["y1"]), int(r["x2"]), int(r["y2"])
        )

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"Video açılamadı: {args.video}")

    win_name = "SahaMatch Ground Truth Etiketleme"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, 1200, 720)

    idx = 0
    total = len(gt_df)
    while 0 <= idx < total:
        row = gt_df.iloc[idx]
        frame_no = int(row["frame"])
        track_id = int(row["track_id"])
        cur_lbl = str(row.get("true_team_role", "")).strip()

        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_no - 1))
        ret, frame = cap.read()
        if not ret:
            idx += 1
            continue

        vis = frame.copy()
        h, w = vis.shape[:2]
        box = box_lookup.get((frame_no, track_id))
        if box:
            x1, y1, x2, y2 = box
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 255), 3)
            cv2.putText(
                vis,
                f"ID:{track_id}",
                (x1, max(24, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
            )
            pad = 25
            cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
            cx2, cy2 = min(w, x2 + pad), min(h, y2 + pad)
            crop = frame[cy1:cy2, cx1:cx2]
            if crop.size > 0:
                zoom = cv2.resize(crop, (220, 280), interpolation=cv2.INTER_CUBIC)
                vis[70:350, w - 240:w - 20] = zoom
                cv2.rectangle(vis, (w - 240, 70), (w - 20, 350), (0, 255, 255), 2)

        cv2.rectangle(vis, (0, 0), (w, 58), (15, 23, 42), -1)
        info = (
            f"[{idx + 1}/{total}] Kare:{frame_no} | ID:{track_id} | "
            f"Mevcut Etiket: {cur_lbl or '-'}  (Model tahmini gizli)"
        )
        keys_txt = "Tuslar: [A] Takim A | [B] Takim B | [U] Unknown | [R] Hakem | [Backspace] Geri | [S] Atla | [Q] Kaydet & Cik"
        cv2.putText(vis, info, (16, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (248, 250, 252), 2)
        cv2.putText(vis, keys_txt, (16, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (148, 163, 184), 1)

        cv2.imshow(win_name, vis)
        key = cv2.waitKey(0) & 0xFF

        if key in (ord("q"), ord("Q"), 27):
            break
        elif key in (8, ord("p"), ord("P")):
            idx = max(0, idx - 1)
        elif key in (ord("s"), ord("S"), 32):
            idx += 1
        elif key in KEY_MAP:
            gt_df.at[idx, "true_team_role"] = KEY_MAP[key]
            gt_df.to_csv(out_path, index=False)
            idx += 1

    cap.release()
    cv2.destroyAllWindows()
    gt_df.to_csv(out_path, index=False)
    labeled_count = int((gt_df["true_team_role"].str.strip() != "").sum())
    print(f"Kaydedildi: {out_path} ({labeled_count}/{total} örnek etiketlendi)")


if __name__ == "__main__":
    main()