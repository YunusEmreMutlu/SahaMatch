import argparse
import json
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def _safe_read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _safe_read_json(path: Path) -> dict:
    if not path.is_file() or path.stat().st_size == 0:
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def analyze_tracking(tracking_df: pd.DataFrame) -> dict:
    if tracking_df.empty:
        return {}

    total_frames = int(tracking_df["frame"].max()) if "frame" in tracking_df.columns else 0
    players = tracking_df[tracking_df["object_type"] == "player"]
    balls = tracking_df[tracking_df["object_type"] == "ball"]

    ball_frames = int(balls["frame"].nunique()) if not balls.empty else 0
    if "interpolated" in balls.columns and not balls.empty:
        interp_mask = balls["interpolated"].astype(str).str.lower().isin({"true", "1"})
        ball_interp = int(interp_mask.sum())
    else:
        ball_interp = 0
    ball_real = max(0, len(balls) - ball_interp)

    valid_player_tracks = players[players["track_id"] >= 0] if "track_id" in players.columns else players
    track_lengths = (
        valid_player_tracks.groupby("track_id").size()
        if not valid_player_tracks.empty and "track_id" in valid_player_tracks.columns
        else pd.Series(dtype=int)
    )

    return {
        "total_frames": total_frames,
        "player_detections": int(len(players)),
        "avg_players_per_frame": round(len(players) / max(1, total_frames), 2),
        "unique_player_track_ids": int(track_lengths.shape[0]),
        "median_track_length_frames": round(float(track_lengths.median()), 1) if not track_lengths.empty else 0.0,
        "mean_track_length_frames": round(float(track_lengths.mean()), 1) if not track_lengths.empty else 0.0,
        "max_track_length_frames": int(track_lengths.max()) if not track_lengths.empty else 0,
        "tracks_ge_25_frames": int((track_lengths >= 25).sum()) if not track_lengths.empty else 0,
        "player_mean_conf": round(float(players["conf"].mean()), 3) if "conf" in players.columns and not players.empty else None,
        "ball_detections": int(len(balls)),
        "ball_frames_covered": ball_frames,
        "ball_coverage_pct": round(100.0 * ball_frames / max(1, total_frames), 2),
        "ball_real_detections": ball_real,
        "ball_interpolated_detections": ball_interp,
        "ball_interpolation_share_pct": round(100.0 * ball_interp / max(1, len(balls)), 2) if len(balls) else 0.0,
        "ball_mean_conf": round(float(balls["conf"].mean()), 3) if "conf" in balls.columns and not balls.empty else None,
    }

def analyze_teams(teams_df: pd.DataFrame) -> dict:
    if teams_df.empty or "team_role" not in teams_df.columns:
        return {}

    non_ball = teams_df[teams_df["team_role"] != "Ball"]
    role_counts = {str(k): int(v) for k, v in non_ball["team_role"].value_counts(dropna=False).items()}
    total_player_rows = int(len(non_ball))
    assigned_rows = int(non_ball["team_role"].isin(["Takım A", "Takım B"]).sum())
    unknown_rows = int((non_ball["team_role"] == "Unknown").sum())

    scene_count = int(teams_df["scene_id"].nunique()) if "scene_id" in teams_df.columns else 1
    unique_scene_tracks = (
        int(non_ball.groupby(["scene_id", "track_id"]).ngroups)
        if {"scene_id", "track_id"}.issubset(non_ball.columns) and not non_ball.empty
        else 0
    )

    return {
        "total_on_pitch_player_rows": total_player_rows,
        "assigned_team_rows": assigned_rows,
        "unknown_rows": unknown_rows,
        "team_assignment_rate_pct": round(100.0 * assigned_rows / max(1, total_player_rows), 2),
        "unknown_rate_pct": round(100.0 * unknown_rows / max(1, total_player_rows), 2),
        "scene_count": scene_count,
        "unique_scene_tracks": unique_scene_tracks,
        "role_distribution": role_counts,
    }


def evaluate_ground_truth(
    teams_df: pd.DataFrame,
    gt_path: Path,
    report_dir: Path,
) -> dict:
    gt_df = _safe_read_csv(gt_path)
    if gt_df.empty or teams_df.empty:
        return {}

    required = {"frame", "track_id", "true_team_role"}
    if not required.issubset(gt_df.columns):
        raise ValueError(f"Ground truth CSV şu sütunları içermeli: {sorted(required)}")

    gt_clean = gt_df.dropna(subset=["true_team_role"]).copy()
    gt_clean["true_team_role"] = gt_clean["true_team_role"].astype(str).str.strip()
    gt_clean = gt_clean[gt_clean["true_team_role"] != ""]
    if gt_clean.empty:
        return {"note": "Ground truth dosyasında doldurulmuş etiket bulunamadı."}

    pred_players = teams_df[teams_df["team_role"] != "Ball"][["frame", "track_id", "team_role"]].copy()
    merged = gt_clean.merge(pred_players, on=["frame", "track_id"], how="inner")
    if merged.empty:
        return {"note": "Ground truth ile tahmin CSV arasında eşleşen (frame, track_id) kaydı yok."}

    y_true = merged["true_team_role"].astype(str).tolist()
    y_pred = merged["team_role"].astype(str).tolist()
    labels = sorted(set(y_true) | set(y_pred))

    acc = accuracy_score(y_true, y_pred)
    prec_macro = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec_macro = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cls_rep = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)

    fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=150)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="Gerçek Etiket (Ground Truth)",
        xlabel="Model Tahmini (SahaMatch)",
        title=f"Takım Sınıflandırma Karışıklık Matrisi (Acc: %{acc*100:.1f})",
    )
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    thresh = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, str(cm[i, j]),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "#0f172a",
                fontweight="bold",
            )
    fig.tight_layout()
    cm_path = report_dir / "confusion_matrix.png"
    fig.savefig(cm_path)
    plt.close(fig)

    ab_pairs = [
        (t, p)
        for t, p in zip(y_true, y_pred)
        if t in ("Takım A", "Takım B") and p in ("Takım A", "Takım B")
    ]
    cross_errors = sum(1 for t, p in ab_pairs if t != p)
    team_vs_team_acc = (
        round(100.0 * (len(ab_pairs) - cross_errors) / len(ab_pairs), 2)
        if ab_pairs
        else None
    )

    return {
        "samples_evaluated": int(len(merged)),
        "accuracy_pct": round(float(acc) * 100.0, 2),
        "precision_macro_pct": round(float(prec_macro) * 100.0, 2),
        "recall_macro_pct": round(float(rec_macro) * 100.0, 2),
        "f1_macro_pct": round(float(f1_macro) * 100.0, 2),
        "f1_weighted_pct": round(float(f1_weighted) * 100.0, 2),
        "team_vs_team_evaluated": int(len(ab_pairs)),
        "team_vs_team_accuracy_pct": team_vs_team_acc,
        "cross_team_errors": int(cross_errors),
        "labels": labels,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_plot": str(cm_path),
        "per_class": {
            lbl: {
                "precision": round(cls_rep[lbl]["precision"] * 100.0, 2),
                "recall": round(cls_rep[lbl]["recall"] * 100.0, 2),
                "f1": round(cls_rep[lbl]["f1-score"] * 100.0, 2),
                "support": int(cls_rep[lbl]["support"]),
            }
            for lbl in labels if lbl in cls_rep
        },
    }


def export_gt_template(teams_df: pd.DataFrame, out_path: Path, sample_size: int = 40) -> int:
    if teams_df.empty:
        return 0
    players = teams_df[teams_df["team_role"] != "Ball"].copy()
    if players.empty:
        return 0

    if "scene_id" in players.columns:
        mid_rows = [
            g.iloc[len(g) // 2]
            for _, g in players.sort_values("frame").groupby(["scene_id", "track_id"], sort=False)
        ]
        candidates = pd.DataFrame(mid_rows).reset_index(drop=True)
    else:
        candidates = players.drop_duplicates(subset=["track_id"])

    n = min(sample_size, len(candidates))
    sampled = candidates.sample(n=n, random_state=42).sort_values(["frame", "track_id"])
    cols = [c for c in ["frame", "time_seconds", "scene_id", "track_id", "team_role"] if c in sampled.columns]
    template = sampled[cols].rename(columns={"team_role": "predicted_team_role"})
    template["true_team_role"] = ""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    template.to_csv(out_path, index=False)
    return len(template)


def analyze_events_and_ratings(
    events_df: pd.DataFrame,
    manifest_df: pd.DataFrame,
    players_df: pd.DataFrame,
    teams_rating_df: pd.DataFrame,
    summary_json: dict,
) -> dict:
    events_summary = {"total_events": int(len(events_df)), "by_type_and_status": {}}
    if not events_df.empty and {"event_type", "status"}.issubset(events_df.columns):
        grouped = events_df.groupby(["event_type", "status"]).size()
        for (ev_t, st), cnt in grouped.items():
            events_summary["by_type_and_status"].setdefault(str(ev_t), {})[str(st)] = int(cnt)
    events_summary["highlight_clips_generated"] = int(len(manifest_df))

    ratings_summary = {}
    if not players_df.empty and "overall_rating" in players_df.columns:
        ratings_summary["players_evaluated"] = int(len(players_df))
        ratings_summary["overall_mean"] = round(float(players_df["overall_rating"].mean()), 2)
        ratings_summary["overall_std"] = round(float(players_df["overall_rating"].std(ddof=0)), 2)
        ratings_summary["overall_min"] = round(float(players_df["overall_rating"].min()), 2)
        ratings_summary["overall_max"] = round(float(players_df["overall_rating"].max()), 2)
        if "rating_basis" in players_df.columns:
            ratings_summary["rating_basis_counts"] = {
                str(k): int(v) for k, v in players_df["rating_basis"].value_counts().items()
            }

    if not teams_rating_df.empty:
        ratings_summary["teams"] = [
            {
                "team_name": str(r.get("team_name", r.get("team_id"))),
                "team_overall": round(float(r["team_overall"]), 2),
                "possession_pct": round(float(r["possession_pct_observed"]), 2),
                "matchmaking_tier": str(r.get("matchmaking_tier", "")),
            }
            for _, r in teams_rating_df.iterrows()
        ]

    if summary_json:
        ratings_summary["possession_coverage_pct"] = summary_json.get("possession_coverage_pct")
        ratings_summary["matchmaking"] = summary_json.get("matchmaking")

    return {"events": events_summary, "ratings": ratings_summary}


def analyze_benchmark(pipeline_report: dict, total_frames: int) -> dict:
    if not pipeline_report or "steps" not in pipeline_report:
        return {}

    total_dur = float(pipeline_report.get("total_duration_s", 0.0))
    steps_out = []
    for s in pipeline_report["steps"]:
        dur = float(s.get("duration_s", 0.0))
        steps_out.append({
            "step_name": s.get("step_name", ""),
            "script": s.get("script", ""),
            "status": s.get("status", ""),
            "duration_s": round(dur, 2),
            "share_pct": round(100.0 * dur / max(1e-6, total_dur), 2),
            "effective_fps": round(total_frames / dur, 2) if total_frames > 0 and dur > 0 else None,
        })

    return {
        "match_slug": pipeline_report.get("match_slug"),
        "success": pipeline_report.get("success"),
        "total_duration_s": round(total_dur, 2),
        "overall_effective_fps": round(total_frames / total_dur, 2) if total_frames > 0 and total_dur > 0 else None,
        "steps": steps_out,
    }


def save_plots(report: dict, report_dir: Path) -> list[str]:
    saved = []

    bench = report.get("benchmark", {})
    if bench and bench.get("steps"):
        steps = [s for s in bench["steps"] if s["duration_s"] > 0]
        if steps:
            names = [s["step_name"].replace("•", "-") for s in steps][::-1]
            durs = [s["duration_s"] for s in steps][::-1]
            colors = [
                "#22c55e" if s["status"] == "ok" else ("#f59e0b" if s["status"] == "skipped" else "#ef4444")
                for s in steps
            ][::-1]

            fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=150)
            bars = ax.barh(names, durs, color=colors, edgecolor="#0f172a", linewidth=0.6)
            for bar, val in zip(bars, durs):
                pct = 100.0 * val / max(1e-6, bench["total_duration_s"])
                ax.text(
                    val + max(durs) * 0.015,
                    bar.get_y() + bar.get_height() / 2,
                    f"{val:.2f}s (%{pct:.1f})",
                    va="center",
                    fontsize=8.5,
                    fontweight="bold",
                )
            ax.set_xlabel("Çalışma Süresi (Saniye)")
            ax.set_title(
                f"SahaMatch Boru Hattı Modül Performansı — Toplam: {bench['total_duration_s']:.2f}s"
            )
            ax.set_xlim(0, max(durs) * 1.24)
            ax.grid(axis="x", linestyle="--", alpha=0.35)
            fig.tight_layout()
            p = report_dir / "benchmark_durations.png"
            fig.savefig(p)
            plt.close(fig)
            saved.append(str(p))

    team_dist = report.get("teams", {}).get("role_distribution", {})
    ev_dist = report.get("events", {}).get("by_type_and_status", {})
    if team_dist or ev_dist:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=150)

        ax1 = axes[0]
        if team_dist:
            labels = list(team_dist.keys())
            vals = list(team_dist.values())
            palette = {"Takım A": "#38bdf8", "Takım B": "#22c55e", "Unknown": "#94a3b8", "Referee": "#facc15"}
            c_list = [palette.get(lbl, "#a855f7") for lbl in labels]
            bars = ax1.bar(labels, vals, color=c_list, edgecolor="#0f172a", linewidth=0.6)
            for b, v in zip(bars, vals):
                ax1.text(
                    b.get_x() + b.get_width() / 2,
                    v + max(vals) * 0.02,
                    str(v),
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    fontweight="bold",
                )
            ax1.set_title("Saha İçi Oyuncu Sınıf Dağılımı")
            ax1.set_ylabel("Tespit Sayısı (Kare × Oyuncu)")
            ax1.set_ylim(0, max(vals) * 1.15)
            ax1.grid(axis="y", linestyle="--", alpha=0.35)
        else:
            ax1.axis("off")

        ax2 = axes[1]
        if ev_dist:
            ev_names = list(ev_dist.keys())
            conf_vals = [ev_dist[e].get("candidate", 0) for e in ev_names]
            unc_vals = [ev_dist[e].get("uncertain", 0) for e in ev_names]
            x = np.arange(len(ev_names))
            ax2.bar(x, conf_vals, label="Onaylı (candidate)", color="#22c55e")
            ax2.bar(x, unc_vals, bottom=conf_vals, label="Belirsiz (uncertain)", color="#f59e0b")
            ax2.set_xticks(x)
            ax2.set_xticklabels(ev_names, rotation=18, ha="right", fontsize=8.5)
            ax2.set_title("Tespit Edilen Maç Olayları (Güven Durumuna Göre)")
            ax2.set_ylabel("Olay Sayısı")
            ax2.legend()
            ax2.grid(axis="y", linestyle="--", alpha=0.35)
        else:
            ax2.text(0.5, 0.5, "Olay kaydı bulunmadı", ha="center", va="center")
            ax2.set_title("Tespit Edilen Maç Olayları")

        fig.tight_layout()
        p = report_dir / "evaluation_summary.png"
        fig.savefig(p)
        plt.close(fig)
        saved.append(str(p))

    return saved


def build_markdown_report(report: dict) -> str:
    lines = [
        "# SahaMatch — 13. Hafta Doğruluk & Performans Değerlendirme Raporu",
        f"- **Tarih:** {report['generated_at']}",
        f"- **Analiz Klasörü:** `{report['outputs_dir']}`",
        "",
    ]

    tr = report.get("tracking", {})
    if tr:
        lines += [
            "## 1. Nesne Tespiti & Takip Kalitesi (`tracker.py`)",
            "| Metrik | Değer |",
            "| :--- | ---: |",
            f"| Toplam Kare | {tr['total_frames']} |",
            f"| Toplam Oyuncu Tespiti | {tr['player_detections']} (ort. {tr['avg_players_per_frame']} oyuncu/kare) |",
            f"| Tekil Oyuncu Track ID | {tr['unique_player_track_ids']} (≥25 kare: {tr['tracks_ge_25_frames']}) |",
            f"| Medyan / Maks. Takip Süresi (Kare) | {tr['median_track_length_frames']} / {tr['max_track_length_frames']} |",
            f"| Ortalama Oyuncu Güven Skoru | {tr['player_mean_conf']} |",
            f"| Top Tespit Kapsaması | %{tr['ball_coverage_pct']} ({tr['ball_frames_covered']}/{tr['total_frames']} kare) |",
            f"| Top Gerçek / İnterpolasyon | {tr['ball_real_detections']} / {tr['ball_interpolated_detections']} (%{tr['ball_interpolation_share_pct']} interpolasyon) |",
            "",
        ]

    tm = report.get("teams", {})
    if tm:
        lines += [
            "## 2. Takım Sınıflandırma Dağılımı (`team_classifier.py`)",
            "| Metrik | Değer |",
            "| :--- | ---: |",
            f"| Saha İçi Oyuncu Kaydı | {tm['total_on_pitch_player_rows']} |",
            f"| Takım Atama Oranı (Takım A + B) | %{tm['team_assignment_rate_pct']} ({tm['assigned_team_rows']} kayıt) |",
            f"| Belirsiz (`Unknown`) Oranı | %{tm['unknown_rate_pct']} ({tm['unknown_rows']} kayıt) |",
            f"| Tespit Edilen Sahne Sayısı | {tm['scene_count']} |",
            "",
        ]

    gt = report.get("ground_truth", {})
    if gt and "accuracy_pct" in gt:
        lines += [
            "## 3. Etiketli Doğruluk Analizi (Ground Truth)",
            "| Metrik | Skor (%) |",
            "| :--- | ---: |",
            f"| Değerlendirilen Örnek | {gt['samples_evaluated']} |",
            f"| Doğruluk (Accuracy) | %{gt['accuracy_pct']} |",
            f"| Macro Precision | %{gt['precision_macro_pct']} |",
            f"| Macro Recall | %{gt['recall_macro_pct']} |",
            f"| Macro F1-Skoru | %{gt['f1_macro_pct']} |",
            f"| Weighted F1-Skoru | %{gt['f1_weighted_pct']} |",
        ]
        if gt.get("team_vs_team_accuracy_pct") is not None:
            lines += [
                f"| Takım A vs B Ayrım Doğruluğu ({gt['team_vs_team_evaluated']} örnek) | %{gt['team_vs_team_accuracy_pct']} |",
                f"| Çapraz Takım Hatası (A ↔ B) | {gt['cross_team_errors']} |",
            ]
        lines.append("")

    ev = report.get("events", {})
    rt = report.get("ratings", {})
    if ev or rt:
        lines += ["## 4. Olay Tespiti & Overall Puanlama Özeti"]
        if ev:
            lines.append(
                f"- **Toplam Olay:** {ev.get('total_events', 0)} | "
                f"**Özet Klip:** {ev.get('highlight_clips_generated', 0)}"
            )
            for ev_t, st_map in ev.get("by_type_and_status", {}).items():
                lines.append(f"  - `{ev_t}`: {st_map}")
        if rt.get("players_evaluated"):
            lines.append(
                f"- **Değerlendirilen Oyuncu:** {rt['players_evaluated']} | "
                f"**Overall Ort. ± Std:** {rt['overall_mean']} ± {rt['overall_std']} "
                f"(Min: {rt['overall_min']} / Maks: {rt['overall_max']})"
            )
        for t in rt.get("teams", []):
            lines.append(
                f"- **{t['team_name']}:** Overall `{t['team_overall']}` | "
                f"Topa Sahip Olma `%{t['possession_pct']}` | Seviye `{t['matchmaking_tier']}`"
            )
        lines.append("")

    bench = report.get("benchmark", {})
    if bench and bench.get("steps"):
        lines += [
            "## 5. Boru Hattı Performans & Darboğaz Analizi",
            f"- **Toplam Süre:** {bench['total_duration_s']} sn | **Genel Etkin Hız:** {bench['overall_effective_fps']} FPS",
            "",
            "| Adım | Durum | Süre (sn) | Pay (%) | Etkin FPS |",
            "| :--- | :---: | ---: | ---: | ---: |",
        ]
        for s in bench["steps"]:
            fps_str = f"{s['effective_fps']}" if s["effective_fps"] is not None else "-"
            lines.append(
                f"| {s['step_name']} | {s['status']} | {s['duration_s']} | %{s['share_pct']} | {fps_str} |"
            )
        lines.append("")

    return "\n".join(lines)

def main():
    parser = argparse.ArgumentParser(description="SahaMatch 13. Hafta Doğruluk & Benchmark Değerlendirme Aracı")
    parser.add_argument("--outputs-dir", default="data/outputs", help="Analiz çıktılarının bulunduğu klasör")
    parser.add_argument("--pipeline-report", default=None, help="Opsiyonel pipeline_report.json yolu")
    parser.add_argument("--ground-truth-csv", default=None, help="Opsiyonel elle etiketli takım doğrulama CSV yolu")
    parser.add_argument("--report-dir", default="data/evaluation", help="Rapor ve grafiklerin yazılacağı klasör")
    parser.add_argument(
        "--export-gt-template",
        type=int,
        default=0,
        help="Elle etiketleme için belirtilen sayıda örnek içeren şablon CSV oluştur (örn: 40)",
    )
    args = parser.parse_args()

    out_dir = Path(args.outputs_dir)
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    tracking_df = _safe_read_csv(out_dir / "tracking_data.csv")
    teams_df = _safe_read_csv(out_dir / "tracking_with_teams.csv")
    events_df = _safe_read_csv(out_dir / "match_event_log.csv")
    manifest_df = _safe_read_csv(out_dir / "highlights_manifest.csv")
    players_df = _safe_read_csv(out_dir / "player_ratings.csv")
    teams_rating_df = _safe_read_csv(out_dir / "team_ratings.csv")
    summary_json = _safe_read_json(out_dir / "match_summary.json")

    if args.export_gt_template > 0:
        tpl_path = report_dir / "team_ground_truth_template.csv"
        cnt = export_gt_template(teams_df, tpl_path, sample_size=args.export_gt_template)
        print(f"Ground truth şablonu oluşturuldu ({cnt} örnek): {tpl_path}")

    pipe_path = Path(args.pipeline_report) if args.pipeline_report else (out_dir / "pipeline_report.json")
    pipeline_report = _safe_read_json(pipe_path)

    tracking_stats = analyze_tracking(tracking_df)
    team_stats = analyze_teams(teams_df)
    ev_rt = analyze_events_and_ratings(events_df, manifest_df, players_df, teams_rating_df, summary_json)
    bench_stats = analyze_benchmark(pipeline_report, tracking_stats.get("total_frames", 0))

    gt_stats = {}
    if args.ground_truth_csv:
        gt_stats = evaluate_ground_truth(teams_df, Path(args.ground_truth_csv), report_dir)

    full_report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "outputs_dir": str(out_dir),
        "tracking": tracking_stats,
        "teams": team_stats,
        "ground_truth": gt_stats,
        "events": ev_rt["events"],
        "ratings": ev_rt["ratings"],
        "benchmark": bench_stats,
    }

    plots = save_plots(full_report, report_dir)
    full_report["plots"] = plots

    json_out = report_dir / "evaluation_report.json"
    md_out = report_dir / "evaluation_report.md"
    with open(json_out, "w", encoding="utf-8") as jf:
        json.dump(full_report, jf, ensure_ascii=False, indent=2)

    md_text = build_markdown_report(full_report)
    with open(md_out, "w", encoding="utf-8") as mf:
        mf.write(md_text)

    print(md_text)
    print(f"\nKaydedildi:\n- {json_out}\n- {md_out}")
    for p in plots:
        print(f"- {p}")


if __name__ == "__main__":
    main()