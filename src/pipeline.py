import argparse
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REQUIRED_AI_PACKAGES = ("cv2", "ultralytics", "sklearn")


@dataclass
class StepResult:
    step_name: str
    script: str
    status: str  # "ok", "skipped", "failed"
    duration_s: float
    message: str = ""


def check_pipeline_environment() -> tuple[bool, list[str]]:
    """Yerel AI analiz boru hattı için gerekli paketlerin kurulu olup olmadığını kontrol eder."""
    missing = [pkg for pkg in REQUIRED_AI_PACKAGES if importlib.util.find_spec(pkg) is None]
    return (len(missing) == 0), missing


def slugify_match_name(name: str) -> str:
    tr_map = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")
    cleaned = name.translate(tr_map).lower()
    cleaned = re.sub(r"[^a-z0-9]+", "_", cleaned).strip("_")
    return cleaned or f"mac_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def discover_matches(
    default_outputs: str = "data/outputs",
    default_videos: str = "data/processed_videos",
    matches_root: str = "data/matches",
) -> dict[str, dict[str, str]]:
    """Varsayılan demo maç ile data/matches altındaki analiz edilmiş maçları listeler."""
    found: dict[str, dict[str, str]] = {
        "Varsayılan Demo Maç": {
            "outputs_dir": default_outputs,
            "videos_dir": default_videos,
        }
    }
    root = PROJECT_ROOT / matches_root
    if root.is_dir():
        for match_dir in sorted(root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if not match_dir.is_dir():
                continue
            out_dir = match_dir / "outputs"
            vid_dir = match_dir / "processed_videos"
            if (out_dir / "player_ratings.csv").is_file() or (out_dir / "match_summary.json").is_file():
                label = f"Maç: {match_dir.name}"
                found[label] = {
                    "outputs_dir": str(out_dir.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                    "videos_dir": str(vid_dir.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                }
    return found

def _validate_homography_for_video(calib_path: Path, video_path: Path) -> tuple[bool, str]:
    """Homografi JSON dosyasının girdi videosunun kare sayısı ve çözünürlüğüyle uyumlu olup olmadığını doğrular."""
    if not calib_path.is_file():
        return False, "Kalibrasyon dosyası bulunamadı."
    try:
        with open(calib_path, "r", encoding="utf-8") as f:
            calib = json.load(f)
    except Exception as exc:
        return False, f"Homografi JSON okunamadı: {exc}"

    ref_frame = calib.get("reference_frame")
    try:
        import cv2  # Lazy import: bulut demo modunda OpenCV olmadan çalışmayı bozmaz
    except Exception:
        return True, ""

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return False, "Video özellikleri homografi doğrulaması için okunamadı."
    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()

    if isinstance(ref_frame, (int, float)) and total_frames > 0:
        ref_int = int(ref_frame)
        if ref_int < 1 or ref_int > total_frames:
            return (
                False,
                f"Homografi referans karesi ({ref_int}) video uzunluğunu ({total_frames} kare) aştığı için 2D saha analizi güvenli şekilde atlandı.",
            )

    calib_w = calib.get("frame_width") or calib.get("width")
    calib_h = calib.get("frame_height") or calib.get("height")
    if calib_w and calib_h and width > 0 and height > 0:
        if int(calib_w) != width or int(calib_h) != height:
            return (
                False,
                f"Homografi çözünürlüğü ({int(calib_w)}x{int(calib_h)}) video çözünürlüğüyle ({width}x{height}) uyuşmadığı için 2D saha analizi atlandı.",
            )

    return True, ""

def _find_ffmpeg() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _transcode_for_web(src_video: Path, dst_video: Path) -> bool:
    """Tarayıcı uyumlu, hafif H.264 (720p) web kopyası üretir."""
    if not src_video.is_file():
        return False
    ffmpeg_exe = _find_ffmpeg()
    if not ffmpeg_exe:
        return False
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(src_video),
        "-vf",
        "scale=-2:720",
        "-c:v",
        "libx264",
        "-crf",
        "28",
        "-preset",
        "fast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-an",
        str(dst_video),
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return res.returncode == 0 and dst_video.is_file()


def _run_script(script_rel: str, args: list[str]) -> tuple[bool, float, str]:
    """Bir analiz betiğini mevcut Python (.venv) ortamında alt süreç olarak çalıştırır."""
    script_path = PROJECT_ROOT / script_rel
    if not script_path.is_file():
        return False, 0.0, f"Betik bulunamadı: {script_rel}"

    env = os.environ.copy()
    prev_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{PROJECT_ROOT}{os.pathsep}{prev_pp}" if prev_pp else str(PROJECT_ROOT)
    env["PYTHONIOENCODING"] = "utf-8"

    cmd = [sys.executable, str(script_path), *args]
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    elapsed = round(time.perf_counter() - t0, 2)

    if proc.returncode == 0:
        return True, elapsed, "Tamamlandı"

    err_tail = (proc.stderr or proc.stdout or "Bilinmeyen hata").strip().splitlines()
    short_err = " | ".join(err_tail[-4:]) if err_tail else f"Çıkış kodu: {proc.returncode}"
    return False, elapsed, short_err

def run_match_pipeline(
    video_path: str,
    match_name: str | None = None,
    run_pitch_analytics: bool = False,
    calib_source: str | None = None,
    min_shot_speed: float = 4.2,
    min_rating_frames: int = 25,
    progress_callback: Callable[[int, int, str, str, str], None] | None = None,
) -> dict:
    """
    Ham bir maç videosunu uçtan uca tüm SahaMatch modüllerinden geçirir.
    Çıktıları data/matches/<match_slug>/ altında izole şekilde saklar.
    """
    src_video = Path(video_path)
    if not src_video.is_absolute():
        src_video = PROJECT_ROOT / src_video
    if not src_video.is_file():
        raise FileNotFoundError(f"Girdi videosu bulunamadı: {src_video}")

    slug = slugify_match_name(match_name or src_video.stem)
    match_dir = PROJECT_ROOT / "data" / "matches" / slug
    out_dir = match_dir / "outputs"
    vid_dir = match_dir / "processed_videos"
    clips_dir = vid_dir / "highlights"
    out_dir.mkdir(parents=True, exist_ok=True)
    vid_dir.mkdir(parents=True, exist_ok=True)
    clips_dir.mkdir(parents=True, exist_ok=True)

    calib_path = out_dir / "homography.json"
    calib_skip_reason = "Kalibrasyon seçilmediği için atlandı (isteğe bağlı)."
    if calib_source:
        calib_src_p = Path(calib_source)
        if not calib_src_p.is_absolute():
            calib_src_p = PROJECT_ROOT / calib_src_p
        if calib_src_p.is_file():
            shutil.copy2(calib_src_p, calib_path)
    elif not run_pitch_analytics and calib_path.is_file():
        calib_path.unlink()

    if calib_path.is_file():
        calib_ok, calib_err = _validate_homography_for_video(calib_path, src_video)
        if not calib_ok:
            calib_path.unlink()
            run_pitch_analytics = False
            calib_skip_reason = calib_err

    # Standart çıktı dosya yolları (app.py ile birebir uyumlu)
    tracked_video = vid_dir / "test_match_tracked.mp4"
    tracking_csv = out_dir / "tracking_data.csv"

    teams_video = vid_dir / "test_match_teams.mp4"
    teams_csv = out_dir / "tracking_with_teams.csv"

    analytics_video = vid_dir / "test_match_analytics.mp4"
    analytics_web_video = vid_dir / "test_match_analytics_web.mp4"
    poss_csv = out_dir / "analytics_possesion.csv"

    radar_video = vid_dir / "test_match_radar.mp4"
    radar_web_video = vid_dir / "test_match_radar_web.mp4"
    stats_csv = out_dir / "analytics_player_stats.csv"

    events_csv = out_dir / "analytics_events.csv"
    sprints_csv = out_dir / "analytics_sprints.csv"
    heatmap_png = out_dir / "analytics_heatmap.png"

    shots_csv = out_dir / "analytics_shots_goals.csv"
    unified_event_log = out_dir / "match_event_log.csv"

    highlights_reel = vid_dir / "match_highlights.mp4"
    manifest_csv = out_dir / "highlights_manifest.csv"

    players_csv = out_dir / "player_ratings.csv"
    teams_rating_csv = out_dir / "team_ratings.csv"
    summary_json = out_dir / "match_summary.json"

    steps_plan = [
        (
            "1/8 • Nesne Tespiti & ByteTrack Takibi",
            "src/tracking/tracker.py",
            [
                "--video", str(src_video),
                "--output-video", str(tracked_video),
                "--output-csv", str(tracking_csv),
            ],
            True,
        ),
        (
            "2/8 • Takım Ayrımı (K-Means)",
            "src/team_assigner/team_classifier.py",
            [
                "--video", str(src_video),
                "--tracking-csv", str(tracking_csv),
                "--output-video", str(teams_video),
                "--output-csv", str(teams_csv),
            ],
            True,
        ),
        (
            "3/8 • Topa Sahip Olma & Ana Analiz Videosu",
            "src/analytics/possesion_analyzer.py",
            [
                "--video", str(teams_video),
                "--input-csv", str(teams_csv),
                "--output-video", str(analytics_video),
                "--output-csv", str(poss_csv),
            ],
            True,
        ),
        (
            "4/8 • Saha Kalibrasyonu, Hız & 2D Radar",
            "src/analytics/pitch_analytics.py",
            [
                "--video", str(analytics_video),
                "--input-csv", str(teams_csv),
                "--output-video", str(radar_video),
                "--output-stats-csv", str(stats_csv),
                "--calib-path", str(calib_path),
            ],
            False,
        ),
        (
            "5/8 • Pas, Top Kaybı, Sprint & Isı Haritası",
            "src/analytics/tactical_analyzer.py",
            [
                "--video", str(analytics_video),
                "--poss-csv", str(poss_csv),
                "--track-csv", str(teams_csv),
                "--stats-csv", str(stats_csv),
                "--calib-path", str(calib_path),
                "--output-events-csv", str(events_csv),
                "--output-sprints-csv", str(sprints_csv),
                "--output-heatmap", str(heatmap_png),
            ],
            False,
        ),
        (
            "6/8 • Şut & Gol Tespiti + Birleşik Olay Günlüğü",
            "src/analytics/shot_goal_detector.py",
            [
                "--video", str(analytics_video),
                "--track-csv", str(teams_csv),
                "--poss-csv", str(poss_csv),
                "--pass-events-csv", str(events_csv),
                "--output-shots-csv", str(shots_csv),
                "--output-unified-csv", str(unified_event_log),
                "--min-shot-speed", str(min_shot_speed),
            ],
            False,
        ),
        (
            "7/8 • Otomatik Özet Klip Üretimi",
            "src/analytics/highlight_generator.py",
            [
                "--video", str(analytics_video),
                "--event-log", str(unified_event_log),
                "--output-reel", str(highlights_reel),
                "--clips-dir", str(clips_dir),
                "--manifest-csv", str(manifest_csv),
            ],
            False,
        ),
        (
            "8/8 • Oyuncu & Takım Overall Puanlama Motoru",
            "src/analytics/rating_engine.py",
            [
                "--track-csv", str(teams_csv),
                "--poss-csv", str(poss_csv),
                "--event-log", str(unified_event_log),
                "--stats-csv", str(stats_csv),
                "--output-players-csv", str(players_csv),
                "--output-teams-csv", str(teams_rating_csv),
                "--output-summary-json", str(summary_json),
                "--min-frames", str(min_rating_frames),
            ],
            True,
        ),
    ]

    total_steps = len(steps_plan) + 1
    results: list[StepResult] = []
    aborted = False
    t_all = time.perf_counter()

    for idx, (title, script_rel, script_args, is_critical) in enumerate(steps_plan, start=1):
        if script_rel.endswith("pitch_analytics.py") and not run_pitch_analytics and not calib_path.is_file():
            step_res = StepResult(
                step_name=title,
                script=script_rel,
                status="skipped",
                duration_s=0.0,
                message=calib_skip_reason,
            )
            results.append(step_res)
            if progress_callback:
                progress_callback(idx, total_steps, title, "skipped", step_res.message)
            continue

        if progress_callback:
            progress_callback(idx, total_steps, title, "running", "İşleniyor...")

        ok, elapsed, msg = _run_script(script_rel, script_args)
        step_res = StepResult(
            step_name=title,
            script=script_rel,
            status="ok" if ok else "failed",
            duration_s=elapsed,
            message=msg,
        )
        results.append(step_res)

        if progress_callback:
            progress_callback(idx, total_steps, title, step_res.status, msg)

        if not ok and is_critical:
            aborted = True
            break

    if not aborted:
        web_title = "Web Oynatıcı Optimizasyonu (H.264)"
        if progress_callback:
            progress_callback(total_steps, total_steps, web_title, "running",
                              "Videolar tarayıcı formatına çevriliyor...")
        t_web = time.perf_counter()
        ok_main = _transcode_for_web(analytics_video, analytics_web_video)
        if radar_video.is_file():
            _transcode_for_web(radar_video, radar_web_video)
        web_elapsed = round(time.perf_counter() - t_web, 2)
        web_msg = "Web videoları hazır." if ok_main else "FFmpeg atlandı, orijinal MP4 kullanılacak."
        results.append(
            StepResult(
                step_name=web_title,
                script="ffmpeg",
                status="ok" if ok_main else "skipped",
                duration_s=web_elapsed,
                message=web_msg,
            )
        )
        if progress_callback:
            progress_callback(total_steps, total_steps, web_title, "ok" if ok_main else "skipped", web_msg)

    report = {
        "match_slug": slug,
        "source_video": str(src_video),
        "outputs_dir": str(out_dir.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "videos_dir": str(vid_dir.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "success": not aborted,
        "total_duration_s": round(time.perf_counter() - t_all, 2),
        "completed_at": datetime.now().isoformat(timespec="seconds"),
        "steps": [asdict(r) for r in results],
    }
    with open(out_dir / "pipeline_report.json", "w", encoding="utf-8") as rf:
        json.dump(report, rf, ensure_ascii=False, indent=2)

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SahaMatch Uçtan Uca Maç Analiz Boru Hattı")
    parser.add_argument("--video", required=True, help="Ham maç videosu yolu (.mp4, .mov, .avi)")
    parser.add_argument("--match-name", default=None, help="Maç klasör adı (opsiyonel)")
    parser.add_argument("--run-pitch-analytics", action="store_true",
                        help="Saha kalibrasyonu ve 2D radar adımını çalıştır")
    parser.add_argument("--calib-source", default=None, help="Mevcut bir homography.json dosyası yolu (opsiyonel)")
    parser.add_argument("--min-shot-speed", type=float, default=4.2)
    parser.add_argument("--min-rating-frames", type=int, default=25)
    args = parser.parse_args()


    def _cli_cb(i: int, n: int, title: str, status: str, msg: str):
        print(f"[{i}/{n}] {title} -> {status.upper()}: {msg}")


    res = run_match_pipeline(
        video_path=args.video,
        match_name=args.match_name,
        run_pitch_analytics=args.run_pitch_analytics,
        calib_source=args.calib_source,
        min_shot_speed=args.min_shot_speed,
        min_rating_frames=args.min_rating_frames,
        progress_callback=_cli_cb,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))