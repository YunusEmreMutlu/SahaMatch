import json
import os
import shutil
import subprocess
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import hmac

from src.pipeline import (
    check_pipeline_environment,
    discover_matches,
    run_match_pipeline,
)

from src.jersey_designer.designer import (
    COLLAR_STYLES,
    PATTERNS,
    PRESET_KITS,
    JerseyConfig,
    image_to_png_bytes,
    render_kit_preview,
)


# Sayfa yapılandırması ve Özet stili

st.set_page_config(
    page_title="SahaMatch | AI Futbol Analitik Platformu",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.main-banner {
    background: linear-gradient(135deg, #0f172a 0%, #14532d 100%);
    padding: 1.4rem 1.8rem;
    border-radius: 14px;
    border: 1px solid rgba(255, 255, 255, 0.12);
    margin-bottom: 1.2rem;
}
.main-banner h1 {
    margin: 0;
    color: #f8fafc;
    font-size: 2rem;
    letter-spacing: 0.4px;
}
.main-banner p {
    margin: 0.35rem 0 0 0;
    color: #cbd5e1;
    font-size: 0.96rem;
}
.fifa-card {
    background: linear-gradient(160deg, #1e293b 0%, #0f172a 65%, #14532d 100%);
    border: 2px solid #eab308;
    border-radius: 16px;
    padding: 1rem 1.1rem;
    color: #f8fafc;
    box-shadow: 0 8px 20px rgba(0, 0, 0, 0.35);
    margin-bottom: 1rem;
}
.fifa-card.team-a {
    border-color: #38bdf8;
    background: linear-gradient(160deg, #0f172a 0%, #172554 70%, #0c4a6e 100%);
}
.fifa-card.team-b {
    border-color: #22c55e;
    background: linear-gradient(160deg, #0f172a 0%, #14532d 70% ,#064e3b 100%);
}
.fifa-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1px solid rgba(255, 255, 255, 0.14);
    padding-bottom: 0.55rem;
    margin-bottom: 0.65rem;
}
.fifa-ovr {
    font-size: 2.35rem;
    font-weight: 800;
    line-height: 1;
    color: #facc15;
}
.fifa-meta {
    text-align: right;
    font-size: 0.82rem;
    color: #cbd5e1;
}
.fifa-title {
    font-size: 1.02rem;
    font-weight: 700;
    color: #ffffff;
}
.fifa-grid {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 0.32rem 0.9rem;
    font-size: 0.85rem;
    margin-top: 0.45rem;
}
.fifa-stat {
    display: flex;
    justify-content: space-between;
    border-bottom: 1px dashed rgba(255, 255, 255, 0.1);
    padding-bottom: 2px;
}
.fifa-badge {
    display: inline-block;
    margin-top: 0.65rem;
    padding: 0.18rem 0.55rem;
    border-radius: 999px;
    font-size: 0.74rem;
    background: rgba(255, 255, 255, 0.12);
    color: #e2e8f0;
}
.tier-pill {
    display: inline-block;
    padding: 0.2rem 0.7rem;
    border-radius: 999px;
    font-weight: 700;
    font-size: 0.85rem;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

def get_app_password() -> str | None:
    """Streamlit Secrets içinde APP_PASSWORD tanımlıysa döndürür; yerelde yoksa None döner."""
    try:
        pw = st.secrets.get("APP_PASSWORD")
        return str(pw) if pw else None
    except Exception:
        return None


def enforce_password_gate() -> bool:
    """
    Şifre tanımlıysa giriş ekranı gösterir ve doğrulanmadan içeriği açmaz.
    Dönüş: True -> Bulut/Demo modu (şifre aktif), False -> Yerel geliştirme modu.
    """
    expected_pw = get_app_password()
    if not expected_pw:
        return False

    if st.session_state.get("authenticated", False):
        return True

    _, col_mid, _ = st.columns([1, 1.4, 1])
    with col_mid:
        st.markdown(
            """
            <div class="main-banner" style="text-align:center; margin-top:3rem;">
                <h1>🔒 SahaMatch</h1>
                <p>Bu demo arayüzü yalnızca davetli erişime açıktır.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.form("login_form"):
            entered_pw = st.text_input(
                "Erişim Şifresi",
                type="password",
                placeholder="Size iletilen şifreyi girin...",
            )
            submitted = st.form_submit_button("Giriş Yap", use_container_width=True)
            if submitted:
                if hmac.compare_digest(entered_pw, expected_pw):
                    st.session_state["authenticated"] = True
                    st.rerun()
                else:
                    st.error("Şifre hatalı. Lütfen tekrar deneyin.")
    st.stop()


IS_DEMO_MODE = enforce_password_gate()

EVENT_LABELS_TR = {
    "PassCandidate": "Pas Adayı",
    "TurnoverCandidate": "Top Kaybı Adayı",
    "ShotCandidate": "Şut Adayı",
    "GoalCandidate": "Gol Adayı",
}

STATUS_LABELS_TR = {
    "candidate": "Onaylı",
    "uncertain": "Belirsiz"
}

# Veri yükleme ve yardımcı fonksiyonlar

@st.cache_data(show_spinner=False)
def load_csv(path_str: str) -> pd.DataFrame:
    path = Path(path_str)
    if not path.is_file() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()

@st.cache_data(show_spinner=False)
def load_json(path_str: str) -> dict:
    path = Path(path_str)
    if not path.is_file():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def format_mmss(seconds: float) -> str:
    total = max(0, int(round(float(seconds))))
    return f"{total // 60:02d}:{total % 60:02d}"

def find_ffmpeg_executable() -> str | None:
    """Sistem PATH'inde veya imageio-ffmpeg paketinde ffmpeg yürütücüsünü arar."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg #type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None

def get_browser_playable_video(video_path: str) -> tuple[str | None, bool]:
    """OpenCV'nin mp4v çıktısını tarayıcı uyumlu H.264 formatına dönüştürür ve önbelleğe alır. ffmpeg yoksa orijinal dosyayı döndürür."""
    src = Path(video_path)
    if not src.is_file():
        return None, False
    if src.stem.endswith("_web"):
        return str(src), True

    web_dir = src.parent / "_web_cache"
    web_path = web_dir / f"{src.stem}_h264.mp4"

    if web_path.is_file() and web_path.stat().st_mtime >= src.stat().st_mtime:
        return str(web_path), True

    ffmpeg_exe = find_ffmpeg_executable()
    if not ffmpeg_exe:
        return str(src), False

    web_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(src),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-an",
        str(web_path),
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return str(web_path), True
    except Exception:
        return str(src), False


def render_video_player(video_path: str, caption: str):
    if not video_path or not Path(video_path).is_file():
        st.warning(f"Video dosyası bulunamadı: '{video_path}'")
        return

    with st.spinner("Video oynatıcı hazırlanıyor..."):
        playable_path, is_h264 = get_browser_playable_video(video_path)

    if playable_path and Path(playable_path).is_file():
        st.video(playable_path)
        if not is_h264:
            st.caption(
                f"{caption} - Tarayıcıda siyah ekran görürsen terminalde 'pip install imageio-ffmpeg' kurup sayfayı yenileyebilirsin"
            )
        else:
            st.caption(caption)

        with open(video_path, "rb") as vf:
            st.download_button(
                label=f"Videoyu İndir ({Path(video_path).name})",
                data=vf.read(),
                file_name=Path(video_path).name,
                mime="video/mp4",
                key=f"dl_{video_path}",
            )

def render_player_card(row: pd.Series):
    team_cls = "team-a" if str(row["team_id"]) == "A" else "team-b"
    card_html = f"""
    <div class="fifa-card {team_cls}">
        <div class="fifa-top">
            <div class="fifa-ovr">{row['overall_rating']:.1f}</div>
            <div class="fifa-meta">
                <div class="fifa-title">Takım {row['team_id']} | ID #{int(row['track_id'])}</div>
                <div>Sahne {int(row['scene_id'])} • {row['active_seconds']:.1f} sn</div>
            </div>
        </div>
        <div class="fifa-grid">
            <div class="fifa-stat"><span>PAS</span><strong>{row['passing_score']:.0f}</strong></div>
            <div class="fifa-stat"><span>ŞUT</span><strong>{row['shooting_score']:.0f}</strong></div>
            <div class="fifa-stat"><span>GOL</span><strong>{row['goal_score']:.0f}</strong></div>
            <div class="fifa-stat"><span>TOP</span><strong>{row['possession_score']:.0f}</strong></div>
            <div class="fifa-stat"><span>AKT</span><strong>{row['activity_score']:.0f}</strong></div>
            <div class="fifa-stat"><span>KNT</span><strong>{row['possession_seconds']:.2f}s</strong></div>
        </div>
        <div class="fifa-badge">{row['rating_basis']}</div>
    </div>
    """
    st.markdown(card_html, unsafe_allow_html=True)

# Yan Menü - Veri yolları ve Video Yükleme

with st.sidebar:
    st.markdown("## ⚽ SahaMatch Paneli")
    st.caption("Yapay Zeka Destekli Futbol Analizi & Overall Motoru")

    st.divider()
    st.subheader("📂 Analiz Edilen Maç")
    match_options = discover_matches()
    match_labels = list(match_options.keys())
    pending_match = st.session_state.pop("pending_match_label", None)
    if pending_match and pending_match in match_labels:
        st.session_state["active_match_label"] = pending_match
    elif st.session_state.get("active_match_label") not in match_labels:
        st.session_state["active_match_label"] = match_labels[0]

    selected_match = st.selectbox(
        "Görüntülenecek Maç",
        options=match_labels,
        key="active_match_label",
        label_visibility="collapsed",
    )
    default_out_dir = match_options[selected_match]["outputs_dir"]
    default_vid_dir = match_options[selected_match]["videos_dir"]

    st.divider()
    st.subheader("📤 Yeni Maç Videosu Analiz Et")
    uploaded_video = st.file_uploader(
        "Analiz edilecek maç kaydını seçin (.mp4, .mov, .avi)",
        type=["mp4", "mov", "avi"],
    )

    saved_upload_path = None
    if uploaded_video is not None:
        upload_dir = Path("data/raw_videos/uploads")
        upload_dir.mkdir(parents=True, exist_ok=True)
        saved_upload_path = upload_dir / uploaded_video.name
        if not saved_upload_path.is_file() or saved_upload_path.stat().st_size != uploaded_video.size:
            with open(saved_upload_path, "wb") as out_f:
                out_f.write(uploaded_video.getbuffer())
        st.success(f"Hazır: `{uploaded_video.name}`")

        ai_ready, missing_pkgs = check_pipeline_environment()
        if IS_DEMO_MODE or not ai_ready:
            st.info(
                "🔒 Canlı yapay zeka analiz hattı yalnızca yerel bilgisayar ortamında çalışır. "
                + (f"(Eksik paketler: {', '.join(missing_pkgs)})" if missing_pkgs else "")
            )
        else:
            custom_match_name = st.text_input(
                "Maç Adı",
                value=Path(uploaded_video.name).stem,
                key="new_match_name_input",
            )
            use_default_calib = st.checkbox(
                "Mevcut kamera homografisini kullan",
                value=False,
                help="Yeni video önceki maçla aynı sabit kamera açısından çekildiyse işaretleyin.",
            )
            if st.button("🚀 Canlı Analizi Başlat", type="primary", use_container_width=True):
                prog_bar = st.progress(0.0)
                with st.status("SahaMatch analiz hattı çalışıyor...", expanded=True) as status_box:
                    def _ui_progress(i: int, n: int, title: str, state: str, msg: str):
                        if state == "running":
                            status_box.write(f"⏳ **{title}** — {msg}")
                        elif state == "ok":
                            prog_bar.progress(i / n)
                            status_box.write(f"✅ **{title}** — {msg}")
                        elif state == "skipped":
                            prog_bar.progress(i / n)
                            status_box.write(f"⏭️ **{title}** — {msg}")
                        else:
                            prog_bar.progress(i / n)
                            status_box.write(f"⚠️ **{title}** — {msg}")

                    report = run_match_pipeline(
                        video_path=str(saved_upload_path),
                        match_name=custom_match_name,
                        run_pitch_analytics=use_default_calib,
                        calib_source="data/outputs/homography.json" if use_default_calib else None,
                        progress_callback=_ui_progress,
                    )
                    if report["success"]:
                        status_box.update(
                            label=f"Analiz tamamlandı ({report['total_duration_s']} sn)!",
                            state="complete",
                        )
                    else:
                        status_box.update(label="Analiz kritik bir adımda durdu.", state="error")

                if report["success"]:
                    st.cache_data.clear()
                    st.session_state["pending_match_label"] = f"Maç: {report['match_slug']}"
                    st.rerun()

    st.divider()
    with st.expander("📁 Veri Kaynağı Ayarları"):
        outputs_dir = st.text_input("Çıktı Klasörü", value=default_out_dir, key=f"out_{selected_match}")
        videos_dir = st.text_input("İşlenmiş Video Klasörü", value=default_vid_dir, key=f"vid_{selected_match}")

    if st.button("🔄 Verileri Yenile", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

#Veri dosyalarını yükle
out_base = Path(outputs_dir)
vid_base = Path(videos_dir)

players_df = load_csv(str(out_base / "player_ratings.csv"))
teams_df = load_csv(str(out_base / "team_ratings.csv"))
events_df = load_csv(str(out_base / "match_event_log.csv"))
poss_df = load_csv(str(out_base / "analytics_possesion.csv"))
stats_df = load_csv(str(out_base / "analytics_player_stats.csv"))
sprints_df = load_csv(str(out_base / "analytics_sprints.csv"))
manifest_df = load_csv(str(out_base / "highlights_manifest.csv"))
summary = load_json(str(out_base / "match_summary.json"))

heatmap_path = out_base / "analytics_heatmap.png"
if not heatmap_path.is_file():
    heatmap_path = out_base / "match_heatmaps.png"

with st.sidebar:
    if summary.get("disclaimer"):
        st.divider()
        st.caption(f"ℹ️ **Metodoloji Notu:** {summary['disclaimer']}")


# Üst Başlık ve Özet KPI Kartları

st.markdown(
    """
    <div class="main-banner">
        <h1>⚽ SahaMatch — Maç Analiz & Performans Paneli</h1>
        <p> YOLO Nesne Tespiti • ByteTrack Takip • K-Means Takım Ayrımı • Olay Günlüğü • Dinamik Overall Puanlama</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if teams_df.empty and players_df.empty:
    st.error(
        f"'{outputs_dir}' klasöründe analiz çıktıları bulunamadı. "
        "Önce 'rating_engine.py' ve önceki analiz betiklerini çalıştırdığınızdan emin olun."
    )
    st.stop()

team_a_row = teams_df[teams_df["team_id"] == "A"].iloc[0] if not teams_df.empty and "A" in teams_df["team_id"].values else None
team_b_row = teams_df[teams_df["team_id"] == "B"].iloc[0] if not teams_df.empty and "B" in teams_df["team_id"].values else None
mm = summary.get("matchmaking", {})
k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    if team_a_row is not None:
        st.metric(
            "Takım A Overall",
            f"{team_a_row['team_overall']:.1f}",
            f"Seviye: {team_a_row['matchmaking_tier']}",
        )
with k2:
    if team_b_row is not None:
        st.metric(
            "Takım B Overall",
            f"{team_b_row['team_overall']:.1f}",
            f"Seviye: {team_b_row['matchmaking_tier']}",
        )
with k3:
    st.metric(
        "Eşleşme Dengesi",
        mm.get("balance_assessment", "Hesaplanmadı"),
        f"Fark: {mm.get('overall_gap', 0.0):.1f} puan",
    )
with k4:
    if team_a_row is not None and team_b_row is not None:
        cov = summary.get("possession_coverage_pct", 0.0)
        st.metric(
            "Topa Sahip Olma (A / B)",
            f"%{team_a_row['possession_pct_observed']:.1f} / %{team_b_row['possession_pct_observed']:.1f}",
            f"Gözlenen Kapsama: %{cov:.1f}",
        )
with k5:
    st.metric(
        "Olay / Özet Klip",
        f"{len(events_df)} olay",
        f"{len(manifest_df)} otomatik klip",
    )


# -------------------------------------------------------------------------------------------------------------------------
# Ana Sekmeler (Navigasyon)
# -------------------------------------------------------------------------------------------------------------------------
tab_match, tab_players, tab_teams, tab_jersey = st.tabs([
"🎬 Maç Analizi & Özet Klipler",
    "⭐ Oyuncu Overall Kartları",
    "📊 Takım İstatistikleri & Isı Haritası",
    "👕 Forma Tasarımı ",
])


# ===========================================================================================================================
# Sekme 1: Maç Analizi, Videolar, Özet Klipler ve olay günlüğü
# =============================================================================================================================
with tab_match:
    col_vid, col_clips = st.columns([1.45, 1.0], gap="large")

    with col_vid:
        st.subheader("🎥 İşlenmiş Maç Videoları")
        main_vid = vid_base / "test_match_analytics_web.mp4"
        if not main_vid.is_file():
            main_vid = vid_base / "test_match_analytics.mp4"

        radar_vid = vid_base / "test_match_radar_web.mp4"
        if not radar_vid.is_file():
            radar_vid = vid_base / "test_match_radar.mp4"

        video_options = {
            "Ana Analiz Videosu (Takip + Takım + Top Kontrolü)": str(main_vid),
            "Otomatik Maç Özeti (Birleşik Özet Video)": str(vid_base / "match_highlights.mp4"),
            "2D Taktik Radar Prototipi": str(radar_vid),
        }
        if uploaded_video is not None:
            video_options[f"Yüklenen Ham Video ({uploaded_video.name})"] = str(
                Path("data/raw_videos/uploads") / uploaded_video.name
            )

        selected_video_label = st.selectbox("İzlenecek videoyu seçin:", list(video_options.keys()))
        render_video_player(video_options[selected_video_label], selected_video_label)

    with col_clips:
        st.subheader("⚡ Otomatik Özet Klipleri")
        if manifest_df.empty:
            st.info("Henüz özet klip manifestosu ('highlights_manifest.csv') oluşturulmamış.")
        else:
            clip_labels = []
            for _, r in manifest_df.iterrows():
                ev_tr = EVENT_LABELS_TR.get(str(r["event_type"]), str(r["event_type"]))
                st_tr = STATUS_LABELS_TR.get(str(r["status"]), str(r["status"]))
                clip_labels.append(
                    f"Klip #{int(r['clip_index'])} - {ev_tr} - ({st_tr}) | {format_mmss(r['event_time_s'])}"
                )
            chosen_idx = st.selectbox(
                "Tekil Pozisyon klibi seçin:",
                range(len(clip_labels)),
                format_func=lambda i: clip_labels[i],
            )
            chosen_clip = manifest_df.iloc[chosen_idx]
            render_video_player(
                str(chosen_clip["clip_file"]),
                f"Aralık: {chosen_clip['start_s']:.2f}s - {chosen_clip['end_s']:.2f}s "
                f"| Takım: {chosen_clip['team_id']} | Oyuncu ID: {int(chosen_clip['player_id'])}",
            )

            with st.expander("Klip Manifestosu Tablosu"):
                st.dataframe(
                    manifest_df[[
                        "clip_index", "event_type", "status", "event_time_s",
                        "duration_s" ,"team_id", "player_id",
                    ]],
                    use_container_width=True,
                    hide_index=True,
                )

    st.divider()
    st.subheader("📋 Kronolojik Birleşik Olay Günlüğü")
    if events_df.empty:
        st.info("Olay günlüğü ('match_event_log.csv') boş.")
    else:
        f_col1, f_col2, f_col3 = st.columns(3)
        with f_col1:
            selected_types = st.multiselect(
                "Olay türü",
                options=sorted(events_df["event_type"].unique().tolist()),
                default=sorted(events_df["event_type"].unique().tolist()),
                format_func=lambda x: EVENT_LABELS_TR.get(x, x),
            )
        with f_col2:
            selected_statuses = st.multiselect(
                "Güven Durumu",
                options=sorted(events_df["status"].unique().tolist()),
                default=sorted(events_df["status"].unique().tolist()),
                format_func=lambda x: STATUS_LABELS_TR.get(x, x),
            )
        with f_col3:
            team_opts = sorted(events_df["team_id"].fillna("Unknown").astype(str).unique().tolist())
            selected_ev_teams = st.multiselect("Takım", options=team_opts, default=team_opts)

        filtered_events = events_df[
            events_df["event_type"].isin(selected_types)
            & events_df["status"].isin(selected_statuses)
            & events_df["team_id"].fillna("Unknown").astype(str).isin(selected_ev_teams)
        ].copy()

        if not filtered_events.empty:
            filtered_events["Olay"] = filtered_events["event_type"].map(lambda x: EVENT_LABELS_TR.get(x, x))
            filtered_events["Durum"] = filtered_events["status"].map(lambda x: STATUS_LABELS_TR.get(x, x))
            filtered_events["Dakika"] = filtered_events["time_seconds"].apply(format_mmss)

            fig_timeline = px.scatter(
                filtered_events,
                x="time_seconds",
                y="Olay",
                color="team_id",
                symbol="Durum",
                hover_data=["Dakika","scene_id", "player_id","reason", "detail"],
                title = "Maç içi Aksiyon Zaman Çizelgesi (Saniye)",
                color_discrete_map={"A": "#38bdf8", "B": "#22c55e", "Unknown": "#facc15"},
                height=310,
            )
            fig_timeline.update_traces(marker=dict(size=13, line=dict(width=1, color="white")))
            fig_timeline.update_layout(
                xaxis_title= "Video Zamanı (sn)",
                yaxis_title= "",
                template="plotly_dark",
                margin=dict(l=20, r=20, t=45, b=20),
            )
            st.plotly_chart(fig_timeline, use_container_width=True)

            st.dataframe(
                filtered_events[[
                    "event_id", "Dakika", "Olay", "Durum", "scene_id",
                    "team_id", "player_id","target_player_id" ,"reason", "detail",
                ]],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("Seçili filtrelere uyan olay kaydı bulunamadı.")

# ===============================================================================================================================
# Sekme 2: Oyuncu Overall kartları ve radar grafiği
# ==============================================================================================================================
with tab_players:
    st.subheader("⭐ En Yüksek Overall Puanlı Oyuncu Kartları")

    if players_df.empty:
        st.info("Oyuncu puanlama verisi ('player_ratings.csv') bulunamadı. ")
    else:
        pf1, pf2, pf3 = st.columns([1, 1.2, 1])
        with pf1:
            team_filter = st.radio("Takım Filtresi", ["Tümü", "A", "B"], horizontal=True)
        with pf2:
            basis_opts = players_df["rating_basis"].unique().tolist()
            default_basis = [b for b in basis_opts if not b.startswith("Dusuk")] or basis_opts
            basis_filter = st.multiselect("Veri Güven Dayanağı", options=basis_opts, default=default_basis)
        with pf3:
            top_n = st.slider("Gösterilecek Kart Sayısı", min_value=3, max_value=12, value=6, step=3)

        view_players = players_df.copy()
        if team_filter !="Tümü":
            view_players = view_players[view_players["team_id"] == team_filter]
        if basis_filter:
            view_players = view_players[view_players["rating_basis"].isin(basis_filter)]

        if view_players.empty:
            st.warning("Bu filtre kombinasyonunda oyuncu bulunamadı. Filtreleri genişletebilirsiniz.")
        else:
            cards_df = view_players.head(top_n)
            cols_per_row = 3
            for start_i in range(0, len(cards_df), cols_per_row):
                row_cols = st.columns(cols_per_row)
                for offset, col in enumerate(row_cols):
                    if start_i + offset < len(cards_df):
                        with col:
                            render_player_card(cards_df.iloc[start_i + offset])

        st.divider()
        st.subheader("🕸️ Bireysel Oyuncu Performans Radarı")

        inspect_df = view_players if not view_players.empty else players_df
        inspect_labels = [
            f"Takım {r['team_id']} | ID #{int(r['track_id'])} (Sahne {int(r['scene_id'])}) - Overall: {r['overall_rating']:.1f}"
            for _, r in inspect_df.head(40).iterrows()
        ]
        sel_p_idx = st.selectbox(
            "Detaylı incelenecek oyuncuyu seçin (İlk 40 kayıt):",
            range(len(inspect_labels)),
            format_func=lambda i: inspect_labels[i],
        )
        sel_player = inspect_df.head(40).iloc[sel_p_idx]

        r_left, r_right = st.columns([1.2, 1.0])
        with r_left:
            categories = ["Pas", "Şut", "Gol", "Top Kontrolü", "Aktiflik"]
            values = [
                float(sel_player["passing_score"]),
                float(sel_player["shooting_score"]),
                float(sel_player["goal_score"]),
                float(sel_player["possession_score"]),
                float(sel_player["activity_score"]),
            ]
            fig_radar = go.Figure()
            fig_radar.add_trace(
                go.Scatterpolar(
                    r=values + [values[0]],
                    theta=categories + [categories[0]],
                    fill="toself",
                    name=f"ID #{int(sel_player['track_id'])}",
                    line=dict(color="#38bdf8" if sel_player["team_id"] == "A" else "#22c55e", width=2.5),
                )
            )
            fig_radar.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
                showlegend=False,
                template="plotly_dark",
                height=360,
                margin=dict(l=40, r=40, t=30, b=30),
            )
            st.plotly_chart(fig_radar, use_container_width=True)

        with r_right:
            render_player_card(sel_player)
            m1, m2 = st.columns(2)
            m1.metric("Onaylı / Belirsiz Pas", f"{int(sel_player['passes_confirmed'])} / {int(sel_player['passes_uncertain'])}")
            m2.metric("Onaylı / Belirsiz Şut", f"{int(sel_player['shots_confirmed'])} / {int(sel_player['shots_uncertain'])}")
            if pd.notna(sel_player.get("total_distance_m")):
                m3, m4 = st.columns(2)
                m3.metric("Doğrulanmış Mesafe", f"{sel_player['total_distance_m']:.1f} m")
                m4.metric("Maks. / Ort. Hız", f"{sel_player['max_speed_kmh']:.1f} / {sel_player['avg_speed_kmh']:.1f} km/s")

        st.divider()
        st.subheader("📑 Tüm Oyuncu Reyting Tablosu")
        display_cols = [
            "scene_id", "track_id", "team_id", "active_seconds", "possession_seconds",
            "passes_confirmed", "passes_uncertain", "shots_confirmed", "shots_uncertain",
            "passing_score", "shooting_score", "possession_score", "activity_score",
            "overall_rating", "rating_basis",
        ]
        st.dataframe(view_players[display_cols], use_container_width=True, hide_index=True)
        st.download_button(
            "📥 Oyuncu Reytinglerini CSV Olarak İndir",
            data=view_players.to_csv(index=False).encode("utf-8"),
            file_name="sahamatch_player_ratings.csv",
            mime="text/csv",
        )


# ===========================================================================
# SEKME 3: TAKIM İSTATİSTİKLERİ, ISI HARİTASI VE HIZ/SPRİNT
# ===========================================================================
with tab_teams:
    st.subheader("📊 Takım Karşılaştırma & Eşleştirme Özeti")

    if not teams_df.empty:
        c_chart1, c_chart2 = st.columns([1.3, 1.0])

        with c_chart1:
            comp_metrics = [
                ("team_overall", "Takım Overall"),
                ("top5_overall", "ilk 5 Ort."),
                ("simple_mean_overall", "Genel Ort."),
                ("avg_activity_score", "Ort. Aktiflik"),
                ("possession_pct_observed", "Topa Sahip Olma (%)"),
            ]
            rows_plot = []
            for _, tr in teams_df.iterrows():
                for col_name, label in comp_metrics:
                    rows_plot.append({
                        "Takım": tr["team_name"],
                        "Metrik": label,
                        "Değer": float(tr[col_name]),
                    })
            comp_df = pd.DataFrame(rows_plot)
            fig_comp = px.bar(
                comp_df,
                x="Metrik",
                y="Değer",
                color="Takım",
                barmode="group",
                text_auto=".1f",
                title="Takım A vs Takım B Performans Karşılaştırması",
                color_discrete_map={"Takım A": "#38bdf8", "Takım B": "#22c55e"},
                height=370,
            )
            fig_comp.update_layout(
                yaxis_range=[0, 100],
                template="plotly_dark",
                margin=dict(l=20, r=20, t=45, b=20),
            )
            st.plotly_chart(fig_comp, use_container_width=True)

        with c_chart2:
            fig_pie = px.pie(
                teams_df,
                names="team_name",
                values="possession_pct_observed",
                hole=0.52,
                title="Gözlenen Topa Sahip olma oranı (%)",
                color="team_name",
                color_discrete_map={"Takım A": "#38bdf8", "Takım B": "#22c55e"},
                height=370,
            )
            fig_pie.update_traces(textinfo="label+percent", textfont_size=13)
            fig_pie.update_layout(template="plotly_dark", margin=dict(l=20, r=20, t=45, b=20))
            st.plotly_chart(fig_pie, use_container_width=True)

        st.dataframe(
            teams_df[[
                "team_name", "player_tracks_evaluated", "possession_pct_observed",
                "passes_confirmed", "passes_uncertain", "shots_confirmed", "shots_uncertain",
                "simple_mean_overall", "top5_overall","team_overall","matchmaking_tier",
            ]],
            use_container_width=True,
            hide_index=True,
        )

    # Topa sahip olma Zaman Grafiği
    if not poss_df.empty and {"frame", "pct_a", "pct_b"}.issubset(poss_df.columns):
        valid_poss = poss_df.dropna(subset=["pct_a", "pct_b"]).copy()
        if not valid_poss.empty:
            fps_est = float(summary.get("fps_estimated", 25.0))
            valid_poss["time_s"] = (valid_poss["frame"] / fps_est).round(2)
            fig_poss = go.Figure()
            fig_poss.add_trace(
                go.Scatter(
                    x=valid_poss["time_s"], y=valid_poss["pct_a"],
                    mode="lines", name="Takım A (%)", line=dict(color="#38bdf8", width=2.5),
                )
            )
            fig_poss.add_trace(
                go.Scatter(
                    x=valid_poss["time_s"], y=valid_poss["pct_b"],
                    mode="lines", name="Takım B (%)", line=dict(color="#22c55e", width=2.5),
                )
            )
            fig_poss.update_layout(
                title="Maç içi Kümülatif Topa Sahip Olma Değişimi",
                xaxis_title="Video Zamanı (sn)",
                yaxis_title="Topa Sahip Olma (%)",
                yaxis_range=[0, 100],
                template="plotly_dark",
                height=300,
                margin=dict(l=20, r=20, t=45, b=20),
            )
            st.plotly_chart(fig_poss, use_container_width=True)

    st.divider()
    st.subheader("🔥 2D Saha Yerleşim Isı Haritası & Hareket Metrikleri")
    hm_col, kin_col = st.columns([1.2, 1.0], gap="large")

    with hm_col:
        if heatmap_path.is_file():
            st.image(
                str(heatmap_path),
                caption="Doğrulanmış kamera hizalama kesitinde ortak renk ölçekli 2D takım yerleşim yoğunluğu",
                use_container_width=True,
            )
        else:
            st.info("Isı haritası görseli bulunamadı (`analytics_heatmap.png`).")

    with kin_col:
        st.markdown("**⚡ Yüksek Hızlı Koşu (Sprint) Adayları**")
        if not sprints_df.empty:
            st.dataframe(sprints_df, use_container_width=True, hide_index=True)
        else:
            st.info("Sprint kaydı bulunamadı.")

        st.markdown("**🏃 Doğrulanmış Kesit Hız & Mesafe Dağılımı**")
        if not stats_df.empty:
            clean_stats = stats_df[stats_df["team_role"] != "Unknown"].copy()
            if not clean_stats.empty:
                fig_spd = px.bar(
                    clean_stats.head(10),
                    x=clean_stats.head(10)["track_id"].astype(str),
                    y="max_speed_kmh",
                    color="team_role",
                    text_auto=".1f",
                    labels={"x": "Oyuncu ID", "max_speed_kmh": "Maks. Hız (km/s)", "team_role": "Takım"},
                    color_discrete_map={"Takım A": "#38bdf8", "Takım B": "#22c55e"},
                    height=290,
                )
                fig_spd.update_layout(template="plotly_dark", margin=dict(l=15, r=15, t=25, b=20))
                st.plotly_chart(fig_spd, use_container_width=True)
            with st.expander("Tüm Hız/Mesafe Tablosu"):
                st.dataframe(stats_df, use_container_width=True, hide_index=True)

# ===========================================================================
# SEKME 4: FORMA TASARIMI (11. HAFTA YER TUTUCU)
# ===========================================================================
with tab_jersey:
    st.subheader("👕 SahaMatch Dijital Forma Tasarım Stüdyosu")
    st.caption(
        "Takımınız için özel ön ve sırt forma tasarlayın, PNG olarak indirin veya analiz edilen takım profillerine kaydedin."
    )

    # Başlangıç durum değerleri (şablon seçildiğinde renk/desen otomatik güncellenir)
    kit_defaults = {
        "kit_primary": "#0f172a",
        "kit_secondary": "#22c55e",
        "kit_accent": "#86efac",
        "kit_text": "#ffffff",
        "kit_pattern": "Dikey Çubuklu",
        "kit_collar": "V Yaka",
    }
    for k_name, k_val in kit_defaults.items():
        if k_name not in st.session_state:
            st.session_state[k_name] = k_val

    def _apply_kit_preset():
        chosen = PRESET_KITS.get(st.session_state["kit_preset_select"])
        if chosen:
            st.session_state["kit_primary"] = chosen["primary_color"]
            st.session_state["kit_secondary"] = chosen["secondary_color"]
            st.session_state["kit_accent"] = chosen["accent_color"]
            st.session_state["kit_text"] = chosen["text_color"]
            st.session_state["kit_pattern"] = chosen["pattern"]
            st.session_state["kit_collar"] = chosen["collar_style"]

    ctrl_col, prev_col = st.columns([1.0, 1.35], gap="large")

    with ctrl_col:
        st.selectbox(
            "🎨 Hazır Forma Şablonu",
            options=list(PRESET_KITS.keys()),
            key="kit_preset_select",
            on_change=_apply_kit_preset,
        )

        st.markdown("**Renk Paleti**")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            primary_color = st.color_picker("Ana", key="kit_primary")
        with c2:
            secondary_color = st.color_picker("İkincil", key="kit_secondary")
        with c3:
            accent_color = st.color_picker("Şerit", key="kit_accent")
        with c4:
            text_color = st.color_picker("Yazı", key="kit_text")

        p_col1, p_col2 = st.columns(2)
        with p_col1:
            pattern = st.selectbox("Desen", options=PATTERNS, key="kit_pattern")
        with p_col2:
            collar_style = st.selectbox("Yaka Tipi", options=COLLAR_STYLES, key="kit_collar")

        st.markdown("**Yazı & Numara**")
        t_col1, t_col2 = st.columns([1.3, 1.0])
        with t_col1:
            team_name = st.text_input("Takım / Göğüs Adı", value="SAHAMATCH FC", max_chars=18)
        with t_col2:
            squad_number = st.number_input("Sırt Numarası", min_value=1, max_value=99, value=10, step=1)

        player_name = st.text_input("Sırt Oyuncu Adı", value="KAPTAN", max_chars=15)

        opt_col1, opt_col2 = st.columns(2)
        with opt_col1:
            show_front_number = st.checkbox("Göğüste numara göster", value=False)
        with opt_col2:
            transparent_bg = st.checkbox("Şeffaf arka plan (PNG)", value=False)

        crest_file = st.file_uploader(
            "🛡️ Takım Arması Yükle (Opsiyonel — PNG/JPG)",
            type=["png", "jpg", "jpeg"],
            key="kit_crest_uploader",
        )
        crest_bytes = crest_file.getvalue() if crest_file is not None else None

    kit_cfg = JerseyConfig(
        team_name=team_name,
        player_name=player_name,
        squad_number=int(squad_number),
        primary_color=primary_color,
        secondary_color=secondary_color,
        accent_color=accent_color,
        text_color=text_color,
        pattern=pattern,
        collar_style=collar_style,
        show_front_number=show_front_number,
        transparent_bg=transparent_bg,
    )
    try:
        kit_image = render_kit_preview(kit_cfg, crest_bytes=crest_bytes)
    except Exception:
        st.warning("Yüklenen arma dosyası açılamadı veya bozuk. Varsayılan arma ile devam ediliyor.")
        kit_image = render_kit_preview(kit_cfg, crest_bytes=None)
    kit_png_bytes = image_to_png_bytes(kit_image)

    with prev_col:
        st.image(kit_image, caption=f"{team_name.upper()} — Ön & Sırt Forma Önizlemesi", use_container_width=True)

        act1, act2, act3 = st.columns([1.1, 1.0, 1.1])
        with act1:
            safe_slug = "".join(ch if ch.isalnum() else "_" for ch in team_name.lower()).strip("_") or "forma"
            st.download_button(
                label="📥 PNG Olarak İndir",
                data=kit_png_bytes,
                file_name=f"sahamatch_{safe_slug}_{int(squad_number)}.png",
                mime="image/png",
                use_container_width=True,
            )
        with act2:
            target_profile = st.selectbox(
                "Profil Seçimi",
                options=["Takım A", "Takım B"],
                label_visibility="collapsed",
                key="kit_target_team",
            )
        with act3:
            if st.button("💾 Takım Profiline Ata", use_container_width=True):
                st.session_state.setdefault("saved_team_kits", {})[target_profile] = {
                    "config": kit_cfg.to_dict(),
                    "png_bytes": kit_png_bytes,
                }
                if IS_DEMO_MODE:
                    st.success(f"Forma tasarımı bu oturum için **{target_profile}** profiline atandı!")
                else:
                    jerseys_dir = out_base / "jerseys"
                    jerseys_dir.mkdir(parents=True, exist_ok=True)
                    team_key = "team_a" if target_profile == "Takım A" else "team_b"
                    png_path = jerseys_dir / f"{team_key}_kit.png"
                    with open(png_path, "wb") as pf:
                        pf.write(kit_png_bytes)

                    meta_path = jerseys_dir / "team_kits.json"
                    saved_kits = load_json(str(meta_path)) if meta_path.is_file() else {}
                    saved_kits[target_profile] = {
                        **kit_cfg.to_dict(),
                        "png_path": str(png_path),
                    }
                    with open(meta_path, "w", encoding="utf-8") as mf:
                        json.dump(saved_kits, mf, ensure_ascii=False, indent=2)

                    load_json.clear()
                    st.success(f"Forma tasarımı **{target_profile}** profiline kalıcı olarak kaydedildi!")

    # Kayıtlı Takım Formaları & Overall Profili
    st.divider()
    st.subheader("🏟️ Takım Profillerine Atanan Formalar")
    jerseys_meta_path = out_base / "jerseys" / "team_kits.json"
    disk_kits = load_json(str(jerseys_meta_path)) if jerseys_meta_path.is_file() else {}
    session_kits = st.session_state.get("saved_team_kits", {})

    prof_cols = st.columns(2, gap="large")
    for idx, (t_label, t_id) in enumerate([("Takım A", "A"), ("Takım B", "B")]):
        with prof_cols[idx]:
            t_match = teams_df[teams_df["team_id"] == t_id] if not teams_df.empty else pd.DataFrame()
            if not t_match.empty:
                t_row = t_match.iloc[0]
                st.markdown(
                    f"**{t_label}** — Overall: **`{t_row['team_overall']:.1f}`** • Seviye: **`{t_row['matchmaking_tier']}`**"
                )
            else:
                st.markdown(f"**{t_label}**")

            if t_label in session_kits:
                st.image(session_kits[t_label]["png_bytes"], use_container_width=True)
                cfg_info = session_kits[t_label]["config"]
                st.caption(f"{cfg_info['team_name']} • {cfg_info['pattern']} • {cfg_info['collar_style']}")
            elif t_label in disk_kits and Path(disk_kits[t_label].get("png_path", "")).is_file():
                st.image(disk_kits[t_label]["png_path"], use_container_width=True)
                cfg_info = disk_kits[t_label]
                st.caption(f"{cfg_info['team_name']} • {cfg_info['pattern']} • {cfg_info['collar_style']}")
            else:
                st.info(f"{t_label} için henüz forma atanmadı. Yukarıdan tasarlayıp 'Takım Profiline Ata' butonuna basabilirsiniz.")