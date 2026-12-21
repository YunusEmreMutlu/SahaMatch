import functools
import io
import os
from dataclasses import asdict, dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

PATTERNS = [
    "Düz",
    "Dikey Çubuklu",
    "Yatay Şeritli",
    "Parçalı",
    "Çapraz Kuşak",
    "Göğüs Bandı",
]

COLLAR_STYLES = ["Yuvarlak Yaka", "V Yaka"]

PRESET_KITS = {
    "Özel Tasarım": None,
    "Stüdyo Siyah & Turuncu": {
        "primary_color": "#232528",
        "secondary_color": "#181a1d",
        "accent_color": "#e87a24",
        "text_color": "#ffffff",
        "pattern": "Düz",
        "collar_style": "Yuvarlak Yaka",
    },
    "SahaMatch Neon": {
        "primary_color": "#0f172a",
        "secondary_color": "#22c55e",
        "accent_color": "#4ade80",
        "text_color": "#ffffff",
        "pattern": "Dikey Çubuklu",
        "collar_style": "V Yaka",
    },
    "Kraliyet Mavisi": {
        "primary_color": "#1d4ed8",
        "secondary_color": "#0f172a",
        "accent_color": "#38bdf8",
        "text_color": "#ffffff",
        "pattern": "Göğüs Bandı",
        "collar_style": "Yuvarlak Yaka",
    },
    "Parçalı Klasik": {
        "primary_color": "#b91c1c",
        "secondary_color": "#f59e0b",
        "accent_color": "#fef08a",
        "text_color": "#ffffff",
        "pattern": "Parçalı",
        "collar_style": "V Yaka",
    },
    "Siyah-Beyaz Çubuklu": {
        "primary_color": "#18181b",
        "secondary_color": "#f8fafc",
        "accent_color": "#ef4444",
        "text_color": "#facc15",
        "pattern": "Dikey Çubuklu",
        "collar_style": "Yuvarlak Yaka",
    },
    "Kuşaklı Deplasman": {
        "primary_color": "#f1f5f9",
        "secondary_color": "#1e3a8a",
        "accent_color": "#1e40af",
        "text_color": "#0f172a",
        "pattern": "Çapraz Kuşak",
        "collar_style": "V Yaka",
    },
}


@dataclass
class JerseyConfig:
    team_name: str = "SAHAMATCH FC"
    player_name: str = "OYUNCU"
    squad_number: int = 10
    primary_color: str = "#232528"
    secondary_color: str = "#181a1d"
    accent_color: str = "#e87a24"
    text_color: str = "#ffffff"
    pattern: str = "Düz"
    collar_style: str = "Yuvarlak Yaka"
    show_front_number: bool = False
    transparent_bg: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _hex_to_rgba(hex_color: str, alpha: int = 255) -> tuple[int, int, int, int]:
    r, g, b = _hex_to_rgb(hex_color)
    return (r, g, b, alpha)


def _load_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/segoeuib.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    ]
    for path in candidates:
        if os.path.isfile(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _cubic_bezier(p0, p1, p2, p3, n: int = 28) -> list[tuple[float, float]]:
    t = np.linspace(0.0, 1.0, n)[:, None]
    pts = (
        ((1 - t) ** 3) * np.array(p0)
        + 3 * ((1 - t) ** 2) * t * np.array(p1)
        + 3 * (1 - t) * (t ** 2) * np.array(p2)
        + (t ** 3) * np.array(p3)
    )
    return [(float(p[0]), float(p[1])) for p in pts]


@functools.lru_cache(maxsize=8)
def _get_athletic_geometry(w: int, h: int, collar_style: str, is_back: bool) -> dict:
    """Atletik kesimli forma dış silueti, 3B yaka boşluğu, ribana ve kol manşeti poligonları."""
    left_shoulder = _cubic_bezier((0.368 * w, 0.095 * h), (0.285 * w, 0.118 * h), (0.212 * w, 0.144 * h), (0.170 * w, 0.212 * h), 24)
    left_outer_sleeve = _cubic_bezier((0.170 * w, 0.212 * h), (0.144 * w, 0.286 * h), (0.124 * w, 0.366 * h), (0.105 * w, 0.448 * h), 24)
    left_cuff_bottom = _cubic_bezier((0.105 * w, 0.448 * h), (0.152 * w, 0.474 * h), (0.205 * w, 0.474 * h), (0.244 * w, 0.456 * h), 18)
    left_inner_sleeve = _cubic_bezier((0.244 * w, 0.456 * h), (0.252 * w, 0.408 * h), (0.260 * w, 0.365 * h), (0.264 * w, 0.332 * h), 16)
    left_torso = _cubic_bezier((0.264 * w, 0.332 * h), (0.270 * w, 0.475 * h), (0.262 * w, 0.655 * h), (0.240 * w, 0.892 * h), 32)

    left_side = (
        left_shoulder
        + left_outer_sleeve[1:]
        + left_cuff_bottom[1:]
        + left_inner_sleeve[1:]
        + left_torso[1:]
    )
    right_side = [(w - x, y) for (x, y) in reversed(left_side)]
    bottom_hem = _cubic_bezier((0.240 * w, 0.892 * h), (0.37 * w, 0.914 * h), (0.63 * w, 0.914 * h), (0.760 * w, 0.892 * h), 24)

    # Yaka iç ve dış kenar eğrileri (ribana şeridi)
    if is_back:
        neck_inner = _cubic_bezier((0.632 * w, 0.095 * h), (0.56 * w, 0.122 * h), (0.44 * w, 0.122 * h), (0.368 * w, 0.095 * h), 22)
        neck_outer = _cubic_bezier((0.648 * w, 0.100 * h), (0.565 * w, 0.145 * h), (0.435 * w, 0.145 * h), (0.352 * w, 0.100 * h), 22)
    elif collar_style == "V Yaka":
        neck_inner = (
            _cubic_bezier((0.632 * w, 0.095 * h), (0.582 * w, 0.142 * h), (0.535 * w, 0.188 * h), (0.50 * w, 0.214 * h), 14)
            + _cubic_bezier((0.50 * w, 0.214 * h), (0.465 * w, 0.188 * h), (0.418 * w, 0.142 * h), (0.368 * w, 0.095 * h), 14)[1:]
        )
        neck_outer = (
            _cubic_bezier((0.650 * w, 0.101 * h), (0.594 * w, 0.156 * h), (0.542 * w, 0.208 * h), (0.50 * w, 0.240 * h), 14)
            + _cubic_bezier((0.50 * w, 0.240 * h), (0.458 * w, 0.208 * h), (0.406 * w, 0.156 * h), (0.350 * w, 0.101 * h), 14)[1:]
        )
    else:
        neck_inner = _cubic_bezier((0.632 * w, 0.095 * h), (0.588 * w, 0.168 * h), (0.412 * w, 0.168 * h), (0.368 * w, 0.095 * h), 24)
        neck_outer = _cubic_bezier((0.652 * w, 0.101 * h), (0.600 * w, 0.194 * h), (0.400 * w, 0.194 * h), (0.348 * w, 0.101 * h), 24)

    body_poly = left_side + bottom_hem[1:-1] + right_side + neck_inner[1:-1]
    collar_band_poly = neck_inner + list(reversed(neck_outer))

    # Ön görünümde arka yaka derinlik boşluğu ve arka ribana kenarı
    back_rim_top = _cubic_bezier((0.372 * w, 0.095 * h), (0.415 * w, 0.070 * h), (0.585 * w, 0.070 * h), (0.628 * w, 0.095 * h), 22)
    back_rim_low = _cubic_bezier((0.622 * w, 0.105 * h), (0.575 * w, 0.090 * h), (0.425 * w, 0.090 * h), (0.378 * w, 0.105 * h), 22)
    inner_neck_cavity = back_rim_top + list(reversed(neck_inner))
    back_rim_band = back_rim_top + back_rim_low

    # Kol manşet bantları
    left_cuff_top = _cubic_bezier((0.111 * w, 0.422 * h), (0.155 * w, 0.446 * h), (0.205 * w, 0.446 * h), (0.246 * w, 0.431 * h), 18)
    left_cuff_poly = left_cuff_top + list(reversed(left_cuff_bottom))
    right_cuff_poly = [(w - x, y) for (x, y) in left_cuff_poly]

    # Omuz dikişleri
    left_seam = _cubic_bezier((0.205 * w, 0.172 * h), (0.242 * w, 0.230 * h), (0.258 * w, 0.285 * h), (0.264 * w, 0.332 * h), 16)
    right_seam = [(w - x, y) for (x, y) in left_seam]

    return {
        "body_poly": body_poly,
        "neck_inner": neck_inner,
        "neck_outer": neck_outer,
        "collar_band_poly": collar_band_poly,
        "back_rim_band": back_rim_band,
        "inner_neck_cavity": inner_neck_cavity,
        "left_cuff_poly": left_cuff_poly,
        "right_cuff_poly": right_cuff_poly,
        "left_seam": left_seam,
        "right_seam": right_seam,
        "bottom_hem": bottom_hem,
    }


@functools.lru_cache(maxsize=4)
def _compute_3d_lighting_maps(w: int, h: int, is_back: bool) -> tuple[np.ndarray, np.ndarray]:
    """3B atletik gövde ve kumaş kıvrımları için ışık (multiply) ve parlama (specular) haritaları."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = xx / float(w)
    yn = yy / float(h)

    dx_torso = (xn - 0.50) / 0.26
    torso_cyl = np.clip(1.0 - 0.46 * (dx_torso ** 2), 0.38, 1.0)

    l_arm_cx = 0.195 - 0.045 * np.clip((yn - 0.20) / 0.25, 0.0, 1.0)
    r_arm_cx = 1.0 - l_arm_cx
    arm_y_mask = np.exp(-((yn - 0.32) / 0.15) ** 2)
    l_arm_shade = np.exp(-((xn - l_arm_cx) / 0.055) ** 2) * arm_y_mask
    r_arm_shade = np.exp(-((xn - r_arm_cx) / 0.055) ** 2) * arm_y_mask

    if not is_back:
        pec_l = np.exp(-(((xn - 0.405) / 0.088) ** 2 + ((yn - 0.285) / 0.072) ** 2))
        pec_r = np.exp(-(((xn - 0.595) / 0.088) ** 2 + ((yn - 0.285) / 0.072) ** 2))
        under_pec = np.exp(-(((xn - 0.50) / 0.19) ** 2 + ((yn - 0.365) / 0.042) ** 2))
        sternum = np.exp(-(((xn - 0.50) / 0.032) ** 2 + ((yn - 0.30) / 0.095) ** 2))
        abs_glow = np.exp(-(((xn - 0.50) / 0.095) ** 2 + ((yn - 0.54) / 0.18) ** 2))
        waist_l = np.exp(-(((xn - 0.275) / 0.055) ** 2 + ((yn - 0.56) / 0.22) ** 2))
        waist_r = np.exp(-(((xn - 0.725) / 0.055) ** 2 + ((yn - 0.56) / 0.22) ** 2))
        anatomy = 0.22 * (pec_l + pec_r) + 0.09 * abs_glow - 0.12 * under_pec - 0.08 * sternum - 0.22 * (waist_l + waist_r)
        chest_hi = (pec_l + pec_r) * 0.13 + abs_glow * 0.05
    else:
        scap_l = np.exp(-(((xn - 0.40) / 0.09) ** 2 + ((yn - 0.27) / 0.085) ** 2))
        scap_r = np.exp(-(((xn - 0.60) / 0.09) ** 2 + ((yn - 0.27) / 0.085) ** 2))
        spine = np.exp(-(((xn - 0.50) / 0.035) ** 2 + ((yn - 0.45) / 0.25) ** 2))
        waist_l = np.exp(-(((xn - 0.275) / 0.055) ** 2 + ((yn - 0.58) / 0.22) ** 2))
        waist_r = np.exp(-(((xn - 0.725) / 0.055) ** 2 + ((yn - 0.58) / 0.22) ** 2))
        anatomy = 0.18 * (scap_l + scap_r) - 0.11 * spine - 0.22 * (waist_l + waist_r)
        chest_hi = (scap_l + scap_r) * 0.11

    pit_l = np.exp(-(((xn - 0.255) / 0.036) ** 2 + ((yn - 0.345) / 0.058) ** 2))
    pit_r = np.exp(-(((xn - 0.745) / 0.036) ** 2 + ((yn - 0.345) / 0.058) ** 2))
    sleeve_fold_l = np.sin((yn * 48.0) + (xn * 22.0)) * np.exp(-(((xn - 0.19) / 0.055) ** 2 + ((yn - 0.35) / 0.09) ** 2))
    sleeve_fold_r = np.sin((yn * 48.0) - (xn * 22.0)) * np.exp(-(((xn - 0.81) / 0.055) ** 2 + ((yn - 0.35) / 0.09) ** 2))
    hem_fold = np.sin(xn * 34.0) * np.exp(-((yn - 0.885) / 0.045) ** 2) * 0.045

    top_light = 1.07 - 0.18 * yn

    shade = (
        torso_cyl * top_light
        + anatomy
        + 0.16 * (l_arm_shade + r_arm_shade)
        - 0.36 * (pit_l + pit_r)
        + 0.05 * (sleeve_fold_l + sleeve_fold_r)
        + hem_fold
    )
    shade = np.clip(shade, 0.28, 1.16)

    shoulder_hi = np.exp(-(((xn - 0.50) / 0.28) ** 2 + ((yn - 0.15) / 0.065) ** 2)) * 0.14
    arm_hi = (l_arm_shade + r_arm_shade) * 0.08
    spec = np.clip(shoulder_hi + chest_hi + arm_hi, 0.0, 0.24)

    return shade, spec


def _apply_3d_shading_to_rgba(img_rgba: Image.Image, shade: np.ndarray, spec: np.ndarray) -> Image.Image:
    arr = np.array(img_rgba, dtype=np.float32)
    rgb = arr[..., :3] / 255.0
    alpha = arr[..., 3:4]

    lum = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2])[..., None]
    lit = rgb * shade[..., None] + spec[..., None] * (0.82 - 0.45 * lum)

    h, w = shade.shape
    yy, xx = np.mgrid[0:h, 0:w]
    mesh = ((xx % 3 == 0) & (yy % 3 == 0)).astype(np.float32)[..., None] * 0.018
    lit = np.clip(lit - mesh, 0.0, 1.0) * 255.0

    out = np.concatenate([lit, alpha], axis=-1).astype(np.uint8)
    return Image.fromarray(out, mode="RGBA")


def _draw_pattern(w: int, h: int, cfg: JerseyConfig) -> Image.Image:
    base = Image.new("RGBA", (w, h), _hex_to_rgba(cfg.primary_color))
    d = ImageDraw.Draw(base)
    sec = _hex_to_rgba(cfg.secondary_color)

    if cfg.pattern == "Dikey Çubuklu":
        stripe_w = int(w * 0.068)
        for x in range(int(w * 0.03), w, stripe_w * 2):
            d.rectangle([x, 0, x + stripe_w, h], fill=sec)
    elif cfg.pattern == "Yatay Şeritli":
        stripe_h = int(h * 0.078)
        for y in range(int(h * 0.15), h, stripe_h * 2):
            d.rectangle([0, y, w, y + stripe_h], fill=sec)
    elif cfg.pattern == "Parçalı":
        d.rectangle([w // 2, 0, w, h], fill=sec)
    elif cfg.pattern == "Çapraz Kuşak":
        d.polygon(
            [(w * 0.62, 0), (w * 0.83, 0), (w * 0.37, h), (w * 0.16, h)],
            fill=sec,
        )
    elif cfg.pattern == "Göğüs Bandı":
        d.rectangle([0, int(h * 0.30), w, int(h * 0.46)], fill=sec)

    return base


def _draw_default_crest(size: int, primary: str, secondary: str, accent: str) -> Image.Image:
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    pad = int(size * 0.08)
    shield = [
        (pad, int(size * 0.14)),
        (size - pad, int(size * 0.14)),
        (size - pad, int(size * 0.56)),
        (size // 2, size - pad),
        (pad, int(size * 0.56)),
    ]
    d.polygon(
        shield,
        fill=_hex_to_rgba(primary),
        outline=_hex_to_rgba(accent),
        width=max(3, size // 20),
    )
    inner = [
        (size // 2, int(size * 0.18)),
        (size - pad - 4, int(size * 0.18)),
        (size - pad - 4, int(size * 0.54)),
        (size // 2, size - pad - 5),
    ]
    d.polygon(inner, fill=_hex_to_rgba(secondary))
    r = int(size * 0.11)
    d.ellipse(
        [size // 2 - r, int(size * 0.44) - r, size // 2 + r, int(size * 0.44) + r],
        fill=_hex_to_rgba(accent),
    )
    return im


def _draw_centered_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    cx: float,
    cy: float,
    font: ImageFont.ImageFont,
    fill: tuple[int, int, int, int],
    stroke_fill: tuple[int, int, int, int] | None = None,
    stroke_width: int = 0,
):
    if not text.strip():
        return
    bbox = draw.textbbox((0, 0), text, font=font, stroke_width=stroke_width)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    x = cx - tw / 2 - bbox[0]
    y = cy - th / 2 - bbox[1]
    draw.text(
        (x, y),
        text,
        font=font,
        fill=fill,
        stroke_width=stroke_width,
        stroke_fill=stroke_fill,
    )


def _render_single_side(
    cfg: JerseyConfig,
    is_back: bool,
    crest_img: Image.Image | None,
    w: int = 760,
    h: int = 880,
) -> Image.Image:
    geo = _get_athletic_geometry(w, h, cfg.collar_style, is_back=is_back)
    shade, spec = _compute_3d_lighting_maps(w, h, is_back=is_back)

    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ar, ag, ab = _hex_to_rgb(cfg.accent_color)
    acc_rgba = (ar, ag, ab, 255)

    # 1) Ön görünümde arka iç yaka boşluğu ve arka ribana derinliği
    if not is_back:
        cavity_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        cd = ImageDraw.Draw(cavity_layer)
        pr, pg, pb = _hex_to_rgb(cfg.primary_color)
        inner_dark = (max(6, int(pr * 0.16)), max(6, int(pg * 0.16)), max(6, int(pb * 0.16)), 255)
        cd.polygon(geo["inner_neck_cavity"], fill=inner_dark)
        rim_dark = (int(ar * 0.68), int(ag * 0.68), int(ab * 0.68), 255)
        cd.polygon(geo["back_rim_band"], fill=rim_dark)
        cd.line(
            geo["back_rim_band"][:22],
            fill=(min(255, int(ar * 0.95)), min(255, int(ag * 0.95)), min(255, int(ab * 0.95)), 255),
            width=3,
            joint="curve",
        )
        canvas = Image.alpha_composite(canvas, cavity_layer)

    # 2) Gövde maskesi
    body_mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(body_mask).polygon(geo["body_poly"], fill=255)

    # 3) Kumaş deseni + yaka ribanası + kol manşetleri + dikiş hatları
    fabric = _draw_pattern(w, h, cfg)
    fd = ImageDraw.Draw(fabric)

    neck_outer_shadow = [(x, y + 5) for (x, y) in geo["neck_outer"]]
    fd.line(neck_outer_shadow, fill=(0, 0, 0, 80), width=6, joint="curve")
    fd.polygon(geo["collar_band_poly"], fill=acc_rgba)
    fd.line(geo["neck_outer"], fill=(0, 0, 0, 65), width=2, joint="curve")

    fd.polygon(geo["left_cuff_poly"], fill=acc_rgba)
    fd.polygon(geo["right_cuff_poly"], fill=acc_rgba)
    fd.line(geo["left_cuff_poly"][:18], fill=(0, 0, 0, 75), width=3, joint="curve")
    fd.line(geo["right_cuff_poly"][:18], fill=(0, 0, 0, 75), width=3, joint="curve")

    fd.line(geo["left_seam"], fill=(0, 0, 0, 58), width=3, joint="curve")
    fd.line(geo["right_seam"], fill=(0, 0, 0, 58), width=3, joint="curve")
    hem_stitch = [(x, y - h * 0.022) for (x, y) in geo["bottom_hem"]]
    fd.line(hem_stitch, fill=(0, 0, 0, 48), width=2, joint="curve")

    # 4) Baskılar (arma, takım adı, oyuncu adı, numara) — 3B kumaş ışığıyla bütünleşsin diye shading öncesi uygulanır
    txt_rgba = _hex_to_rgba(cfg.text_color)
    outline_rgba = (12, 16, 24, 200) if sum(txt_rgba[:3]) > 380 else (245, 248, 255, 190)
    cx = w * 0.50

    if not is_back:
        crest_size = int(w * 0.112)
        if crest_img is not None:
            cr = crest_img.convert("RGBA").copy()
            cr.thumbnail((crest_size, crest_size), Image.Resampling.LANCZOS)
        else:
            cr = _draw_default_crest(crest_size, cfg.primary_color, cfg.secondary_color, cfg.accent_color)
        cr_x = int(w * 0.615 - cr.width / 2)
        cr_y = int(h * 0.285 - cr.height / 2)
        fabric.alpha_composite(cr, (cr_x, cr_y))

        _draw_centered_text(
            fd, "SM", w * 0.385, h * 0.285, _load_font(int(w * 0.026)), acc_rgba, outline_rgba, stroke_width=2
        )

        team_txt = cfg.team_name.strip().upper()[:18]
        font_sz = int(w * (0.046 if len(team_txt) <= 10 else 0.037 if len(team_txt) <= 14 else 0.030))
        _draw_centered_text(
            fd, team_txt, cx, h * 0.430, _load_font(font_sz), txt_rgba, outline_rgba, stroke_width=3
        )

        if cfg.show_front_number:
            _draw_centered_text(
                fd, str(cfg.squad_number), cx, h * 0.570, _load_font(int(w * 0.115)), txt_rgba, outline_rgba,
                stroke_width=4
            )
    else:
        pname = cfg.player_name.strip().upper()[:15]
        p_sz = int(w * (0.056 if len(pname) <= 10 else 0.044))
        _draw_centered_text(
            fd, pname, cx, h * 0.255, _load_font(p_sz), txt_rgba, outline_rgba, stroke_width=3
        )
        _draw_centered_text(
            fd, str(cfg.squad_number), cx, h * 0.525, _load_font(int(w * 0.275)), txt_rgba, outline_rgba, stroke_width=6
        )
        _draw_centered_text(
            fd, cfg.team_name.strip().upper()[:18], cx, h * 0.825, _load_font(int(w * 0.024)), acc_rgba, outline_rgba,
            stroke_width=2
        )

    # 5) 3B gölge + kumaş parlaması uygula ve gövde maskesiyle kes
    shaded_fabric = _apply_3d_shading_to_rgba(fabric, shade, spec)
    body_cut = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    body_cut.paste(shaded_fabric, (0, 0), body_mask)
    canvas = Image.alpha_composite(canvas, body_cut)

    return canvas.resize((440, 510), Image.Resampling.LANCZOS)


@functools.lru_cache(maxsize=2)
def _create_studio_backdrop(w: int, h: int) -> Image.Image:
    """Stüdyo duvarı, zemin ufku ve yumuşak alt temas gölgeleri."""
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]

    horizon = 0.56
    wall = 244.0 - 16.0 * (yy / horizon) - 10.0 * (xx ** 2)
    floor = 186.0 - 26.0 * np.clip((yy - horizon) / (1.0 - horizon), 0.0, 1.0) - 14.0 * (xx ** 2)

    lum = np.clip(np.where(yy < horizon, wall, floor), 0, 255).astype(np.uint8)
    rgb = np.stack([lum, lum, np.clip(lum.astype(np.int16) + 2, 0, 255).astype(np.uint8)], axis=-1)
    alpha = np.full((h, w, 1), 255, dtype=np.uint8)
    bg = Image.fromarray(np.concatenate([rgb, alpha], axis=-1), mode="RGBA")

    shadow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow)
    sd.ellipse([125, 518, 415, 556], fill=(20, 25, 35, 88))
    sd.ellipse([665, 518, 955, 556], fill=(20, 25, 35, 88))
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=18))
    bg = Image.alpha_composite(bg, shadow)

    d = ImageDraw.Draw(bg)
    d.line([(w // 2, 34), (w // 2, h - 42)], fill=(120, 130, 145, 55), width=2)
    return bg


def render_kit_preview(cfg: JerseyConfig, crest_bytes: bytes | None = None) -> Image.Image:
    """Ön ve sırt görünümlerini stüdyo tuvalinde birleştirir."""
    crest_img = Image.open(io.BytesIO(crest_bytes)) if crest_bytes else None
    front = _render_single_side(cfg, is_back=False, crest_img=crest_img)
    back = _render_single_side(cfg, is_back=True, crest_img=crest_img)

    canvas_w, canvas_h = 1080, 610
    if cfg.transparent_bg:
        canvas = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    else:
        canvas = _create_studio_backdrop(canvas_w, canvas_h).copy()

    canvas.alpha_composite(front, (50, 22))
    canvas.alpha_composite(back, (590, 22))

    cd = ImageDraw.Draw(canvas)
    lbl_font = _load_font(18)
    lbl_color = (51, 65, 85, 225) if not cfg.transparent_bg else (100, 116, 139, 255)
    _draw_centered_text(cd, "ÖN GÖRÜNÜM", 270, 578, lbl_font, lbl_color)
    _draw_centered_text(cd, "SIRT GÖRÜNÜMÜ", 810, 578, lbl_font, lbl_color)
    return canvas


def image_to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()