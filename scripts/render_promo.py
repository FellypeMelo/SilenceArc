"""Renders SilenceArc GitHub launch promo MP4 (60fps, real before/after GPU audio)
and optimized README GIF using Pillow + NumPy + FFmpeg."""
from pathlib import Path
import math
import subprocess
import wave
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
W, H, FPS = 1280, 720, 60
SR = 48000

# Dynamic timeline filled from user_fan.wav duration in main()
HOOK_END = 2.2
DEMO_START = 2.2
SWITCH_T = 8.08
DEMO_END = 14.17
STATS_START = DEMO_END
STATS_END = STATS_START + 3.0
OUTRO_START = STATS_END
DUR = OUTRO_START + 2.0
FRAMES = int(FPS * DUR)
PAUSE_RED_DB = 29.0
LO_RED_DB = 20.0
GPU_MS_TXT = "0,29 ms"

F_SEMI = r"C:\Windows\Fonts\seguisb.ttf"
F_REG = r"C:\Windows\Fonts\segoeui.ttf"

BG = (11, 14, 20)
CARD = (18, 23, 34)
INPUT = (25, 32, 46)
BORDER = (52, 70, 102)
BLUE = (0, 136, 255)
BLUE_L = (56, 172, 255)
GREEN = (31, 209, 122)
AMBER = (245, 160, 48)
CORAL = (240, 88, 92)
TEXT = (241, 245, 249)
MUTED = (138, 153, 178)

def font(size, bold=False):
    return ImageFont.truetype(F_SEMI if bold else F_REG, size)

F_H1 = font(78, True)
F_H2 = font(34, True)
F_H3 = font(26, True)
F_STAT = font(62, True)
F_BODY = font(21, False)
F_UI = font(18, False)
F_UI_B = font(19, True)
F_SM = font(15, False)
F_SM_B = font(15, True)

def clamp(x, a=0.0, b=1.0):
    return a if x < a else (b if x > b else x)

def ease_out(t):
    t = clamp(t)
    return 1.0 - (1.0 - t) ** 3

def ease_spring(t):
    t = clamp(t)
    if t == 0 or t == 1:
        return t
    return 1.0 - math.exp(-7.0 * t) * math.cos(9.5 * t)

def lerp(a, b, t):
    return a + (b - a) * t

def lerp_col(c1, c2, t):
    t = clamp(t)
    return tuple(int(round(lerp(c1[i], c2[i], t))) for i in range(len(c1)))

def load_wav(path):
    with wave.open(str(path), "rb") as w:
        ch = w.getnchannels()
        sr = w.getframerate()
        raw = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        if ch > 1:
            raw = raw.reshape(-1, ch).mean(axis=1)
        return raw, sr

def analyze_fan_clip(noisy, clean, delay=1440):
    """Find natural mid-clip pause timestamp and honest dB reduction metrics."""
    b = int(0.25 * SR)
    n = min(len(noisy), len(clean) - delay)
    rows = []
    for i in range(0, n - b + 1, b):
        rr = 20.0 * math.log10(max(float(np.sqrt(np.mean(noisy[i:i + b] ** 2))), 1e-12))
        cc = 20.0 * math.log10(max(float(np.sqrt(np.mean(clean[i + delay:i + delay + b] ** 2))), 1e-12))
        rows.append((i / SR, (i + b) / SR, rr, cc))
    raw_dbs = np.array([r[2] for r in rows])
    cln_dbs = np.array([r[3] for r in rows])
    q25 = np.percentile(raw_dbs, 25)
    quiet_mask = raw_dbs <= q25
    pause_red_db = float(raw_dbs[quiet_mask].mean() - cln_dbs[quiet_mask].mean())

    mid = [r for r in rows if 3.5 <= r[0] <= 7.5]
    if mid:
        best = max(mid, key=lambda r: r[2] - r[3])
        pause_t = 0.5 * (best[0] + best[1])
    else:
        pause_t = (len(noisy) / SR) * 0.45
    return pause_t, pause_red_db

def save_wav_mono16(path, samples):
    pcm = (np.clip(samples, -0.96, 0.96) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())

def build_audio(noisy_path, clean_path, out_wav, ab_wav, pause_t):
    noisy, _ = load_wav(noisy_path)
    clean, _ = load_wav(clean_path)
    max_n = int(13.0 * SR)
    n = min(len(noisy), len(clean), max_n)
    noisy = noisy[:n].copy()
    clean = clean[:n].copy()

    # Exact SAME scalar gain for both raw & clean so the fan drop is 100% honest!
    peak = max(float(np.max(np.abs(noisy))), float(np.max(np.abs(clean))), 1e-4)
    gain = min(4.0, 0.85 / peak)
    n_seg = noisy * gain
    c_seg = clean * gain

    # Soft 40 ms crossfade right at the natural pause timestamp
    xf = int(0.04 * SR)
    cut = int(clamp(pause_t, 0.5, (n / SR) - 0.5) * SR)
    cut = min(cut, max(0, n - xf))
    mix = np.zeros(n, dtype=np.float32)
    mix[:cut] = n_seg[:cut]
    fade = np.linspace(0.0, 1.0, xf, dtype=np.float32)
    mix[cut:cut + xf] = n_seg[cut:cut + xf] * (1.0 - fade) + c_seg[cut:cut + xf] * fade
    mix[cut + xf:] = c_seg[cut + xf:]

    # Save standalone honest A/B WAV (no UI pings) for direct listening
    save_wav_mono16(ab_wav, mix)

    # Embed into full video timeline
    total_n = int(SR * DUR)
    audio = np.zeros(total_n, dtype=np.float32)
    s_on = int(DEMO_START * SR)
    s_sw = int(SWITCH_T * SR)
    ef = int(0.12 * SR)
    vid_mix = mix.copy()
    if len(vid_mix) > 2 * ef:
        vid_mix[:ef] *= np.linspace(0.0, 1.0, ef, dtype=np.float32)
        vid_mix[-ef:] *= np.linspace(1.0, 0.0, ef, dtype=np.float32)
    end_idx = min(total_n, s_on + len(vid_mix))
    audio[s_on:end_idx] = vid_mix[:end_idx - s_on]

    # Crisp click + soft harmonic chime at toggle click (SWITCH_T)
    tc = np.arange(int(0.18 * SR), dtype=np.float32) / SR
    click = 0.20 * np.exp(-tc * 90.0) * np.sin(2 * math.pi * 1200 * tc)
    chime = 0.12 * np.exp(-tc * 14.0) * (np.sin(2 * math.pi * 880 * tc) + 0.5 * np.sin(2 * math.pi * 1320 * tc))
    if s_sw + len(tc) <= total_n:
        audio[s_sw:s_sw + len(tc)] += click + chime

    # Soft intro & benchmark whoosh pings
    for t_ping, freq in [(0.15, 330.0), (STATS_START + 0.05, 523.25), (OUTRO_START + 0.05, 659.25)]:
        idx = int(t_ping * SR)
        tp = np.arange(int(0.35 * SR), dtype=np.float32) / SR
        if idx + len(tp) <= total_n:
            ping = 0.08 * np.exp(-tp * 9.0) * np.sin(2 * math.pi * freq * tp)
            audio[idx:idx + len(tp)] += ping

    save_wav_mono16(out_wav, audio)
    return n_seg, c_seg, gain

def make_bg():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    # Subtle Intel Arc radial glow top-left + bottom-right
    d1 = ((xx - W * 0.28) / 560.0) ** 2 + ((yy - H * 0.30) / 420.0) ** 2
    d2 = ((xx - W * 0.78) / 520.0) ** 2 + ((yy - H * 0.76) / 380.0) ** 2
    g1 = np.exp(-d1 * 1.4)
    g2 = np.exp(-d2 * 1.6)
    arr = np.zeros((H, W, 3), dtype=np.float32)
    arr[:, :, 0] = BG[0] + 6 * g1 + 4 * g2
    arr[:, :, 1] = BG[1] + 28 * g1 + 22 * g2
    arr[:, :, 2] = BG[2] + 58 * g1 + 36 * g2
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
    # Faint architectural grid
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    for x in range(0, W, 64):
        od.line([(x, 0), (x, H)], fill=(120, 160, 220, 12), width=1)
    for y in range(0, H, 64):
        od.line([(0, y), (W, y)], fill=(120, 160, 220, 12), width=1)
    return Image.alpha_composite(img, ov)

BASE_BG = make_bg()

def center_text(d, y, txt, f, col, cx=W // 2):
    bb = d.textbbox((0, 0), txt, font=f)
    d.text((cx - (bb[2] - bb[0]) // 2, y), txt, font=f, fill=col)

def draw_pill(d, cx, y, txt, f, bg, fg, pad_x=22, h=40):
    bb = d.textbbox((0, 0), txt, font=f)
    tw = bb[2] - bb[0]
    x0 = cx - tw // 2 - pad_x
    x1 = cx + tw // 2 + pad_x
    d.rounded_rectangle([x0, y, x1, y + h], radius=h // 2, fill=bg, outline=BORDER, width=1)
    d.text((cx - tw // 2, y + (h - (bb[3] - bb[1])) // 2 - bb[1]), txt, font=f, fill=fg)

def draw_cursor(d, x, y, clicking=0.0):
    if clicking > 0.01:
        r = int(12 + (1.0 - clicking) * 34)
        a = int(200 * clicking)
        d.ellipse([x - r, y - r, x + r, y + r], outline=(GREEN[0], GREEN[1], GREEN[2], a), width=3)
    pts = [(x, y), (x, y + 26), (x + 7, y + 20), (x + 12, y + 30), (x + 16, y + 28), (x + 11, y + 18), (x + 19, y + 18)]
    d.polygon(pts, fill=(255, 255, 255, 255), outline=(10, 12, 18, 255))

def render_scene_hook(d, t):
    p = ease_spring(t / 0.9)
    p2 = ease_out((t - 0.35) / 0.7)
    p3 = ease_out((t - 0.75) / 0.6)
    alpha = int(255 * (1.0 - ease_out((t - (HOOK_END - 0.35)) / 0.35)))
    y_off = int((1.0 - p) * 45)
    draw_pill(d, W // 2, 200 + y_off, "RTX VOICE PARA INTEL ARC", F_SM_B, (0, 62, 128, int(220 * p2 * alpha / 255)), (170, 220, 255, alpha), 24, 38)
    center_text(d, 268 + y_off, "SilenceArc", F_H1, (*TEXT, alpha))
    center_text(d, 376 + int((1 - p2) * 18), "Voz cristalina em tempo real na sua GPU.", F_H2, (*MUTED, int(alpha * p2)))
    center_text(d, 444 + int((1 - p3) * 14), "0,26 ms por frame   ·   106 MB VRAM   ·   Open Source", F_BODY, (*BLUE_L, int(alpha * p3)))

def render_scene_demo(d, t, n_env, c_env):
    local = t - DEMO_START
    span = max(0.1, DEMO_END - DEMO_START)
    enter = ease_out(local / 0.55)
    leave = 1.0 - ease_out((t - (DEMO_END - 0.35)) / 0.35)
    a = int(255 * enter * leave)
    is_on = t >= SWITCH_T
    sw_t = ease_out((t - SWITCH_T) / 0.22) if is_on else 0.0

    # Left: SilenceArc redesigned UI card replica
    ux, uy, uw, uh = 82, 92 + int((1.0 - enter) * 32), 410, 536
    d.rounded_rectangle([ux, uy, ux + uw, uy + uh], radius=22, fill=(*CARD, int(248 * enter * leave)), outline=(*BORDER, int(190 * enter * leave)), width=2)
    # Mini header
    d.text((ux + 28, uy + 24), "SilenceArc", font=F_H3, fill=(*TEXT, a))
    d.ellipse([ux + uw - 122, uy + 33, ux + uw - 112, uy + 43], fill=(*GREEN, a))
    d.text((ux + uw - 104, uy + 28), "Intel Arc", font=F_SM, fill=(*MUTED, a))
    d.text((ux + 28, uy + 56), "Voz limpa em tempo real", font=F_SM, fill=(*MUTED, a))

    # Microfone virtual pill
    d.rounded_rectangle([ux + 24, uy + 94, ux + uw - 24, uy + 148], radius=12, fill=(*INPUT, a), outline=(*BORDER, int(120 * enter * leave)))
    d.ellipse([ux + 40, uy + 115, ux + 50, uy + 125], fill=(*GREEN, a))
    d.text((ux + 60, uy + 104), "Microfone virtual pronto", font=F_SM_B, fill=(*TEXT, a))
    d.text((ux + 60, uy + 124), "CABLE Output ativo no Discord / OBS", font=F_SM, fill=(*MUTED, a))

    # Main card inner
    cy0 = uy + 168
    d.rounded_rectangle([ux + 24, cy0, ux + uw - 24, uy + uh - 24], radius=14, fill=(14, 18, 28, a), outline=(*BORDER, int(140 * enter * leave)))
    d.text((ux + 44, cy0 + 20), "Seu microfone", font=F_UI_B, fill=(*TEXT, a))

    # Animated toggle switch
    tx, ty, tw, th = ux + uw - 98, cy0 + 18, 52, 26
    tcol = lerp_col((58, 66, 84), GREEN, sw_t)
    d.rounded_rectangle([tx, ty, tx + tw, ty + th], radius=13, fill=(*tcol, a))
    kx = lerp(tx + 13, tx + tw - 13, sw_t)
    d.ellipse([kx - 9, ty + 4, kx + 9, ty + 22], fill=(255, 255, 255, a))

    # Dropdown
    d.rounded_rectangle([ux + 44, cy0 + 58, ux + uw - 44, cy0 + 96], radius=9, fill=(*INPUT, a))
    d.text((ux + 58, cy0 + 67), "Headset Microfone", font=F_UI, fill=(*TEXT, a))

    # Presets row
    p_names = ["Suave", "Equilibrado", "Forte"]
    pw = (uw - 88 - 16) // 3
    for i, pn in enumerate(p_names):
        px = ux + 44 + i * (pw + 8)
        d.rounded_rectangle([px, cy0 + 114, px + pw, cy0 + 148], radius=8, fill=(*(BLUE if i == 1 else INPUT), a))
        bb = d.textbbox((0, 0), pn, font=F_SM_B)
        d.text((px + (pw - (bb[2] - bb[0])) // 2, cy0 + 122), pn, font=F_SM_B, fill=(*TEXT, a))

    # Sliders (zero jargon!)
    for idx, (lbl, val_txt, pct) in enumerate([
        ("Redução de ruído", "40%", 0.40),
        ("Volume da entrada", "+50%", 0.25),
        ("Amplificador de voz", "+50%", 0.25),
    ]):
        sy = cy0 + 162 + idx * 43
        d.text((ux + 44, sy), lbl, font=F_SM, fill=(*TEXT, a))
        vb = d.textbbox((0, 0), val_txt, font=F_SM_B)
        d.text((ux + uw - 44 - (vb[2] - vb[0]), sy), val_txt, font=F_SM_B, fill=(*BLUE_L, a))
        d.rounded_rectangle([ux + 44, sy + 24, ux + uw - 44, sy + 30], radius=3, fill=(*INPUT, a))
        sx_end = ux + 44 + int((uw - 88) * pct)
        d.rounded_rectangle([ux + 44, sy + 24, sx_end, sy + 30], radius=3, fill=(*BLUE, a))
        d.ellipse([sx_end - 7, sy + 20, sx_end + 7, sy + 34], fill=(*BLUE_L, a))

    # Voice meter inside UI card
    pos_idx = int(clamp(local / span) * (len(n_env) - 1))
    lvl = lerp(n_env[pos_idx], c_env[pos_idx], sw_t) * 2.2
    lvl = clamp(lvl, 0.06, 0.96)
    my = cy0 + 322
    d.text((ux + 44, my - 21), "Sua voz agora", font=F_SM, fill=(*MUTED, a))
    d.rounded_rectangle([ux + 44, my, ux + uw - 44, my + 12], radius=6, fill=(*INPUT, a))
    mcol = lerp_col(AMBER, GREEN, sw_t)
    d.rounded_rectangle([ux + 44, my, ux + 44 + int((uw - 88) * lvl), my + 12], radius=6, fill=(*mcol, a))

    # Right side: REAL waveform comparison
    rx, ry, rw, rh = 550, 152 + int((1.0 - enter) * 28), 652, 416
    d.rounded_rectangle([rx, ry, rx + rw, ry + rh], radius=22, fill=(*CARD, int(235 * enter * leave)), outline=(*lerp_col(CORAL, GREEN, sw_t), int(180 * enter * leave)), width=2)

    badge_txt = "DEPOIS  ·  Intel Arc B580 (GPU)" if is_on else "ANTES  ·  Microfone com ruído"
    badge_bg = (16, 72, 46, a) if is_on else (96, 36, 38, a)
    badge_fg = (*GREEN, a) if is_on else (255, 165, 165, a)
    btb = d.textbbox((0, 0), badge_txt, font=F_SM_B)
    d.rounded_rectangle([rx + 32, ry + 28, rx + 32 + (btb[2] - btb[0]) + 36, ry + 66], radius=19, fill=badge_bg)
    d.text((rx + 50, ry + 38), badge_txt, font=F_SM_B, fill=badge_fg)
    d.text((rx + 32, ry + 86), "Áudio real processado na Arc B580", font=F_H3, fill=(*TEXT, a))
    d.text((rx + 32, ry + 122), "Áudio limpo na GPU — silêncio entre falas." if is_on else "Clique no botão ao lado para ouvir a diferença.", font=F_BODY, fill=(*MUTED, a))

    # 56 real waveform bars driven by the actual WAV envelope
    nb = 56
    bx0, bw_tot, bar_cy = rx + 32, rw - 64, ry + 266
    step = bw_tot / nb
    for i in range(nb):
        e_idx = int(clamp((pos_idx - (nb - 1 - i) * 2) / max(1, len(n_env) - 1)) * (len(n_env) - 1))
        val_n = n_env[e_idx]
        val_c = c_env[e_idx]
        val = lerp(val_n, val_c, sw_t)
        bh = max(5, int(min(1.0, val * 2.1) * 86))
        x0 = int(bx0 + i * step)
        col = lerp_col(CORAL, lerp_col(BLUE_L, GREEN, i / nb), sw_t)
        d.rounded_rectangle([x0, bar_cy - bh, x0 + int(step * 0.62), bar_cy + bh], radius=4, fill=(*col, a))

    # Bottom caption
    stat = (f"Ventilador reduzido em -{PAUSE_RED_DB:.1f} dB  |  GPU Arc B580 em {GPU_MS_TXT}"
            if is_on else "Sinal bruto: microfone real + ventilador (48 kHz)")
    d.text((rx + 32, ry + rh - 44), stat, font=F_SM_B, fill=(*(GREEN if is_on else AMBER), a))

    # Smooth spring cursor gliding to click toggle switch at SWITCH_T
    if (SWITCH_T - 1.2) <= t <= (SWITCH_T + 1.2):
        if t < SWITCH_T:
            cp = ease_out((t - (SWITCH_T - 1.2)) / 1.05)
            cx = lerp(rx + 280, tx + tw // 2, cp)
            cy = lerp(ry + 250, ty + th // 2, cp)
            clk = 0.0
        else:
            cp = ease_out((t - (SWITCH_T + 0.35)) / 0.75)
            cx = lerp(tx + tw // 2, tx + tw + 95, cp)
            cy = lerp(ty + th // 2, ty + 80, cp)
            clk = clamp(1.0 - (t - SWITCH_T) / 0.45)
        draw_cursor(d, cx, cy, clk)

def render_scene_stats(d, t):
    local = t - STATS_START
    leave = 1.0 - ease_out((t - (STATS_END - 0.35)) / 0.35)
    a_hd = int(255 * ease_out(local / 0.4) * leave)
    center_text(d, 118, "Feito para Intel Arc. Testado ao extremo.", F_H2, (*TEXT, a_hd))
    center_text(d, 168, "Resultados reais medidos na Arc B580 (Level-Zero V2 + SYCL Command Graph)", F_BODY, (*MUTED, a_hd))

    cards = [
        ("15×", "Mais rápido", "0,26 ms por frame  ·  p99 0,35 ms", BLUE_L),
        ("106 MB", "VRAM real", "Menos de 0,9% da Arc B580", GREEN),
        ("18 / 18", "Testes E2E", "0 warnings  ·  60k frames soak", AMBER),
    ]
    cw, ch, gap = 340, 270, 36
    x_start = (W - (3 * cw + 2 * gap)) // 2
    for i, (big, title, sub, col) in enumerate(cards):
        p = ease_spring((local - 0.15 - i * 0.16) / 0.75)
        a = int(255 * clamp(p) * leave)
        x = x_start + i * (cw + gap)
        y = 258 + int((1.0 - p) * 55)
        d.rounded_rectangle([x, y, x + cw, y + ch], radius=22, fill=(*CARD, a), outline=(*col, int(170 * clamp(p) * leave)), width=2)
        center_text(d, y + 54, big, F_STAT, (*col, a), x + cw // 2)
        center_text(d, y + 144, title, F_H3, (*TEXT, a), x + cw // 2)
        center_text(d, y + 194, sub, F_SM, (*MUTED, a), x + cw // 2)

def render_scene_outro(d, t):
    local = t - OUTRO_START
    p = ease_spring(local / 0.7)
    p2 = ease_out((local - 0.25) / 0.6)
    a = int(255 * clamp(p))
    center_text(d, 224 + int((1.0 - p) * 35), "SilenceArc", F_H1, (*TEXT, a))
    center_text(d, 326, "Supressão de ruído nativa para Intel Arc.", F_H2, (*MUTED, int(255 * p2)))
    draw_pill(d, W // 2, 408, "github.com/FellypeMelo/SilenceArc", F_BODY, (0, 108, 220, int(240 * p2)), (255, 255, 255, int(255 * p2)), 34, 54)
    center_text(d, 490, "Open Source  ·  Apache 2.0  ·  Windows + VB-Cable em 1 clique", F_SM, (*MUTED, int(255 * p2)))

def env_curve(samples, nb_points):
    chunk = max(1, len(samples) // nb_points)
    out = []
    for i in range(nb_points):
        s = samples[i * chunk:(i + 1) * chunk]
        out.append(float(np.sqrt(np.mean(s * s))) if len(s) else 0.0)
    mx = max(max(out), 1e-5)
    return [min(1.0, v / mx) for v in out]

def main():
    global HOOK_END, DEMO_START, SWITCH_T, DEMO_END, STATS_START, STATS_END, OUTRO_START, DUR, FRAMES, PAUSE_RED_DB
    media = ROOT / "docs" / "media"
    media.mkdir(parents=True, exist_ok=True)
    noisy_p = ROOT / "tests" / "samples" / "user_fan.wav"
    clean_p = ROOT / "tests" / "samples" / "user_fan_clean.wav"
    ab_p = ROOT / "tests" / "samples" / "user_fan_ab.wav"
    audio_p = ROOT / "build" / "promo_audio.wav"
    mp4_p = media / "silencearc_launch.mp4"
    gif_p = media / "silencearc_demo.gif"

    noisy_raw, _ = load_wav(noisy_p)
    clean_raw, _ = load_wav(clean_p)
    audio_dur = min(13.0, min(len(noisy_raw), len(clean_raw)) / SR)
    pause_t, PAUSE_RED_DB = analyze_fan_clip(noisy_raw, clean_raw)

    HOOK_END = 2.2
    DEMO_START = 2.2
    DEMO_END = round(DEMO_START + audio_dur, 2)
    SWITCH_T = round(DEMO_START + pause_t, 2)
    STATS_START = DEMO_END
    STATS_END = round(STATS_START + 3.0, 2)
    OUTRO_START = STATS_END
    DUR = round(OUTRO_START + 2.0, 2)
    FRAMES = int(FPS * DUR)

    n_seg, c_seg, gain = build_audio(noisy_p, clean_p, audio_p, ab_p, pause_t)
    print(f"[AUDIO] dur={audio_dur:.2f}s pause_t={pause_t:.2f}s switch_t={SWITCH_T:.2f}s pause_red={PAUSE_RED_DB:.2f} dB shared_gain={gain:.3f}x total_dur={DUR:.2f}s")

    n_pts = 480
    n_env = env_curve(n_seg, n_pts)
    # Normalize clean relative to noisy so the drop in noise floor is visually honest!
    chunk = max(1, len(n_seg) // n_pts)
    mx_n = max(float(np.sqrt(np.mean(n_seg[i * chunk:(i + 1) * chunk] ** 2))) for i in range(n_pts))
    c_env = [min(1.0, float(np.sqrt(np.mean(c_seg[i * chunk:(i + 1) * chunk] ** 2))) / max(mx_n, 1e-5)) for i in range(n_pts)]

    ff = subprocess.Popen([
        "ffmpeg", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-i", str(audio_p),
        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart",
        str(mp4_p),
    ], stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    for fi in range(FRAMES):
        t = fi / FPS
        frame = BASE_BG.copy()
        d = ImageDraw.Draw(frame, "RGBA")
        if t < HOOK_END + 0.05:
            render_scene_hook(d, t)
        elif t < DEMO_END + 0.05:
            render_scene_demo(d, t, n_env, c_env)
        elif t < STATS_END + 0.05:
            render_scene_stats(d, t)
        else:
            render_scene_outro(d, t)
        ff.stdin.write(frame.tobytes())

    ff.stdin.close()
    rc = ff.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg mp4 failed with {rc}")

    # Optimized GitHub README GIF (palettegen + paletteuse, 800px, 18fps)
    subprocess.run([
        "ffmpeg", "-y", "-i", str(mp4_p),
        "-vf", "fps=18,scale=800:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=128[p];[s1][p]paletteuse=dither=bayer",
        str(gif_p),
    ], check=True, stderr=subprocess.DEVNULL)

    print(f"[OK] AB WAV: {ab_p} ({ab_p.stat().st_size / 1024:.1f} KB)")
    print(f"[OK] MP4: {mp4_p} ({mp4_p.stat().st_size / 1024 / 1024:.2f} MB)")
    print(f"[OK] GIF: {gif_p} ({gif_p.stat().st_size / 1024 / 1024:.2f} MB)")

if __name__ == "__main__":
    main()
