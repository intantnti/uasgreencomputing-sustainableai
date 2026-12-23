import io
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "model"
SAMPLES_DIR = BASE_DIR / "samples" if (BASE_DIR / "samples").exists() else (DATA_DIR / "samples")

ZONES_PATH = DATA_DIR / "zones.csv"
TEMP_PATH = DATA_DIR / "temperature_change.csv"
TFLITE_PATH = MODEL_DIR / "coral_mobilenetv2.tflite"
LABELS_PATH = MODEL_DIR / "labels.json"

st.set_page_config(
    page_title="CoralGuard — Smart Coral Reef Conservation",
    page_icon="🪸",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .hero-card {
            background: linear-gradient(120deg, #0f4c5c 0%, #0e7490 55%, #1d9a8c 100%);
            padding: 1.35rem 1.6rem;
            border-radius: 14px;
            color: #ffffff;
            margin-bottom: 1.1rem;
            box-shadow: 0 8px 24px rgba(15, 76, 92, 0.14);
        }
        .hero-card h1 {
            margin: 0 0 0.25rem 0;
            font-size: 1.7rem;
            color: #ffffff;
        }
        .hero-card p {
            margin: 0;
            font-size: 0.95rem;
            opacity: 0.92;
        }
        .kpi-card {
            background: #ffffff;
            border: 1px solid #d6e6ec;
            border-left: 5px solid #0e7490;
            border-radius: 12px;
            padding: 0.9rem 1.1rem;
        }
        .kpi-label {
            font-size: 0.8rem;
            color: #475569;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        .kpi-value {
            font-size: 1.55rem;
            font-weight: 700;
            color: #0f172a;
            margin-top: 0.15rem;
        }
        .status-pill {
            display: inline-block;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
        }
        .pill-ok { background: #dcfce7; color: #166534; }
        .pill-warn { background: #fef3c7; color: #92400e; }
        .pill-alert { background: #fee2e2; color: #991b1b; }

        /* Sidebar ocean teal */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0b3c49 0%, #0e7490 65%, #136f63 100%);
            border-right: 1px solid rgba(255, 255, 255, 0.12);
        }
        section[data-testid="stSidebar"] * {
            color: #f1f5f9;
        }
        section[data-testid="stSidebar"] hr {
            border-color: rgba(255, 255, 255, 0.18);
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] {
            gap: 0.35rem;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label {
            background: rgba(255, 255, 255, 0.08);
            border: 1px solid rgba(255, 255, 255, 0.14);
            border-radius: 10px;
            padding: 0.55rem 0.8rem;
            margin: 0;
            cursor: pointer;
            transition: all 0.18s ease;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
            background: rgba(255, 255, 255, 0.18);
            transform: translateX(2px);
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child {
            display: none;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
            background: #ffffff;
            border-color: #ffffff;
            box-shadow: 0 4px 14px rgba(0, 0, 0, 0.16);
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) * {
            color: #0b3c49 !important;
            font-weight: 700;
        }
        .model-badge {
            background: rgba(255, 255, 255, 0.12);
            border: 1px solid rgba(167, 243, 208, 0.45);
            border-radius: 12px;
            padding: 0.75rem 0.9rem;
            font-size: 0.85rem;
            line-height: 1.45;
        }
        .model-badge strong {
            display: block;
            color: #a7f3d0;
            font-size: 0.76rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.15rem;
        }
        .model-badge.warn {
            border-color: rgba(253, 230, 138, 0.55);
        }
        .model-badge.warn strong {
            color: #fde68a;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def load_initial_zones() -> pd.DataFrame:
    if ZONES_PATH.exists():
        df = pd.read_csv(ZONES_PATH)
        df.columns = [c.strip() for c in df.columns]
        return df.drop_duplicates(subset=["Zona", "Tanggal"], keep="last").reset_index(drop=True)

    return pd.DataFrame([
        {"Zona": "Zona A - Utara", "Suhu (°C)": 28.4, "pH": 8.12, "Kekeruhan (NTU)": 1.8, "Status": "Sehat", "Tanggal": "2026-12-20"},
        {"Zona": "Zona B - Timur", "Suhu (°C)": 29.8, "pH": 7.98, "Kekeruhan (NTU)": 3.2, "Status": "Waspada (Anomali)", "Tanggal": "2026-12-20"},
        {"Zona": "Zona C - Selatan", "Suhu (°C)": 31.1, "pH": 7.82, "Kekeruhan (NTU)": 4.9, "Status": "Peringatan Bleaching", "Tanggal": "2026-12-20"},
        {"Zona": "Zona D - Barat", "Suhu (°C)": 28.1, "pH": 8.15, "Kekeruhan (NTU)": 1.5, "Status": "Sehat", "Tanggal": "2026-12-20"},
        {"Zona": "Zona E - Tengah", "Suhu (°C)": 29.3, "pH": 8.02, "Kekeruhan (NTU)": 2.4, "Status": "Waspada (Anomali)", "Tanggal": "2026-12-20"},
    ])


@st.cache_data
def load_temperature_data(path_str: str) -> pd.DataFrame:
    df = pd.read_csv(path_str)
    df.columns = [c.strip() for c in df.columns]
    return df


if "zones" not in st.session_state:
    st.session_state.zones = load_initial_zones()


@st.cache_resource
def load_tflite_model():
    if not TFLITE_PATH.exists():
        return None, None, None

    interpreter = None
    try:
        from ai_edge_litert.interpreter import Interpreter
        interpreter = Interpreter(model_path=str(TFLITE_PATH))
    except Exception:
        try:
            import tensorflow as tf
            interpreter = tf.lite.Interpreter(model_path=str(TFLITE_PATH))
        except Exception:
            return None, None, None

    interpreter.allocate_tensors()
    labels = ["Healthy", "Bleached"]
    if LABELS_PATH.exists():
        loaded = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
        if isinstance(loaded, list) and loaded:
            labels = loaded

    size_mb = TFLITE_PATH.stat().st_size / (1024 * 1024)
    return interpreter, labels, size_mb


def classify_coral(img: Image.Image):
    interpreter, labels, size_mb = load_tflite_model()
    start = time.perf_counter()

    if interpreter is not None:
        in_det = interpreter.get_input_details()[0]
        out_det = interpreter.get_output_details()[0]
        _, h, w, _ = in_det["shape"]

        resized = img.convert("RGB").resize((w, h))
        arr = np.asarray(resized, dtype=np.float32)

        if in_det["dtype"] == np.uint8:
            scale, zero_point = in_det["quantization"]
            x = np.clip(arr / max(scale, 1e-6) + zero_point, 0, 255).astype(np.uint8)
            x = np.expand_dims(x, axis=0)
        else:
            x = np.expand_dims(arr, axis=0).astype(np.float32)

        interpreter.set_tensor(in_det["index"], x)
        interpreter.invoke()
        preds = interpreter.get_tensor(out_det["index"])[0].astype(np.float32)

        if out_det["dtype"] == np.uint8:
            scale, zero_point = out_det["quantization"]
            preds = (preds - zero_point) * scale

        probs = np.clip(preds, 0.0, 1.0)
        if probs.sum() > 0:
            probs = probs / probs.sum()

        idx = int(np.argmax(probs))
        label = labels[idx] if idx < len(labels) else f"Kelas {idx}"
        conf = float(probs[idx])
        mode = f"TFLite ({TFLITE_PATH.name})"
    else:
        small = img.convert("RGB").resize((128, 128))
        arr = np.asarray(small, dtype=np.float32) / 255.0
        brightness = float(arr.mean(axis=2).mean())
        saturation = float((arr.max(axis=2) - arr.min(axis=2)).mean())
        if brightness > 0.68 and saturation < 0.22:
            probs = np.array([0.2, 0.8], dtype=np.float32)
            label = "Bleached"
        else:
            probs = np.array([0.85, 0.15], dtype=np.float32)
            label = "Healthy"
        labels = ["Healthy", "Bleached"]
        conf = float(np.max(probs))
        mode = "Fallback Heuristic"
        size_mb = None

    elapsed_ms = (time.perf_counter() - start) * 1000
    action = (
        "Prioritaskan verifikasi penyelam & cek anomali suhu/pH zona terkait."
        if "bleach" in label.lower() or "putih" in label.lower()
        else "Pertahankan pemantauan berkala dan catat kondisi sebagai baseline."
    )
    prob_map = {
        (labels[i] if i < len(labels) else f"Kelas {i}"): float(probs[i])
        for i in range(len(probs))
    }
    return label, conf, action, elapsed_ms, mode, size_mb, prob_map


def render_kpi(col, label, value, border_color="#0e7490"):
    col.markdown(
        f"""
        <div class="kpi-card" style="border-left-color:{border_color};">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _escape_pdf_text(text: str) -> str:
    safe = str(text).encode("latin-1", errors="replace").decode("latin-1")
    return safe.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _lines_to_pdf_bytes(lines: list[str]) -> bytes:
    per_page = 42
    pages = [lines[i : i + per_page] for i in range(0, len(lines), per_page)] or [lines]

    objects: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    catalog_id = add_obj(b"")
    pages_id = add_obj(b"")
    font_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>")

    page_ids: list[int] = []
    for page_lines in pages:
        stream_cmds = ["BT", "/F1 9 Tf", "40 755 Td", "14 TL"]
        for idx, line in enumerate(page_lines):
            esc = _escape_pdf_text(line)
            stream_cmds.append(f"({esc}) Tj" if idx == 0 else f"T* ({esc}) Tj")
        stream_cmds.append("ET")
        stream_bytes = "\n".join(stream_cmds).encode("latin-1", errors="replace")

        content_id = add_obj(
            f"<< /Length {len(stream_bytes)} >>\nstream\n".encode("latin-1")
            + stream_bytes
            + b"\nendstream"
        )
        page_id = add_obj(
            f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> "
            f"/Contents {content_id} 0 R >>".encode("latin-1")
        )
        page_ids.append(page_id)

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[pages_id - 1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("latin-1")
    objects[catalog_id - 1] = f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode("latin-1")

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for i, obj in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf.extend(f"{i} 0 obj\n".encode("latin-1"))
        pdf.extend(obj)
        pdf.extend(b"\nendobj\n")

    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n".encode("latin-1"))
    pdf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))

    pdf.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "latin-1"
        )
    )
    return bytes(pdf)


def build_zones_pdf_bytes(df: pd.DataFrame) -> bytes:
    """Membuat laporan PDF 1.4 ringkasan zona tanpa dependensi pihak ketiga."""
    lines = [
        "CoralGuard - Ringkasan Data Zona Terumbu Karang",
        f"Total Zona: {len(df)} | Sehat: {(df['Status'] == 'Sehat').sum()} | "
        f"Waspada: {(df['Status'] == 'Waspada (Anomali)').sum()} | "
        f"Peringatan: {(df['Status'] == 'Peringatan Bleaching').sum()}",
        "-" * 92,
        f"{'Zona':<22} {'Suhu':>6} {'pH':>6} {'NTU':>6} {'Tanggal':<12} {'Status'}",
        "-" * 92,
    ]
    for _, r in df.iterrows():
        zona = str(r.get("Zona", ""))[:21]
        suhu = str(r.get("Suhu (°C)", ""))
        ph = str(r.get("pH", ""))
        ntu = str(r.get("Kekeruhan (NTU)", ""))
        tgl = str(r.get("Tanggal", ""))[:11]
        status = str(r.get("Status", ""))
        lines.append(f"{zona:<22} {suhu:>6} {ph:>6} {ntu:>6} {tgl:<12} {status}")
    return _lines_to_pdf_bytes(lines)


def build_green_ai_report_pdf_bytes(df: pd.DataFrame, tflite_size_str: str) -> bytes:
    """Membuat PDF laporan evaluasi Green AI + ringkasan zona tanpa library tambahan."""
    lines = [
        "CoralGuard - Laporan & Evaluasi Efisiensi Komputasi",
        "Arsitektur : MobileNetV2 TFLite",
        "Resolusi   : 128x128",
        f"Ukuran     : {tflite_size_str}",
        "Profil Daya: Rendah (Benchmark Colab ~6,15 ms)",
        "",
        "Catatan Green Computing & Tata Kelola:",
        "- Manfaat lingkungan: Deteksi dini bleaching, prioritas verifikasi lapangan.",
        "- Efisiensi komputasi: Transfer learning ringan, TFLite, resize input, cache.",
        "- Batasan: Tetap perlu verifikasi manusia; suhu makro belum paired per zona.",
        "",
        f"Ringkasan Zona (Total: {len(df)} | Sehat: {(df['Status'] == 'Sehat').sum()} | "
        f"Waspada: {(df['Status'] == 'Waspada (Anomali)').sum()} | "
        f"Peringatan: {(df['Status'] == 'Peringatan Bleaching').sum()})",
        "-" * 92,
        f"{'Zona':<22} {'Suhu':>6} {'pH':>6} {'NTU':>6} {'Tanggal':<12} {'Status'}",
        "-" * 92,
    ]
    for _, r in df.iterrows():
        zona = str(r.get("Zona", ""))[:21]
        suhu = str(r.get("Suhu (°C)", ""))
        ph = str(r.get("pH", ""))
        ntu = str(r.get("Kekeruhan (NTU)", ""))
        tgl = str(r.get("Tanggal", ""))[:11]
        status = str(r.get("Status", ""))
        lines.append(f"{zona:<22} {suhu:>6} {ph:>6} {ntu:>6} {tgl:<12} {status}")
    return _lines_to_pdf_bytes(lines)


# --- SIDEBAR ---
with st.sidebar:
    st.markdown(
        """
        <div style="padding:0.25rem 0 0.6rem 0;">
            <div style="font-size:1.35rem;font-weight:800;letter-spacing:-0.01em;">🪸 CoralGuard</div>
            <div style="font-size:0.82rem;color:#bae6fd;margin-top:0.15rem;">
                Green Computing &amp; Sustainable AI
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    menu = st.radio(
        "Navigasi",
        ["Dashboard", "Deteksi AI (Citra)", "Data & Grafik", "Laporan & Evaluasi Green AI"],
        label_visibility="collapsed",
    )

    st.divider()

    interp, _, sz = load_tflite_model()
    if interp is not None:
        st.markdown(
            f"""
            <div class="model-badge">
                <strong>Model Aktif</strong>
                TFLite • MobileNetV2<br>
                Ukuran: <b>{sz:.2f} MB</b>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div class="model-badge warn">
                <strong>Mode Cadangan</strong>
                Fallback Heuristic aktif
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div style="margin-top:1rem;font-size:0.75rem;color:#cbd5e1;opacity:0.85;">
            UAS • Smart Coral Reef Conservation
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown(
    """
    <div class="hero-card">
        <h1>🪸 CoralGuard — Smart Coral Reef Conservation</h1>
        <p>Pemantauan kesehatan terumbu karang berbasis AI ringan, data lingkungan, dan prinsip Green Computing.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- 1. DASHBOARD ---
if menu == "Dashboard":
    df = st.session_state.zones
    c1, c2, c3, c4 = st.columns(4)
    render_kpi(c1, "Area Terpantau", f"{len(df)} Zona", "#0e7490")
    render_kpi(c2, "Zona Sehat", f"{(df['Status'] == 'Sehat').sum()} Zona", "#16a34a")
    render_kpi(c3, "Titik Anomali", f"{(df['Status'] == 'Waspada (Anomali)').sum()} Zona", "#d97706")
    render_kpi(c4, "Peringatan Aktif", f"{(df['Status'] == 'Peringatan Bleaching').sum()} Zona", "#dc2626")

    st.markdown("### Status & Notifikasi Terkini")
    for _, row in df.iterrows():
        status = str(row["Status"])
        if "Peringatan" in status:
            pill_cls, icon = "pill-alert", "🚨"
        elif "Waspada" in status:
            pill_cls, icon = "pill-warn", "⚠️"
        else:
            pill_cls, icon = "pill-ok", "✅"
        st.markdown(
            f"""
            <div style="background:#fff;border:1px solid #e2e8f0;border-radius:10px;padding:0.65rem 1rem;margin-bottom:0.45rem;display:flex;justify-content:space-between;align-items:center;">
                <span>{icon} <strong>{row['Zona']}</strong> — Suhu {row['Suhu (°C)']}°C | pH {row['pH']} | NTU {row['Kekeruhan (NTU)']}</span>
                <span class="status-pill {pill_cls}">{status}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    hdr_col, dl_csv_col, dl_pdf_col = st.columns([6, 1.3, 1.3])
    with hdr_col:
        st.markdown("### Tabel Ringkasan Zona")
    with dl_csv_col:
        st.download_button(
            "⬇️ CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="ringkasan_zona_coralguard.csv",
            mime="text/csv",
            width="stretch",
        )
    with dl_pdf_col:
        st.download_button(
            "📄 PDF",
            data=build_zones_pdf_bytes(df),
            file_name="ringkasan_zona_coralguard.pdf",
            mime="application/pdf",
            width="stretch",
        )

    st.dataframe(df, width="stretch", hide_index=True)

# --- 2. DETEKSI AI ---
elif menu == "Deteksi AI (Citra)":
    st.markdown("### Klasifikasi Kesehatan Terumbu Karang")
    source_mode = st.radio("Sumber Citra", ["Sampel Lokal (samples/)", "Upload File"], horizontal=True)
    image = None

    if source_mode == "Upload File":
        uploaded = st.file_uploader("Unggah citra karang (JPG/PNG/WEBP)", type=["jpg", "jpeg", "png", "webp"])
        if uploaded is not None:
            image = Image.open(uploaded)
    else:
        sample_files = sorted(
            [p for p in SAMPLES_DIR.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
        ) if SAMPLES_DIR.exists() else []
        if sample_files:
            chosen = st.selectbox("Pilih sampel", sample_files, format_func=lambda p: p.name)
            image = Image.open(chosen)
        else:
            st.info("Belum ada gambar di folder `samples/`.")

    if image is not None:
        col1, col2 = st.columns([1.15, 1])
        with col1:
            st.image(image, caption="Citra Input", width="stretch")
        with col2:
            label, conf, action, ms, mode, size_mb, prob_map = classify_coral(image)
            st.markdown("#### Hasil Analisis")
            m1, m2, m3 = st.columns(3)
            m1.metric("Kondisi", label)
            m2.metric("Confidence", f"{conf * 100:.1f}%")
            m3.metric("Inferensi", f"{ms:.2f} ms")
            st.caption(f"Mode: {mode}" + (f" • Ukuran: {size_mb:.2f} MB" if size_mb else ""))

            for cls_name, p_val in prob_map.items():
                st.write(f"**{cls_name}** — {p_val * 100:.1f}%")
                st.progress(min(max(p_val, 0.0), 1.0))

            st.info(f"**Rekomendasi:** {action}")

# --- 3. DATA & GRAFIK ---
elif menu == "Data & Grafik":
    st.markdown("### Pengelolaan Data & Visualisasi Grafik")
    tab1, tab2 = st.tabs(["Zona Operasional (zones.csv)", "Tren Anomali Suhu (Konteks Iklim)"])

    with tab1:
        col_a, col_b = st.columns([2, 1])
        with col_a:
            with st.expander("Tambah / Perbarui Data Zona", expanded=False):
                with st.form("form_zona"):
                    nama = st.text_input("Nama Zona", placeholder="Contoh: Zona G - Barat Daya")
                    suhu = st.number_input("Suhu Air Laut (°C)", min_value=20.0, max_value=36.0, value=28.8, step=0.1)
                    ph = st.number_input("pH", min_value=6.5, max_value=9.0, value=8.08, step=0.01)
                    ntu = st.number_input("Kekeruhan (NTU)", min_value=0.0, max_value=20.0, value=2.1, step=0.1)
                    tgl = st.date_input("Tanggal")
                    simpan_disk = st.checkbox("Simpan juga ke data/zones.csv", value=True)
                    if st.form_submit_button("Simpan Zona") and nama.strip():
                        status = (
                            "Peringatan Bleaching" if (suhu >= 30.5 or ph < 7.9)
                            else "Waspada (Anomali)" if (suhu >= 29.2 or ph < 8.05)
                            else "Sehat"
                        )
                        new_row = pd.DataFrame([{
                            "Zona": nama.strip(), "Suhu (°C)": suhu, "pH": ph,
                            "Kekeruhan (NTU)": ntu, "Status": status, "Tanggal": str(tgl),
                        }])
                        updated = pd.concat([st.session_state.zones, new_row], ignore_index=True)
                        updated = updated.drop_duplicates(subset=["Zona", "Tanggal"], keep="last").reset_index(drop=True)
                        st.session_state.zones = updated
                        if simpan_disk:
                            updated.to_csv(ZONES_PATH, index=False)
                        st.rerun()

        with col_b:
            df_cur = st.session_state.zones
            if not df_cur.empty:
                target_del = st.selectbox("Hapus Zona", df_cur["Zona"].tolist())
                if st.button("Hapus Terpilih"):
                    updated = df_cur[df_cur["Zona"] != target_del].reset_index(drop=True)
                    st.session_state.zones = updated
                    if ZONES_PATH.exists():
                        updated.to_csv(ZONES_PATH, index=False)
                    st.rerun()

        df = st.session_state.zones
        if not df.empty:
            fig, ax = plt.subplots(figsize=(8.5, 3.4))
            colors = [
                "#dc2626" if "Peringatan" in str(s) else "#d97706" if "Waspada" in str(s) else "#0e7490"
                for s in df["Status"]
            ]
            ax.bar(df["Zona"], df["Suhu (°C)"], color=colors)
            ax.axhline(29.5, color="#334155", linestyle="--", linewidth=1.2, label="Ambang Waspada (29.5°C)")
            ax.set_ylabel("Suhu (°C)")
            ax.tick_params(axis="x", rotation=15)
            ax.legend()
            fig.tight_layout()
            st.pyplot(fig)
            st.dataframe(df, width="stretch", hide_index=True)

    with tab2:
        if TEMP_PATH.exists():
            tdf = load_temperature_data(str(TEMP_PATH))
            wilayah_list = sorted(tdf["wilayah"].dropna().unique().tolist())
            default_idx = wilayah_list.index("Indonesia") if "Indonesia" in wilayah_list else 0
            pilihan = st.selectbox("Pilih Wilayah / Negara", wilayah_list, index=default_idx)

            sub = tdf[tdf["wilayah"] == pilihan].sort_values("tahun")
            yr_min, yr_max = int(sub["tahun"].min()), int(sub["tahun"].max())
            if yr_min < yr_max:
                yr_range = st.slider("Rentang Tahun", yr_min, yr_max, (yr_min, yr_max))
                sub = sub[(sub["tahun"] >= yr_range[0]) & (sub["tahun"] <= yr_range[1])]

            st.line_chart(sub.set_index("tahun")[["perubahan_suhu_c"]])
            st.caption(f"Cakupan data {pilihan}: {yr_min}–{yr_max} (konteks iklim makro FAOSTAT, bukan sensor titik terumbu karang).")
        else:
            st.info("File `data/temperature_change.csv` belum ditemukan.")

# --- 4. LAPORAN & EVALUASI GREEN AI ---
elif menu == "Laporan & Evaluasi Green AI":
    st.markdown("### Laporan & Evaluasi Efisiensi Komputasi")
    df = st.session_state.zones
    _, _, size_mb = load_tflite_model()
    tflite_size_str = f"{size_mb:.2f} MB" if size_mb is not None else "Belum terdeteksi"

    eval_df = pd.DataFrame([
        {
            "Arsitektur": "MobileNetV2 TFLite",
            "Resolusi": "128×128",
            "Ukuran": tflite_size_str,
            "Profil Daya": "Rendah (Benchmark Colab ~6,15 ms)",
        },
    ])
    st.table(eval_df)

    st.markdown(
        """
        - **Manfaat lingkungan:** Mendukung deteksi dini *bleaching*, prioritas verifikasi lapangan, dan dokumentasi terpusat.
        - **Efisiensi komputasi:** *Transfer learning* ringan, konversi `.tflite`, *resize* input, dan *caching* model menekan memori serta latensi.
        - **Tata kelola & batasan:** Hasil AI tetap perlu verifikasi manusia; dataset suhu makro tidak dipasangkan langsung dengan koordinat tiap zona.
        """
    )

    buf = io.StringIO()
    df.to_csv(buf, index=False)
    report_pdf = build_green_ai_report_pdf_bytes(df, tflite_size_str)

    dl1, dl2, _ = st.columns([1.4, 1.4, 3.2])
    with dl1:
        st.download_button(
            "⬇️ Unduh Laporan (CSV)",
            data=buf.getvalue().encode("utf-8"),
            file_name="laporan_coral_reef_bersih.csv",
            mime="text/csv",
            width="stretch",
        )
    with dl2:
        st.download_button(
            "📄 Unduh Laporan (PDF)",
            data=report_pdf,
            file_name="laporan_evaluasi_green_ai_coralguard.pdf",
            mime="application/pdf",
            width="stretch",
        )