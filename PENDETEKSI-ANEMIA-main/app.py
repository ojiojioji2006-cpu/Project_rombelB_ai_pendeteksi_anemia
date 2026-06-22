import streamlit as st
import pandas as pd
import numpy as np
import cv2
import joblib
import os
from datetime import datetime
from io import BytesIO

# --- CONFIGURASI HALAMAN ---
st.set_page_config(page_title="ANEMIA-GUARD AI", layout="centered")

# --- SESSION STATE ---
if "step" not in st.session_state:
    st.session_state.step = 1
if "nama" not in st.session_state:
    st.session_state.nama = "Anonim"
if "nilai_kamera" not in st.session_state:
    st.session_state.nilai_kamera = 150
if "data" not in st.session_state:
    st.session_state.data = {}
if "hasil" not in st.session_state:
    st.session_state.hasil = None

# --- LOAD MODEL ---
model_path = "models/model.pkl"
model = joblib.load(model_path) if os.path.exists(model_path) else None
if model is None:
    st.warning("⚠️ Model AI belum tersedia. Jalankan `training.py` terlebih dahulu.")

# --- LOAD CASCADE ---
cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
face_cascade = cv2.CascadeClassifier(cascade_path)
if face_cascade.empty():
    st.error("❌ Haar Cascade gagal dimuat.")
    st.stop()

# --- FUNGSI NAVIGASI ---
def go(step):
    st.session_state.step = step

# === HEADER ===
st.markdown("<h1 style='text-align:center; color:#e74c3c;'>🩸 AI SCANNING ANEMIA </h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;'>Scanning Risiko Anemia dalam 3 Langkah Mudah</p>", unsafe_allow_html=True)
st.markdown("---")

col_nav = st.columns([1, 3, 1])
with col_nav[0]:
    if st.session_state.step > 1:
        if st.button("◀ Kembali", use_container_width=True):
            go(st.session_state.step - 1)

with col_nav[1]:
    st.markdown(f"<p style='text-align:center; font-weight:bold;'>Langkah {st.session_state.step} dari 3</p>", unsafe_allow_html=True)

with col_nav[2]:
    if st.session_state.step < 3:
        if st.button("Lanjut ▶", use_container_width=True):
            go(st.session_state.step + 1)

# ==============================
# LANGKAH 1: PEMINDAIAN WAJAH
# ==============================
if st.session_state.step == 1:
    st.header("📷 Langkah 1: Pemindaian Wajah")
    st.caption("Posisikan wajah Anda di tengah kamera, lalu ambil foto.")

    foto = st.camera_input("Ambil Foto Wajah")

    if foto:
        try:
            bytes_data = np.asarray(bytearray(foto.read()), dtype=np.uint8)
            img_bgr = cv2.imdecode(bytes_data, 1)
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

            gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

            img_with_box = img_bgr.copy()
            if len(faces) > 0:
                x, y, w, h = faces[0]
                cv2.rectangle(img_with_box, (x, y), (x+w, y+h), (0, 0, 255), 2)
                cv2.putText(img_with_box, "Wajah Terdeteksi", (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

                roi = img_rgb[y:y+h, x:x+w]
                r_mean = int(np.mean(roi[:, :, 0]))
                st.session_state.nilai_kamera = r_mean

                st.success(f"✅ Wajah terdeteksi! Indeks Kemerahan Kulit: {r_mean}")
                st.image(cv2.cvtColor(img_with_box, cv2.COLOR_BGR2RGB), caption="Wajah dengan Kotak Deteksi", width=300)
            else:
                st.warning("⚠️ Wajah tidak terdeteksi jelas.")
                st.session_state.nilai_kamera = int(np.mean(img_rgb[:, :, 0]))
                st.image(img_rgb, caption="Gambar Tanpa Deteksi", width=300)

        except Exception as e:
            st.error(f"Error memproses kamera: {e}")

# ==============================
# LANGKAH 2: PENGISIAN DATA (TATA LETAK RAPI: HR, CRT, SUHU SEJAJAR)
# ==============================
elif st.session_state.step == 2:
    st.header("📝 Langkah 2: Isi Data Pasien & Sensor")
    st.caption("Lengkapi informasi klinis dan parameter fisiologis untuk analisis akurat.")

    with st.form("form_data"):
        st.session_state.nama = st.text_input("Nama Pasien", value=st.session_state.nama)

        # Demografi
        col1, col2, col3 = st.columns(3)
        with col1:
            umur = st.number_input("Usia (tahun)", min_value=1, max_value=100, value=25)
            bb = st.number_input("Berat Badan (kg)", min_value=20.0, max_value=150.0, value=60.0)
        with col2:
            jk = st.selectbox("Jenis Kelamin", ["Laki-laki", "Perempuan"])
            tb = st.number_input("Tinggi Badan (cm)", min_value=100, max_value=200, value=165)
        with col3:
            hamil = st.selectbox("Status Kehamilan", ["Tidak", "Ya"])

        # Gejala
        st.caption("Gejala Klinis:")
        lelah = st.checkbox("Mudah lelah / lemas")
        pusing = st.checkbox("Sering pusing")
        sesak = st.checkbox("Ada sesak napas")
        debar = st.checkbox("Jantung berdebar")

        # Parameter Fisiologis — SEJAJAR DALAM 3 KOLOM
        st.caption("Parameter Klinis (Fisiologis):")
        col_hr, col_crt, col_suhu = st.columns(3)
        with col_hr:
            hr = st.slider("Heart Rate (BPM)", 50, 140, 80)
        with col_crt:
            crt = st.slider("Capillary Refill Time (CRT) (detik)", 0.0, 10.0, 1.0, step=0.1)
            st.caption("Normal: < 2 detik")
        with col_suhu:
            suhu = st.slider("Suhu Tubuh (°C)", 35.5, 40.0, 36.4, step=0.1)

        st.markdown("<small>💡 CRT: Tekan ujung jari hingga pucat, lepas, ukur waktu kembali merah.</small>", unsafe_allow_html=True)

        submitted = st.form_submit_button("✅ Simpan & Lanjut ke Hasil")
        if submitted:
            st.session_state.data = {
                "nama": st.session_state.nama,
                "umur": umur,
                "jk": jk,
                "hamil": hamil,
                "bb": bb,
                "tb": tb,
                "lelah": lelah,
                "pusing": pusing,
                "sesak": sesak,
                "debar": debar,
                "hr": hr,
                "crt": crt,
                "suhu": suhu
            }
            go(3)

# ==============================
# LANGKAH 3: HASIL & EXPORT EXCEL (Menggunakan CRT untuk prediksi)
# ==============================
elif st.session_state.step == 3:
    st.header("📊 Langkah 3: Hasil Screening & Rekomendasi")

    if model is None:
        st.error("❌ Model AI tidak tersedia. Jalankan `training.py` terlebih dahulu.")
        st.stop()

    if not st.session_state.data:
        st.error("❌ Data pasien belum diisi. Kembali ke Langkah 2.")
        st.button("Kembali", on_click=lambda: go(2))
        st.stop()

    try:
        d = st.session_state.data
        nilai_kamera = st.session_state.nilai_kamera
        bmi = d["bb"] / ((d["tb"] / 100) ** 2)

        # Siapkan input untuk model - SESUAI DENGAN MODEL BARU (menggunakan CRT)
        jk_bin = 1 if d["jk"] == "Perempuan" else 0
        hamil_bin = 1 if d["hamil"] == "Ya" else 0

        X = pd.DataFrame([[
            d["umur"], jk_bin, hamil_bin, bmi,
            int(d["lelah"]), int(d["pusing"]), int(d["sesak"]), int(d["debar"]),
            d["hr"], d["crt"], d["suhu"], nilai_kamera
        ]], columns=[
            'umur', 'jenis_kelamin', 'status_hamil', 'bmi',
            'mudah_lelah', 'pusing', 'sesak_napas', 'jantung_berdebar',
            'heart_rate', 'capillary_refill_time', 'suhu_tubuh', 'nilai_kamera_pucat'
        ])

        # Lakukan prediksi
        proba = model.predict_proba(X)[0][1]
        st.session_state.hasil = proba

        # Tentukan status
        if proba < 0.35:
            status = "RISIKO RENDAH (NORMAL)"
            warna = "#2ecc71"
            rekom = "Pasien dalam kondisi prima. Tetap pertahankan pola makan seimbang."
        elif proba < 0.70:
            status = "RISIKO SEDANG (WASPADA)"
            warna = "#e67e22"
            rekom = "Terdeteksi indikasi anemia ringan. Berikan intervensi Tablet Tambah Darah (TTD)."
        else:
            status = "RISIKO TINGGI (BAHAYA)"
            warna = "#e74c3c"
            rekom = "Pasien darurat anemia klinis. Rujuk segera ke faskes terdekat."

        # Tampilkan hasil
        st.markdown(f"""
        <div style="background:{warna}; padding:20px; border-radius:12px; text-align:center; color:white;">
            <h2>{status}</h2>
            <p>Tingkat Kepastian AI: <strong>{proba*100:.1f}%</strong></p>
        </div>
        """, unsafe_allow_html=True)

        st.info(f"📋 **Rekomendasi Dinkes:**\n\n{rekom}")

        # Metrik Fisiologis — SEJAJAR
        st.subheader("Metrik Kesehatan Fisiologis")
        m1, m2, m3 = st.columns(3)
        m1.metric("Heart Rate (BPM)", f"{d['hr']}")
        m2.metric("CRT (s)", f"{d['crt']:.2f}")
        m3.metric("Suhu Tubuh (°C)", f"{d['suhu']:.2f}")

        # BMI & Indeks Pucat
        st.subheader("Metrik Tambahan")
        m4, m5 = st.columns(2)
        m4.metric("BMI", f"{bmi:.1f}")
        m5.metric("Indeks Kepucatan Kulit", f"{nilai_kamera}")

        # --- EXPORT EXCEL ---
        result_df = pd.DataFrame([{
            "Nama Pasien": d["nama"],
            "Tanggal Screening": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Umur": d["umur"],
            "Jenis Kelamin": d["jk"],
            "Status Hamil": d["hamil"],
            "Berat Badan (kg)": d["bb"],
            "Tinggi Badan (cm)": d["tb"],
            "BMI": f"{bmi:.2f}",
            "Mudah Lelah": "Ya" if d["lelah"] else "Tidak",
            "Sering Pusing": "Ya" if d["pusing"] else "Tidak",
            "Sesak Napas": "Ya" if d["sesak"] else "Tidak",
            "Jantung Berdebar": "Ya" if d["debar"] else "Tidak",
            "Heart Rate (BPM)": d["hr"],
            "Capillary Refill Time (s)": d["crt"],
            "Suhu Tubuh (°C)": d["suhu"],
            "Indeks Kepucatan Kulit": nilai_kamera,
            "Probabilitas Anemia (%)": f"{proba*100:.2f}",
            "Status Risiko": status,
            "Rekomendasi": rekom
        }])

        buffer = BytesIO()
        with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
            result_df.to_excel(writer, index=False, sheet_name='Hasil_Screening')
        buffer.seek(0)

        safe_nama = "".join(c for c in d["nama"] if c.isalnum() or c in ('-', '_')).rstrip() or "anonim"
        filename = f"ANEMIA_{safe_nama}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"

        st.download_button(
            label="📥 Unduh Hasil Lengkap (.xlsx)",
            data=buffer,
            file_name=filename,
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True
        )

        st.markdown("---")
        if st.button("🔁 Ulangi Screening", use_container_width=True):
            st.session_state.step = 1
            st.session_state.nilai_kamera = 150
            st.session_state.data = {}
            st.rerun()

    except Exception as e:
        st.error(f"❌ Error saat proses hasil: {e}")
        st.exception(e)

# --- FOOTER ---
st.markdown("<hr><small>AI SCANNING ANEMIA © 2026 | Sistem Screening Berbasis Biometrik Wajah & Validasi Matriks Klinis</small>", unsafe_allow_html=True)
st.markdown("<small>Disclaimer: Sistem ini merupakan alat bantu screening risiko awal dan tidak dimaksudkan sebagai alat diagnosis medis resmi.</small>", unsafe_allow_html=True)