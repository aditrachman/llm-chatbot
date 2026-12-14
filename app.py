import os
import sqlite3
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
from pypdf import PdfReader
from docx import Document
from sentence_transformers import SentenceTransformer

# ---------------- Konfigurasi ----------------
DB_PATH = "riwayat.db"
EMBED_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
CHUNK_WORDS = 200
OVERLAP = 40
TOP_K = 4
MIN_SCORE = 0.15  # di bawah ini dianggap "tidak ditemukan"
# Nama model Groq bisa berubah; ganti lewat variabel lingkungan GROQ_MODEL
LLM_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
TIDAK_DITEMUKAN = "Tidak ditemukan di dokumen."

st.set_page_config(page_title="Tanya Dokumen", page_icon="📄", layout="wide")


# ---------------- Database (riwayat) ----------------
def db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS riwayat (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            dokumen TEXT, pertanyaan TEXT, jawaban TEXT,
            sumber TEXT, skor REAL, waktu TEXT)"""
    )
    return conn


def simpan_riwayat(dokumen, pertanyaan, jawaban, sumber, skor):
    conn = db()
    conn.execute(
        "INSERT INTO riwayat (dokumen, pertanyaan, jawaban, sumber, skor, waktu) VALUES (?,?,?,?,?,?)",
        (dokumen, pertanyaan, jawaban, sumber, float(skor), datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
    )
    conn.commit()
    conn.close()


def baca_riwayat():
    conn = db()
    df = pd.read_sql_query("SELECT * FROM riwayat ORDER BY id DESC", conn)
    conn.close()
    return df


def hapus_riwayat():
    conn = db()
    conn.execute("DELETE FROM riwayat")
    conn.commit()
    conn.close()


# ---------------- Model embedding ----------------
@st.cache_resource(show_spinner="Memuat model embedding...")
def load_embedder():
    return SentenceTransformer(EMBED_MODEL)


# ---------------- Ekstraksi & chunking ----------------
def ekstrak_teks(file):
    """Return list of (halaman, teks)."""
    nama = file.name.lower()
    if nama.endswith(".pdf"):
        reader = PdfReader(file)
        return [(i + 1, (p.extract_text() or "")) for i, p in enumerate(reader.pages)]
    if nama.endswith(".docx"):
        doc = Document(file)
        teks = "\n".join(p.text for p in doc.paragraphs)
        return [(1, teks)]
    return [(1, file.read().decode("utf-8", errors="ignore"))]


def buat_chunk(halaman_teks):
    chunks = []
    for hal, teks in halaman_teks:
        kata = teks.split()
        if not kata:
            continue
        langkah = CHUNK_WORDS - OVERLAP
        for mulai in range(0, len(kata), langkah):
            potong = " ".join(kata[mulai : mulai + CHUNK_WORDS])
            if len(potong.split()) >= 10:
                chunks.append({"halaman": hal, "teks": potong})
    return chunks


def indeks_dokumen(file):
    chunks = buat_chunk(ekstrak_teks(file))
    if not chunks:
        return None
    emb = load_embedder().encode(
        [c["teks"] for c in chunks], normalize_embeddings=True, show_progress_bar=False
    )
    return {"chunks": chunks, "emb": np.array(emb)}


# ---------------- Retrieval & jawaban ----------------
def cari(pertanyaan, indeks):
    q = load_embedder().encode([pertanyaan], normalize_embeddings=True)[0]
    skor = indeks["emb"] @ q
    urut = np.argsort(-skor)[:TOP_K]
    return [(indeks["chunks"][i], float(skor[i])) for i in urut]


def jawab_llm(pertanyaan, hasil):
    from groq import Groq

    konteks = "\n\n".join(
        f"[{n + 1}] (hal. {c['halaman']}) {c['teks']}" for n, (c, _) in enumerate(hasil)
    )
    system = (
        "Kamu asisten tanya-jawab dokumen. Jawab HANYA berdasarkan konteks yang diberikan, "
        "dalam bahasa Indonesia, singkat dan jelas. Sebutkan nomor sumber seperti [1]. "
        f"Jika jawabannya tidak ada di konteks, jawab persis: '{TIDAK_DITEMUKAN}'"
    )
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        temperature=0.2,
        max_tokens=700,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": f"Konteks:\n{konteks}\n\nPertanyaan: {pertanyaan}"},
        ],
    )
    return resp.choices[0].message.content.strip()


def jawab(pertanyaan, indeks):
    hasil = cari(pertanyaan, indeks)
    skor_terbaik = hasil[0][1]
    if skor_terbaik < MIN_SCORE:
        return TIDAK_DITEMUKAN, hasil, skor_terbaik
    if os.getenv("GROQ_API_KEY"):
        try:
            return jawab_llm(pertanyaan, hasil), hasil, skor_terbaik
        except Exception as e:
            st.warning(f"LLM gagal ({e}). Menampilkan jawaban ekstraktif.")
    # Fallback tanpa LLM: tampilkan 3 potongan paling relevan
    teks = "\n\n".join(
        f"**Hal. {c['halaman']}** (kemiripan {s:.2f})\n\n{c['teks']}" for c, s in hasil[:3]
    )
    return f"(Mode ekstraktif: potongan paling relevan)\n\n{teks}", hasil, skor_terbaik


# ---------------- State ----------------
if "docs" not in st.session_state:
    st.session_state.docs = {}  # nama -> indeks
if "pesan" not in st.session_state:
    st.session_state.pesan = []  # riwayat chat sesi ini

# ---------------- Navigasi ----------------
st.sidebar.title("📄 Tanya Dokumen")
halaman = st.sidebar.radio("Menu", ["Upload Dokumen", "Chat", "Riwayat"])
if os.getenv("GROQ_API_KEY"):
    st.sidebar.caption(f"Mode: LLM Groq ({LLM_MODEL})")
else:
    st.sidebar.caption("Mode: Ekstraktif (tanpa LLM)")

# ---------------- Halaman 1: Upload ----------------
if halaman == "Upload Dokumen":
    st.header("Upload Dokumen")
    st.write("Unggah dokumen (PDF, DOCX, atau TXT), lalu tanyakan isinya di menu Chat.")
    files = st.file_uploader(
        "Pilih dokumen", type=["pdf", "docx", "txt"], accept_multiple_files=True
    )
    if files and st.button("Proses dokumen", type="primary"):
        for f in files:
            with st.spinner(f"Memproses {f.name}..."):
                idx = indeks_dokumen(f)
            if idx is None:
                st.error(f"{f.name}: tidak ada teks terbaca (mungkin PDF hasil scan).")
            else:
                st.session_state.docs[f.name] = idx
                st.success(f"{f.name}: {len(idx['chunks'])} potongan teks terindeks.")

    if st.session_state.docs:
        st.subheader("Dokumen terindeks")
        st.dataframe(
            pd.DataFrame(
                [{"Dokumen": n, "Jumlah potongan": len(d["chunks"])} for n, d in st.session_state.docs.items()]
            ),
            width="stretch",
        )

# ---------------- Halaman 2: Chat ----------------
elif halaman == "Chat":
    st.header("Chat dengan Dokumen")
    if not st.session_state.docs:
        st.info("Belum ada dokumen. Upload dan proses dokumen di menu Upload Dokumen.")
    else:
        nama_doc = st.selectbox("Dokumen", list(st.session_state.docs.keys()))

        for p in st.session_state.pesan:
            with st.chat_message(p["role"]):
                st.markdown(p["isi"])
                if p.get("sumber"):
                    with st.expander("Lihat sumber"):
                        for c, s in p["sumber"]:
                            st.markdown(f"**Hal. {c['halaman']}** (kemiripan {s:.2f})")
                            st.caption(c["teks"])

        pertanyaan = st.chat_input("Tulis pertanyaan tentang dokumen...")
        if pertanyaan:
            st.session_state.pesan.append({"role": "user", "isi": pertanyaan})
            with st.chat_message("user"):
                st.markdown(pertanyaan)

            with st.chat_message("assistant"):
                with st.spinner("Mencari jawaban..."):
                    teks, hasil, skor = jawab(pertanyaan, st.session_state.docs[nama_doc])
                st.markdown(teks)
                with st.expander("Lihat sumber"):
                    for c, s in hasil:
                        st.markdown(f"**Hal. {c['halaman']}** (kemiripan {s:.2f})")
                        st.caption(c["teks"])

            st.session_state.pesan.append({"role": "assistant", "isi": teks, "sumber": hasil})
            ringkas_sumber = "; ".join(f"hal. {c['halaman']} ({s:.2f})" for c, s in hasil)
            simpan_riwayat(nama_doc, pertanyaan, teks, ringkas_sumber, skor)

        if st.session_state.pesan and st.button("Bersihkan chat sesi ini"):
            st.session_state.pesan = []
            st.rerun()

# ---------------- Halaman 3: Riwayat ----------------
else:
    st.header("Riwayat Pertanyaan")
    df = baca_riwayat()
    if df.empty:
        st.info("Belum ada riwayat.")
    else:
        c1, c2 = st.columns(2)
        c1.metric("Total pertanyaan", len(df))
        c2.metric("Tidak ditemukan", int((df["jawaban"] == TIDAK_DITEMUKAN).sum()))
        st.dataframe(df, width="stretch")
        st.download_button("Unduh CSV", df.to_csv(index=False), "riwayat.csv", "text/csv")
        if st.button("Hapus semua riwayat"):
            hapus_riwayat()
            st.rerun()
