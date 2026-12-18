# Tanya Dokumen

Aplikasi tanya-jawab isi dokumen (PDF, DOCX, TXT) berbasis NLP dengan pendekatan RAG:
chunking, embedding (SentenceTransformer), pencarian kemiripan, lalu jawaban dari LLM (Groq).

## Menjalankan lokal

```powershell
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
Set-Content .env "GROQ_API_KEY=isi_kunci_di_sini"
streamlit run app.py
```

Tanpa `GROQ_API_KEY`, aplikasi tetap jalan dalam mode ekstraktif (tanpa LLM).
OCR untuk PDF gambar butuh Tesseract (opsional).
