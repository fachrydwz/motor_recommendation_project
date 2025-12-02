
# Sistem Rekomendasi Motor (CBR)

Project sederhana Sistem Pendukung Keputusan menggunakan metode **Case-Based Reasoning (CBR)**.
Aplikasi web dibangun menggunakan Streamlit.

## File penting
- `app.py` : Streamlit app
- `motor_recommendation.csv` : dataset kasus
- `requirements.txt` : dependencies

## Cara menjalankan (lokal)
1. Pastikan Python & pip sudah terinstall.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Jalankan aplikasi:
   ```bash
   streamlit run app.py
   ```
4. Buka browser ke `http://localhost:8501`

## Deploy ke Streamlit Cloud
1. Push repo ini ke GitHub (pastikan file di root).
2. Buka https://share.streamlit.io → New app → pilih repo → app.py → deploy.

