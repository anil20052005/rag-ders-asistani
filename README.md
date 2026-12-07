# 📚 Yapay Zeka ve RAG Tabanlı Akıllı Ders & PDF Asistanı
🚀 **Canlı Demo:** [Uygulamayı Dene](https://rag-ders-asistani-cdwv5iplvtwlsfgx3ku3x4.streamlit.app/)

Üniversite ve uzaktan eğitim (AÖF vb.) öğrencilerinin ders kitaplarını ve PDF notlarını yükleyerek yalnızca kaynak metne dayalı soru sorabildiği, akademik özet çıkarabildiği ve 5 şıklı deneme sınavı üretebildiği uçtan uca RAG (Retrieval-Augmented Generation) web uygulaması.

## 🚀 Öne Çıkan Özellikler
- **Halüsinasyon Kontrollü Soru-Cevap:** Yanıtlar yalnızca yüklenen PDF içeriğinden üretilir.
- **Sıfırdan Vektör Arama Motoru:** Ağır harici veritabanları yerine `NumPy` ile optimize edilmiş Kosinüs Benzerliği (Cosine Similarity) tabanlı anlamsal arama.
- **Akademik Özet & AÖF Sınav Üretici:** Büyük belgelerde eşit aralıklı örnekleme (sampling) ile dengeli konu özeti ve cevap anahtarlı 5 şıklı deneme sınavı.

## 🛠️ Teknoloji Yığını
- **Dil:** Python
- **LLM & Embedding:** Google Gemini API (`gemini-3.5-flash-lite`, `gemini-embedding-001`)
- **PDF İşleme:** `pypdf` (Örtüşmeli / Overlapping Chunking)
- **Vektör Matematiği:** `NumPy`
- **Arayüz & Deploy:** Streamlit

## 💻 Yerel Kurulum
```bash
git clone [https://github.com/anil20052005/rag-ders-asistani.git](https://github.com/anil20052005/rag-ders-asistani.git)
cd rag-ders-asistani
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt