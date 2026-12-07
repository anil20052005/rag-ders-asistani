import os
import streamlit as st
from dotenv import load_dotenv
from src.pdf_processor import extract_text_from_pdf, chunk_text
from src.rag_engine import RAGEngine

load_dotenv()

# Sayfa ayarları
st.set_page_config(page_title="Akıllı Ders & PDF Asistanı", page_icon="📚", layout="wide")

# Şifre Koruması (Password Gate)
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

if not st.session_state.authenticated:
    st.title("🔒 Özel Erişim")
    password = st.text_input("Devam etmek için şifre girin:", type="password")
    if st.button("Giriş Yap"):
        app_password = os.getenv("APP_PASSWORD")
        if app_password and password == app_password:
            st.session_state.authenticated = True
            st.rerun()
        else:
            st.error("Hatalı şifre.")
    st.stop()

st.title("📚 Yapay Zeka ve RAG Tabanlı Akıllı Ders Asistanı")
st.caption("Ders PDF'ini yükle; sadece kaynak metne dayalı soru sor, özet çıkar ve AÖF formatında deneme sınavı üret.")

# Oturum hafızasını (session_state) başlat
if "rag_engine" not in st.session_state:
    st.session_state.rag_engine = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "processed_file" not in st.session_state:
    st.session_state.processed_file = None

# Sol Menü: PDF Yükleme Alanı
with st.sidebar:
    st.header("📄 Belge Yükleme")
    uploaded_file = st.file_uploader("Ders kitabı veya not PDF'i seçin", type=["pdf"])

    if uploaded_file is not None:
        if st.button("PDF'i İşle ve Hazırla", type="primary", use_container_width=True):
            with st.spinner("PDF okunuyor ve vektörleştiriliyor..."):
                raw_text = extract_text_from_pdf(uploaded_file)
                chunks = chunk_text(raw_text)

                engine = RAGEngine()
                engine.load_chunks(chunks)

                st.session_state.rag_engine = engine
                st.session_state.processed_file = uploaded_file.name
                st.session_state.messages = []
            st.success(f"✅ '{uploaded_file.name}' hazır! ({len(chunks)} parça işlendi)")

    if st.session_state.processed_file:
        st.info(f"Aktif Belge: **{st.session_state.processed_file}**")

# Ana Alan: 3 Sekmeli Yapı
if st.session_state.rag_engine is None:
    st.info("👈 Başlamak için sol menüden bir PDF dosyası yükleyip **'PDF'i İşle ve Hazırla'** butonuna tıklayın.")
else:
    tab1, tab2, tab3 = st.tabs(["💬 Soru-Cevap", "📝 Özet Çıkar", "🎯 Deneme Sınavı"])

    # SEKME 1: SORU-CEVAP
    with tab1:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        if prompt := st.chat_input("Yüklediğin PDF hakkında bir soru sor..."):
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                with st.spinner("Kaynak taranıyor..."):
                    answer = st.session_state.rag_engine.ask(prompt)
                    st.markdown(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer})

    # SEKME 2: ÖZET ÇIKAR
    with tab2:
        st.subheader("Akademik Ders Özeti")
        if st.button("Özet Oluştur", use_container_width=True):
            with st.spinner("Özet hazırlanıyor..."):
                summary = st.session_state.rag_engine.summarize()
                st.markdown(summary)

    # SEKME 3: DENEME SINAVI
    with tab3:
        st.subheader("AÖF Formatında Çoktan Seçmeli Sınav")
        num_q = st.slider("Soru Sayısı", min_value=3, max_value=10, value=5)
        if st.button("Deneme Sınavı Üret", use_container_width=True):
            with st.spinner(f"{num_q} soruluk sınav hazırlanıyor..."):
                quiz = st.session_state.rag_engine.generate_quiz(num_questions=num_q)
                st.markdown(quiz)