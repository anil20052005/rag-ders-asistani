import os
import streamlit as st
from dotenv import load_dotenv
from src.pdf_processor import process_pdf
from src.rag_engine import RAGEngine
from src.pdf_exporter import create_pdf_bytes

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

st.title("📚 Yapay Zeka ve RAG Tabanlı Akıllı Ders Asistanı (v2)")
st.caption("Birden fazla ders PDF'i yükle; sayfa referanslı soru sor, özet çıkar ve deneme sınavını PDF olarak indir.")

# Oturum hafızasını (session_state) başlat
if "rag_engine" not in st.session_state:
    st.session_state.rag_engine = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "processed_files" not in st.session_state:
    st.session_state.processed_files = []
if "last_summary" not in st.session_state:
    st.session_state.last_summary = None
if "last_quiz" not in st.session_state:
    st.session_state.last_quiz = None

# Sol Menü: Çoklu PDF Yükleme Alanı
with st.sidebar:
    st.header("📄 Belge Yükleme")
    uploaded_files = st.file_uploader(
        "Ders kitabı veya not PDF'leri seçin (Birden fazla seçilebilir)",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        if st.button("PDF'leri İşle ve Hazırla", type="primary", use_container_width=True):
            with st.spinner("PDF'ler okunuyor ve vektörleştiriliyor..."):
                all_chunks = []
                file_names = []
                for f in uploaded_files:
                    chunks = process_pdf(f, source_name=f.name)
                    all_chunks.extend(chunks)
                    file_names.append(f.name)

                engine = RAGEngine()
                engine.load_chunks(all_chunks)

                st.session_state.rag_engine = engine
                st.session_state.processed_files = file_names
                st.session_state.messages = []
                st.session_state.last_summary = None
                st.session_state.last_quiz = None
            st.success(f"✅ {len(file_names)} belge hazır! (Toplam {len(all_chunks)} parça işlendi)")

    if st.session_state.processed_files:
        st.info("**Aktif Belgeler:**\n" + "\n".join([f"- {name}" for name in st.session_state.processed_files]))

# Ana Alan: 3 Sekmeli Yapı
if st.session_state.rag_engine is None:
    st.info("👈 Başlamak için sol menüden bir veya daha fazla PDF yükleyip **'PDF'leri İşle ve Hazırla'** butonuna tıklayın.")
else:
    tab1, tab2, tab3 = st.tabs(["💬 Soru-Cevap", "📝 Özet Çıkar", "🎯 Deneme Sınavı"])

    # SEKME 1: SORU-CEVAP (Kaynak Referanslı)
    with tab1:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("sources"):
                    with st.expander("📌 Kullanılan Kaynaklar ve Sayfalar"):
                        for s in msg["sources"]:
                            st.markdown(f"- **{s['source']}** | Sayfa **{s['page']}** *(Benzerlik: {s['score']})*")

        if prompt := st.chat_input("Yüklediğin PDF'ler hakkında bir soru sor..."):
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                with st.spinner("Kaynaklar taranıyor..."):
                    answer, sources = st.session_state.rag_engine.ask(prompt)
                    st.markdown(answer)
                    if sources:
                        with st.expander("📌 Kullanılan Kaynaklar ve Sayfalar"):
                            for s in sources:
                                st.markdown(f"- **{s['source']}** | Sayfa **{s['page']}** *(Benzerlik: {s['score']})*")
            st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})

    # SEKME 2: ÖZET ÇIKAR + PDF İNDİR
    with tab2:
        st.subheader("Akademik Ders Özeti")
        if st.button("Özet Oluştur", use_container_width=True):
            with st.spinner("Özet hazırlanıyor..."):
                st.session_state.last_summary = st.session_state.rag_engine.summarize()

        if st.session_state.last_summary:
            st.markdown(st.session_state.last_summary)
            pdf_bytes = create_pdf_bytes("Akademik Ders Ozeti", st.session_state.last_summary)
            st.download_button(
                label="📥 Özeti PDF Olarak İndir",
                data=pdf_bytes,
                file_name="ders_ozeti.pdf",
                mime="application/pdf",
                use_container_width=True,
            )

    # SEKME 3: DENEME SINAVI + PDF İNDİR
    with tab3:
        st.subheader("AÖF Formatında Çoktan Seçmeli Sınav")
        num_q = st.slider("Soru Sayısı", min_value=3, max_value=10, value=5)
        if st.button("Deneme Sınavı Üret", use_container_width=True):
            with st.spinner(f"{num_q} soruluk sınav hazırlanıyor..."):
                st.session_state.last_quiz = st.session_state.rag_engine.generate_quiz(num_questions=num_q)

        if st.session_state.last_quiz:
            st.markdown(st.session_state.last_quiz)
            pdf_bytes = create_pdf_bytes("AOF Deneme Sinavi", st.session_state.last_quiz)
            st.download_button(
                label="📥 Deneme Sınavını PDF Olarak İndir",
                data=pdf_bytes,
                file_name="deneme_sinavi.pdf",
                mime="application/pdf",
                use_container_width=True,
            )