import numpy as np
from dotenv import load_dotenv
from google import genai
from src.vector_store import SimpleVectorStore

load_dotenv()


class RAGEngine:
    def __init__(self, model_name: str = "gemini-3.5-flash-lite"):
        self.client = genai.Client()
        self.model_name = model_name
        self.vector_store = SimpleVectorStore()

    def load_chunks(self, chunks: list[str]) -> None:
        """Parçalanmış PDF metnini vektör deposuna yükler."""
        self.vector_store.add_chunks(chunks)

    def ask(self, question: str, top_k: int = 4) -> str:
        """Sadece PDF'teki en alakalı parçalara dayanarak soruyu yanıtlar."""
        results = self.vector_store.search(question, top_k=top_k)
        if not results:
            return "Henüz bir belge yüklenmedi."

        context = "\n\n---\n\n".join([chunk for chunk, _ in results])

        prompt = f"""Sen bir akademik ders asistanısın. Aşağıdaki KAYNAK METİN dışında hiçbir bilgi kullanma.
Eğer sorunun cevabı kaynak metinde yoksa, kesinlikle tahmin yürütme ve sadece "Bu bilgi yüklenen belgede yer almıyor." yaz.
Cevabını net, anlaşılır ve Türkçe ver.

KAYNAK METİN:
{context}

SORU:
{question}
"""
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt,
        )
        return response.text

    def _get_representative_context(self, max_chunks: int = 8) -> str:
        """Belgenin tamamını temsil edecek şekilde eşit aralıklarla parça seçer."""
        chunks = self.vector_store.chunks
        if len(chunks) <= max_chunks:
            selected = chunks
        else:
            indices = np.linspace(0, len(chunks) - 1, max_chunks, dtype=int)
            selected = [chunks[i] for i in indices]
        return "\n\n---\n\n".join(selected)

    def summarize(self) -> str:
        """Yüklenen belgenin akademik ve maddeli özetini çıkarır."""
        context = self._get_representative_context(max_chunks=8)
        prompt = f"""Aşağıdaki ders notlarını bir üniversite öğrencisinin sınava hazırlanırken kolayca çalışabileceği şekilde özetle.
Ana kavramları kalın (bold) yaz ve maddeler halinde düzenli bir özet çıkar.

DERS NOTLARI:
{context}
"""
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt,
        )
        return response.text

    def generate_quiz(self, num_questions: int = 5) -> str:
        """AÖF formatında 5 şıklı (A-E) çoktan seçmeli deneme sınavı üretir."""
        context = self._get_representative_context(max_chunks=8)
        prompt = f"""Aşağıdaki ders notlarına dayanarak tam olarak {num_questions} adet çoktan seçmeli sınav sorusu hazırla.
Kurallar:
1. Sorular AÖF sınav formatında ve A, B, C, D, E olmak üzere 5 şıklı olsun.
2. Sadece verilen metindeki bilgilerden soru üret.
3. Tüm sorular bittikten sonra en altta "Cevap Anahtarı ve Kısa Açıklamalar" başlığı altında doğru şıkları listele.

DERS NOTLARI:
{context}
"""
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt,
        )
        return response.text


if __name__ == "__main__":
    from src.pdf_processor import extract_text_from_pdf, chunk_text

    print("1. PDF hazırlanıyor...")
    text = extract_text_from_pdf("ornek.pdf")
    chunks = chunk_text(text)

    engine = RAGEngine()
    engine.load_chunks(chunks)

    print("\n--- TEST 1: SORU-CEVAP ---")
    print(engine.ask("Ürün tasarımı işletmeler için neden önemlidir?"))

    print("\n--- TEST 2: 2 SORULUK DENEME SINAVI ---")
    print(engine.generate_quiz(num_questions=2))