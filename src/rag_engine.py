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

    def load_chunks(self, chunks: list[dict]) -> None:
        """Metadata içeren PDF parçalarını vektör deposuna yükler."""
        self.vector_store.add_chunks(chunks)

    def ask(self, question: str, top_k: int = 4) -> tuple[str, list[dict]]:
        """Soruyu yanıtlar; cevabı ve kullanılan kaynak listesini birlikte döndürür."""
        results = self.vector_store.search(question, top_k=top_k)
        if not results:
            return "Henüz bir belge yüklenmedi.", []

        context_parts = []
        sources = []
        for chunk, score in results:
            context_parts.append(
                f"[Kaynak: {chunk['source']} | Sayfa: {chunk['page']}]\n{chunk['text']}"
            )
            sources.append(
                {
                    "source": chunk["source"],
                    "page": chunk["page"],
                    "score": round(score, 3),
                    "preview": chunk["text"][:200],
                }
            )

        context = "\n\n---\n\n".join(context_parts)

        prompt = f"""Sen bir akademik ders asistanısın. Aşağıdaki KAYNAK METİN dışında hiçbir bilgi kullanma.
Eğer sorunun cevabı kaynak metinde yoksa, kesinlikle tahmin yürütme ve sadece "Bu bilgi yüklenen belgede yer almıyor." yaz.
Cevabını net, anlaşılır ve Türkçe ver. Cevabının sonunda hangi dosya ve sayfa numaralarından yararlandığını kısaca belirt (Örn: Kaynak: ornek.pdf, Sayfa 1, 3).

KAYNAK METİN:
{context}

SORU:
{question}
"""
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt,
        )
        return response.text, sources

    def _get_representative_context(self, max_chunks: int = 8) -> str:
        """Belgenin tamamını temsil edecek şekilde eşit aralıklarla parça seçer."""
        chunks = self.vector_store.chunks
        if len(chunks) <= max_chunks:
            selected = chunks
        else:
            indices = np.linspace(0, len(chunks) - 1, max_chunks, dtype=int)
            selected = [chunks[i] for i in indices]
        return "\n\n---\n\n".join(
            [f"[{c['source']} - Sayfa {c['page']}]\n{c['text']}" for c in selected]
        )

    def summarize(self) -> str:
        """Yüklenen belgelerin akademik ve maddeli özetini çıkarır."""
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
    from src.pdf_processor import process_pdf

    chunks = process_pdf("ornek.pdf", source_name="ornek.pdf")
    engine = RAGEngine()
    engine.load_chunks(chunks)

    answer, sources = engine.ask("Ürün tasarımı işletmeler için neden önemlidir?")
    print("--- CEVAP ---")
    print(answer)
    print("\n--- KULLANILAN KAYNAKLAR ---")
    for s in sources:
        print(f"- {s['source']} | Sayfa {s['page']} (Skor: {s['score']})")