import numpy as np
from dotenv import load_dotenv
from google import genai

load_dotenv()
client = genai.Client()


class SimpleVectorStore:
    def __init__(self, embedding_model: str = "gemini-embedding-001"):
        self.embedding_model = embedding_model
        self.chunks: list[str] = []
        self.embeddings: np.ndarray | None = None

    def add_chunks(self, chunks: list[str]) -> None:
        """Metin parçalarını vektörlere çevirir ve hafızada saklar."""
        self.chunks = chunks
        all_vectors = []

        # API limitlerine takılmamak için parçaları 50'şerli gruplar halinde gönderiyoruz
        batch_size = 50
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            response = client.models.embed_content(
                model=self.embedding_model,
                contents=batch,
            )
            for emb in response.embeddings:
                all_vectors.append(emb.values)

        self.embeddings = np.array(all_vectors, dtype=np.float32)

    def search(self, query: str, top_k: int = 3) -> list[tuple[str, float]]:
        """Soruyu vektöre çevirir ve kosinüs benzerliği en yüksek top_k parçayı döndürür."""
        if self.embeddings is None or len(self.chunks) == 0:
            return []

        response = client.models.embed_content(
            model=self.embedding_model,
            contents=query,
        )
        query_vector = np.array(response.embeddings[0].values, dtype=np.float32)

        # Kosinüs Benzerliği (Cosine Similarity) hesabı
        dot_products = np.dot(self.embeddings, query_vector)
        norms = np.linalg.norm(self.embeddings, axis=1) * np.linalg.norm(query_vector)
        similarities = dot_products / (norms + 1e-10)

        # En yüksek skorlu top_k indeksini büyükten küçüğe sırala
        top_indices = np.argsort(similarities)[::-1][:top_k]

        return [(self.chunks[idx], float(similarities[idx])) for idx in top_indices]


if __name__ == "__main__":
    from pdf_processor import extract_text_from_pdf, chunk_text

    print("PDF okunuyor ve parçalanıyor...")
    text = extract_text_from_pdf("ornek.pdf")
    chunks = chunk_text(text)

    print(f"{len(chunks)} parça vektörleştiriliyor...")
    store = SimpleVectorStore()
    store.add_chunks(chunks)

    soru = "Ürün tasarımı işletmeler için neden önemlidir?"
    print(f"\nSoru: {soru}\n")
    results = store.search(soru, top_k=2)

    for rank, (chunk, score) in enumerate(results, start=1):
        print(f"--- En Alakalı Parça #{rank} (Benzerlik Skoru: {score:.4f}) ---")
        print(chunk[:350], "...\n")