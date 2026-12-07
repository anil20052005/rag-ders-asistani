import numpy as np
from dotenv import load_dotenv
from google import genai

load_dotenv()
client = genai.Client()


class SimpleVectorStore:
    def __init__(self, embedding_model: str = "gemini-embedding-001"):
        self.embedding_model = embedding_model
        self.chunks: list[dict] = []
        self.embeddings: np.ndarray | None = None

    def add_chunks(self, chunks: list[dict]) -> None:
        """Metadata içeren metin parçalarını vektörleştirir ve hafızada saklar."""
        self.chunks = chunks
        all_vectors = []

        batch_size = 50
        for i in range(0, len(chunks), batch_size):
            batch_texts = [c["text"] for c in chunks[i : i + batch_size]]
            response = client.models.embed_content(
                model=self.embedding_model,
                contents=batch_texts,
            )
            for emb in response.embeddings:
                all_vectors.append(emb.values)

        self.embeddings = np.array(all_vectors, dtype=np.float32)

    def search(self, query: str, top_k: int = 4) -> list[tuple[dict, float]]:
        """Soruyu vektöre çevirir ve kosinüs benzerliği en yüksek top_k parçayı (metadata ile) döndürür."""
        if self.embeddings is None or len(self.chunks) == 0:
            return []

        response = client.models.embed_content(
            model=self.embedding_model,
            contents=query,
        )
        query_vector = np.array(response.embeddings[0].values, dtype=np.float32)

        dot_products = np.dot(self.embeddings, query_vector)
        norms = np.linalg.norm(self.embeddings, axis=1) * np.linalg.norm(query_vector)
        similarities = dot_products / (norms + 1e-10)

        top_indices = np.argsort(similarities)[::-1][:top_k]

        return [(self.chunks[idx], float(similarities[idx])) for idx in top_indices]