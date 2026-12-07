from pypdf import PdfReader


def extract_text_from_pdf(pdf_path: str) -> str:
    """PDF dosyasındaki tüm sayfaların metnini tek bir string olarak çıkarır."""
    reader = PdfReader(pdf_path)
    full_text = ""

    for page_num, page in enumerate(reader.pages):
        text = page.extract_text()
        if text:
            # Hangi sayfanın nereden başladığını takip etmek için sayfa numarası ekliyoruz
            full_text += f"\n--- Sayfa {page_num + 1} ---\n{text}"

    return full_text


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> list[str]:
    """Uzun metni, bağlam kopmaması için örtüşmeli (overlap) parçalara böler."""
    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        # Bir sonraki parça, mevcut parçanın 'overlap' kadar gerisinden başlar
        start += chunk_size - overlap

    return chunks


if __name__ == "__main__":
    # Test bloğu: Buraya bilgisayarındaki herhangi bir AÖF PDF'inin adını yaz
    sample_pdf = "ornek.pdf"
    
    raw_text = extract_text_from_pdf(sample_pdf)
    chunks = chunk_text(raw_text)
    
    print(f"Toplam karakter sayısı: {len(raw_text)}")
    print(f"Oluşturulan parça (chunk) sayısı: {len(chunks)}")
    print("\n--- İlk Parça Önizleme ---\n")
    print(chunks[0][:300])