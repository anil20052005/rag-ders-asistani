from pypdf import PdfReader


def process_pdf(
    pdf_file, source_name: str, chunk_size: int = 1000, overlap: int = 200
) -> list[dict]:
    """
    PDF dosyasını sayfa sayfa okur, her sayfayı örtüşmeli parçalara böler
    ve dosya adı + sayfa numarası (metadata) ile birlikte döndürür.
    """
    reader = PdfReader(pdf_file)
    chunks_with_metadata = []

    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text()
        if not text:
            continue

        start = 0
        text_length = len(text)

        while start < text_length:
            end = start + chunk_size
            chunk = text[start:end].strip()
            if chunk:
                chunks_with_metadata.append(
                    {
                        "text": chunk,
                        "source": source_name,
                        "page": page_num,
                    }
                )
            start += chunk_size - overlap

    return chunks_with_metadata


if __name__ == "__main__":
    chunks = process_pdf("ornek.pdf", source_name="ornek.pdf")
    print(f"Toplam parça sayısı: {len(chunks)}")
    print("\n--- İlk Parça (Metadata ile) ---")
    print(f"Kaynak: {chunks[0]['source']} | Sayfa: {chunks[0]['page']}")
    print(f"Metin Önizleme: {chunks[0]['text'][:200]}...")