
from pdf_reader import extract_text_from_pdf


def split_into_chunks(pages, chunk_size=700, overlap=100):
    """Split PDF pages into paragraph-aware overlapping chunks."""

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Overlap must be smaller than chunk size.")

    chunks = []
    chunk_id = 1

    for page in pages:

        text = page["text"].strip()

        if not text:
            continue

        paragraphs = [
            paragraph.strip()
            for paragraph in text.split("\n")
            if paragraph.strip()
        ]

        current_chunk = ""

        for paragraph in paragraphs:

            # Split unusually long paragraphs into smaller pieces.
            if len(paragraph) > chunk_size:

                if current_chunk:
                    chunks.append({
                        "chunk_id": chunk_id,
                        "page": page["page"],
                        "text": current_chunk
                    })
                    chunk_id += 1
                    current_chunk = ""

                start = 0

                while start < len(paragraph):
                    end = min(start + chunk_size, len(paragraph))

                    if end < len(paragraph):
                        boundary = paragraph.rfind(" ", start, end)
                        if boundary > start:
                            end = boundary

                    piece = paragraph[start:end].strip()

                    if piece:
                        chunks.append({
                            "chunk_id": chunk_id,
                            "page": page["page"],
                            "text": piece
                        })
                        chunk_id += 1

                    if end >= len(paragraph):
                        break

                    start = end - overlap

                continue

            # Add paragraph to the current chunk.
            if not current_chunk:
                current_chunk = paragraph

            elif len(current_chunk) + len(paragraph) + 1 <= chunk_size:
                current_chunk += "\n" + paragraph

            else:
                chunks.append({
                    "chunk_id": chunk_id,
                    "page": page["page"],
                    "text": current_chunk
                })
                chunk_id += 1

                current_chunk = paragraph

        # Store remaining text from the page.
        if current_chunk:
            chunks.append({
                "chunk_id": chunk_id,
                "page": page["page"],
                "text": current_chunk
            })
            chunk_id += 1

    return chunks


if __name__ == "__main__":

    pdf_path = input("Enter PDF path: ").strip().strip('"')
    pages = extract_text_from_pdf(pdf_path)

    if not pages:
        print("No readable text found. Check the PDF path.")

    else:
        chunks = split_into_chunks(pages)

        print(f"\nPages extracted: {len(pages)}")
        print(f"Chunks created: {len(chunks)}")

        for chunk in chunks[:5]:
            print(f"\n--- Chunk {chunk['chunk_id']} ---")
            print(f"Source page: {chunk['page']}")
            print(chunk["text"])

