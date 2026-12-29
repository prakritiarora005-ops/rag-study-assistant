
import pymupdf
from pathlib import Path


def extract_text_from_pdf(pdf_path):
    """Extract text from a PDF and preserve page numbers."""
    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        print("Error: PDF file not found.")
        return []

    pages = []

    with pymupdf.open(pdf_path) as document:
        for page_number, page in enumerate(document, start=1):
            text = page.get_text().strip()

            if text:
                pages.append({
                    "page": page_number,
                    "text": text
                })

    return pages


if __name__ == "__main__":
    pdf_path = input("Enter the PDF file path: ").strip().strip('"')

    pages = extract_text_from_pdf(pdf_path)

    if pages:
        print(f"\nSuccessfully extracted {len(pages)} pages.")

        for page in pages[:2]:
            print(f"\n--- Page {page['page']} ---")
            print(page["text"][:1000])
    else:
        print("No readable text found in the PDF.")
