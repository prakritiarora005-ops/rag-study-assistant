
from pathlib import Path
import hashlib

import chromadb
from sentence_transformers import SentenceTransformer

from pdf_reader import extract_text_from_pdf
from text_chunker import split_into_chunks


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DATABASE_PATH = Path("chroma_db")
COLLECTION_NAME = "study_notes"


def build_vector_store(pdf_path):

    pdf_path = Path(pdf_path)

    # Check whether the PDF exists
    if not pdf_path.exists():
        print("PDF file not found.")
        return False

    # Step 1: Extract PDF text
    pages = extract_text_from_pdf(pdf_path)

    if not pages:
        print("No readable text found in the PDF.")
        return False

    # Step 2: Divide text into chunks
    chunks = split_into_chunks(pages)

    if not chunks:
        print("No text chunks were created.")
        return False

    print(f"Created {len(chunks)} chunks.")

    # Step 3: Generate a unique ID for this PDF
    file_hash = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    document_id = file_hash[:16]
    source_name = pdf_path.name

    # Step 4: Load embedding model
    print("Loading embedding model...")
    model = SentenceTransformer(MODEL_NAME)

    # Step 5: Convert chunks into vectors
    texts = [chunk["text"] for chunk in chunks]
    embeddings = model.encode(texts).tolist()

    # Step 6: Connect to ChromaDB
    client = chromadb.PersistentClient(
        path=str(DATABASE_PATH)
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME
    )
    # Delete old records before rebuilding the database
    # Delete only records belonging to this PDF
    old_records = collection.get(
        where={"document_id": document_id}
    )

    if old_records["ids"]:
        collection.delete(ids=old_records["ids"])
    # Step 7: Remove only this PDF's old records
    old_records = collection.get(
        where={"document_id": document_id}
    )

    if old_records["ids"]:
        collection.delete(ids=old_records["ids"])
        print("Updated existing PDF records.")

    # Step 8: Create unique chunk IDs
    chunk_ids = [
        f"{document_id}_{chunk['chunk_id']}"
        for chunk in chunks
    ]

    # Step 9: Store chunks, vectors and metadata
    collection.add(
        ids=chunk_ids,
        embeddings=embeddings,
        documents=texts,
        metadatas=[
            {
                "page": int(chunk["page"]),
                "source": source_name,
                "document_id": document_id
            }
            for chunk in chunks
        ]
    )

    print("Success! PDF added to vector database.")
    print(f"PDF: {source_name}")
    print(f"Stored {len(chunks)} chunks.")

    # Step 10: Display total stored chunks
    total_chunks = collection.count()
    print(f"Total chunks in database: {total_chunks}")

    return True


if __name__ == "__main__":

    pdf_path = input("Enter PDF path: ").strip().strip('"')
    build_vector_store(pdf_path)

