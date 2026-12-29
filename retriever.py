
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer, CrossEncoder

from rank_bm25 import BM25Okapi
import re

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DATABASE_PATH = Path("chroma_db")
COLLECTION_NAME = "study_notes"

# Load the embedding model once
model = SentenceTransformer(MODEL_NAME)

# Load Cross-Encoder reranking model
RERANKER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

reranker = CrossEncoder(RERANKER_NAME)

def tokenize(text):
    """
    Convert text into lowercase words.
    Remove punctuation and split into tokens.
    """

    return re.findall(r"\b\w+\b", text.lower())

def bm25_search(question, documents, top_k=10):

    # Tokenize all PDF chunks
    tokenized_documents = [
        tokenize(document)
        for document in documents
    ]

    # Create BM25 model
    bm25 = BM25Okapi(tokenized_documents)

    # Tokenize user question
    tokenized_question = tokenize(question)

    # Calculate relevance scores
    scores = bm25.get_scores(tokenized_question)

    # Sort document indexes by score
    ranked_indexes = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )

    # Return top results
    results = []

    for index in ranked_indexes[:top_k]:

        if scores[index] > 0:

            results.append({
                "index": index,
                "bm25_score": float(scores[index])
            })

    return results
def rerank_results(question, candidates, top_k=3):

    if not candidates:
        return []

    # Prepare question-document pairs
    pairs = [
        [question, item["text"]]
        for item in candidates
    ]

    # Predict relevance scores
    scores = reranker.predict(pairs)

    # Attach reranking scores
    for item, score in zip(candidates, scores):
        item["rerank_score"] = float(score)

    # Sort by Cross-Encoder score
    ranked_results = sorted(
        candidates,
        key=lambda item: item["rerank_score"],
        reverse=True
    )

    return ranked_results[:top_k]

def search_notes(question, top_k=3):

    # Connect to ChromaDB
    client = chromadb.PersistentClient(
        path=str(DATABASE_PATH)
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME
    )

    total_chunks = collection.count()

    if total_chunks == 0:
        print("No notes found. Upload a PDF first.")
        return []

    # Retrieve all stored chunks and metadata
    all_records = collection.get(
        include=["documents", "metadatas"]
    )

    documents = all_records["documents"]
    ids = all_records["ids"]
    metadatas = all_records["metadatas"]

    # Number of candidates to collect from each search method
    candidate_k = min(max(top_k * 5, 10), total_chunks)

    # STEP 1: Semantic Search
    question_embedding = model.encode(question).tolist()

    semantic_results = collection.query(
        query_embeddings=[question_embedding],
        n_results=candidate_k,
        include=["documents", "metadatas", "distances"]
    )

    # STEP 2: BM25 Keyword Search
    bm25_results = bm25_search(
        question,
        documents,
        top_k=candidate_k
    )

    # STEP 3: Reciprocal Rank Fusion
    rrf_scores = {}
    semantic_ranks = {}
    bm25_ranks = {}

    rrf_k = 60

    # Add semantic ranking
    for rank, chunk_id in enumerate(
        semantic_results["ids"][0], start=1
    ):

        rrf_scores[chunk_id] = (
            rrf_scores.get(chunk_id, 0)
            + 1 / (rrf_k + rank)
        )

        semantic_ranks[chunk_id] = rank

    # Add BM25 ranking
    for rank, result in enumerate(bm25_results, start=1):

        chunk_id = ids[result["index"]]

        rrf_scores[chunk_id] = (
            rrf_scores.get(chunk_id, 0)
            + 1 / (rrf_k + rank)
        )

        bm25_ranks[chunk_id] = rank

    # STEP 4: Prepare combined results
    matches = {}

    for i, chunk_id in enumerate(ids):

        if chunk_id not in rrf_scores:
            continue

        metadata = metadatas[i]

        matches[chunk_id] = {
            "text": documents[i],
            "page": metadata.get("page", "Unknown"),
            "source": metadata.get("source", "Unknown"),
            "document_id": metadata.get("document_id", "unknown"),
            "distance": None,
            "keyword_score": 0,
            "rrf_score": rrf_scores[chunk_id],
            "semantic_rank": semantic_ranks.get(chunk_id),
            "bm25_rank": bm25_ranks.get(chunk_id)
        }

    # Add semantic distances
    for i, chunk_id in enumerate(semantic_results["ids"][0]):

        matches[chunk_id]["distance"] = (
            semantic_results["distances"][0][i]
        )

    # Add BM25 scores for debugging
    for result in bm25_results:

        chunk_id = ids[result["index"]]

        matches[chunk_id]["keyword_score"] = (
            result["bm25_score"]
        )

    # STEP 5: Sort using RRF score
    ranked_matches = sorted(
        matches.values(),
        key=lambda item: item["rrf_score"],
        reverse=True
    )

    # STEP 6: Cross-Encoder Reranking
    final_results = rerank_results(
        question,
        ranked_matches,
        top_k=top_k
    )

    return final_results

if __name__ == "__main__":

    client = chromadb.PersistentClient(
        path=str(DATABASE_PATH)
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME
    )

    records = collection.get(
        include=["documents"]
    )

    documents = records["documents"]

    question = input("Enter your question: ")

    results = bm25_search(
        question,
        documents,
        top_k=5
    )

    print("\nBM25 SEARCH RESULTS")

    for number, result in enumerate(results, start=1):

        index = result["index"]

        print(f"\nResult {number}")
        print("BM25 Score:", round(result["bm25_score"], 4))
        print("Content:", documents[index][:300])

if __name__ == "__main__":

    question = "What is the date of the incident?"

    candidates = [
        {
            "text": "Date of Incident: January 25th, 2025",
            "source": "Incident Report.pdf",
            "page": 1
        },
        {
            "text": "Draft a public-facing statement to address the incident.",
            "source": "Incident Report.pdf",
            "page": 2
        },
        {
            "text": "Placement registration opens in the first week of August.",
            "source": "sample.pdf",
            "page": 4
        }
    ]

    results = rerank_results(
        question,
        candidates,
        top_k=3
    )

    print("\nCROSS-ENCODER RESULTS")

    for number, result in enumerate(results, start=1):

        print(f"\nResult {number}")
        print("Source:", result["source"])
        print("Page:", result["page"])
        print("Rerank Score:", round(result["rerank_score"], 4))
        print("Text:", result["text"])
