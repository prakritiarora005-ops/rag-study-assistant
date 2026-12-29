
from retriever import search_notes

questions = [
    "Who is the head of the AIML department?",
    "What is the minimum attendance required?",
    "What is the condonation fee?",
    "What is the date of the incident?"
]

for question in questions:

    print("\n" + "=" * 60)
    print("QUESTION:", question)

    results = search_notes(question, top_k=3)

    for number, result in enumerate(results, start=1):

        print(f"\nResult {number}")
        print("Source:", result["source"])
        print("Page:", result["page"])
        print("RRF Score:", round(result["rrf_score"], 5))
        print("Rerank Score:", round(result["rerank_score"], 4))
        print("Semantic Rank:", result["semantic_rank"])
        print("BM25 Rank:", result["bm25_rank"])
        print("Content:", result["text"][:300])
