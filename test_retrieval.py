
from retriever import search_notes

questions = [
    "What is the minimum attendance required?",
    "What is the condonation fee?",
    "Who is the head of the AIML department?",
    "What scholarship is available for students scoring 95%?",
    "What is the incident date?"
]

for question in questions:

    print("\n" + "=" * 60)
    print("QUESTION:", question)

    results = search_notes(question, top_k=3)

    for result in results:
        print("\nSource:", result["source"])
        print("Page:", result["page"])
        if result["distance"] is not None:
            print("Distance:", round(result["distance"], 4))
        else:
            print("Distance: Not available (keyword match only)")

        print("Keyword Score:", result["keyword_score"])
        print("Text:", result["text"][:300])

