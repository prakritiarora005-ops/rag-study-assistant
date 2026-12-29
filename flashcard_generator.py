
import requests
import json
from pdf_reader import extract_text_from_pdf

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3.2:3b"


def generate_flashcards(pdf_path, number_of_cards=10):

    pages = extract_text_from_pdf(pdf_path)

    if not pages:
        return []

    content = "\n".join(
        page["text"] for page in pages
    )

    content = content[:14000]

    prompt = f"""
You are an AI study assistant.

Create {number_of_cards} flashcards using ONLY the information
provided in the PDF.

Rules:
1. Every answer must be supported by the PDF.
2. Do not invent facts.
3. Use simple and clear language.
4. Keep questions short.
5. Return valid JSON only.

Required JSON format:

{{
    "flashcards": [
        {{
            "question": "What is RAG?",
            "answer": "Retrieval Augmented Generation."
        }}
    ]
}}

PDF CONTENT:
{content}
"""

    try:

        response = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL_NAME,
                "prompt": prompt,
                "format": "json",
                "stream": False
            },
            timeout=180
        )

        response.raise_for_status()

        result = json.loads(
            response.json()["response"]
        )

        cards = result.get("flashcards", [])

        valid_cards = []

        for card in cards:

            if (
                isinstance(card, dict)
                and isinstance(card.get("question"), str)
                and isinstance(card.get("answer"), str)
                and card["question"].strip()
                and card["answer"].strip()
            ):

                valid_cards.append({
                    "question": card["question"].strip(),
                    "answer": card["answer"].strip()
                })

        return valid_cards[:number_of_cards]

    except (
        requests.exceptions.RequestException,
        ValueError,
        KeyError
    ) as error:

        print("Flashcard generation error:", error)

        return []


if __name__ == "__main__":

    pdf_path = input("Enter PDF path: ").strip().strip('"')

    print("\nGenerating flashcards...")

    cards = generate_flashcards(pdf_path)

    for index, card in enumerate(cards, start=1):

        print(f"\nCard {index}")
        print("Question:", card["question"])
        print("Answer:", card["answer"])
