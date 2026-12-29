
import requests
import json
from pdf_reader import extract_text_from_pdf

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3.2:3b"


def generate_important_questions(pdf_path, number_of_questions=10):

    pages = extract_text_from_pdf(pdf_path)

    if not pages:
        return []

    content = "\n".join(
        page["text"] for page in pages
    )

    content = content[:16000]

    prompt = f"""
You are an expert university exam preparation assistant.

Read the provided PDF and generate {number_of_questions}
important exam-oriented questions WITH their answers.

Rules:
1. Use ONLY information available in the PDF.
2. Do not invent facts or answers.
3. Include important concepts, definitions, facts and topics.
4. Write clear questions suitable for university exams.
5. Answers should be detailed but easy to understand.
6. If the PDF does not contain enough information,
   generate fewer questions instead of inventing content.
7. Return valid JSON only.

Required JSON format:

{{
    "questions": [
        {{
            "question": "What is ...?",
            "answer": "..."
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

        questions = result.get("questions", [])

        valid_questions = []

        for item in questions:

            if (
                isinstance(item, dict)
                and isinstance(item.get("question"), str)
                and isinstance(item.get("answer"), str)
                and item["question"].strip()
                and item["answer"].strip()
            ):

                valid_questions.append({
                    "question": item["question"].strip(),
                    "answer": item["answer"].strip()
                })

        return valid_questions[:number_of_questions]

    except (
        requests.exceptions.RequestException,
        ValueError,
        KeyError
    ) as error:

        print("Important questions error:", error)

        return []


if __name__ == "__main__":

    pdf_path = input("Enter PDF path: ").strip().strip('"')

    print("\nGenerating important questions...")

    questions = generate_important_questions(pdf_path)

    for index, item in enumerate(questions, start=1):

        print(f"\nQuestion {index}:")
        print(item["question"])

        print("\nAnswer:")
        print(item["answer"])

        print("-" * 50)
