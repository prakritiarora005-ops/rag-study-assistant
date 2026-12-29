
import requests
import json
from pdf_reader import extract_text_from_pdf

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3.2:3b"


def generate_quiz(pdf_path, number_of_questions=10):

    pages = extract_text_from_pdf(pdf_path)

    if not pages:
        return []

    content = "\n".join(
        page["text"] for page in pages
    )

    content = content[:14000]

    prompt = f"""
You are an exam question generator.

Create {number_of_questions} MCQs using ONLY the PDF content.

STRICT RULES:
1. Every question must be directly supported by the PDF.
2. Never invent facts, dates, amounts or deadlines.
3. Do not ask about information missing from the PDF.
4. Give exactly four options per question.
5. Only one answer must be correct.
6. Correct answer must be A, B, C or D.
7. Return valid JSON only. No markdown or explanations.

Required JSON format:
{{
  "questions": [
    {{
      "question": "Question text",
      "options": {{
        "A": "Option A",
        "B": "Option B",
        "C": "Option C",
        "D": "Option D"
      }},
      "answer": "A"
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

        for q in questions:

            if (
                isinstance(q, dict)
                and q.get("answer") in ["A", "B", "C", "D"]
                and isinstance(q.get("options"), dict)
                and all(
                    option in q["options"]
                    for option in ["A", "B", "C", "D"]
                )
                and q.get("question")
            ):
                valid_questions.append(q)

        return valid_questions

    except (requests.exceptions.RequestException, ValueError, KeyError) as error:
        print("Quiz generation error:", error)
        return []


if __name__ == "__main__":

    pdf_path = input("Enter PDF path: ").strip().strip('"')

    print("\nGenerating quiz...")

    quiz = generate_quiz(pdf_path)

    print("\n========== AI GENERATED QUIZ ==========\n")

    for index, question in enumerate(quiz, start=1):

        print(f"Q{index}. {question['question']}")

        for key, value in question["options"].items():
            print(f"{key}. {value}")

        print("Answer:", question["answer"])
        print()

