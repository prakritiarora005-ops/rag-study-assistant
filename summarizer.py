
import requests
from pdf_reader import extract_text_from_pdf

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3.2:3b"


def summarize_pdf(pdf_path):

    # Extract text from PDF
    pages = extract_text_from_pdf(pdf_path)

    if not pages:
        return "No readable text found in this PDF."

    # Combine extracted page text
    full_text = ""

    for page in pages:
        full_text += (
            f"\nPage {page['page']}:\n"
            f"{page['text']}\n"
        )

    # Limit input to avoid overwhelming the local model
    max_characters = 18000
    document_text = full_text[:max_characters]

    prompt = f"""
You are an AI study assistant.

Create a clear and useful summary of the following PDF.

Instructions:
1. Use only the information in the PDF.
2. Include the main topics and important facts.
3. Use simple language.
4. Organize the summary with headings and bullet points.
5. Do not invent information.
6. Mention if the PDF text was shortened due to length.

PDF CONTENT:
{document_text}

SUMMARY:
"""

    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL_NAME,
                "prompt": prompt,
                "stream": False
            },
            timeout=180
        )

        response.raise_for_status()

        return response.json()["response"].strip()

    except requests.exceptions.ConnectionError:
        return "Cannot connect to Ollama. Please make sure Ollama is running."

    except requests.exceptions.RequestException as error:
        return f"Error generating summary: {error}"


if __name__ == "__main__":

    pdf_path = input("Enter PDF path: ").strip().strip('"')

    print("\nGenerating PDF summary...")

    summary = summarize_pdf(pdf_path)

    print("\n========== PDF SUMMARY ==========\n")
    print(summary)
