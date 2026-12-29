

import requests
from retriever import search_notes

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3.2:3b"


def generate_answer(question, chat_history=None):

    # Build a search query using conversation context
    retrieval_question = question

    if chat_history:
        previous_questions = [
            message["content"]
            for message in chat_history
            if message["role"] == "user"
        ]

        if previous_questions:
            retrieval_question = (
                previous_questions[-1] + " " + question
            )

    # Retrieve relevant PDF passages
    results = search_notes(retrieval_question, top_k=3)
    
    if not results:
        return "I could not find relevant information in your notes."

    # Prepare PDF context with source citations
    context = ""

    for result in results:
        context += (
            f"\n[Source: {result['source']}, "
            f"Page: {result['page']}]\n"
            f"{result['text']}\n"
        )

    # Prepare previous conversation
    history_text = ""

    if chat_history:
        for message in chat_history[-6:]:
            role = message["role"].capitalize()
            content = message["content"]
            history_text += f"\n{role}: {content}"

    # Create prompt
    prompt = f"""
You are an intelligent RAG Study Assistant.

Answer the student's question using ONLY the information
available in the retrieved PDF context.

You may use conversation history to understand follow-up
questions, but conversation history is not a source of facts.

Rules:
1. Answer using ONLY the retrieved PDF context.
2. Never use your general knowledge to fill missing information.
3. If the answer is not present in the retrieved context,
   clearly say: "This information is not available in the uploaded PDFs."
4. Do not invent numbers, dates, fees, names, or policies.
5. Read all relevant retrieved passages before answering.
6. For attendance-related questions, carefully distinguish
   minimum attendance from condonation rules.
7. If the question asks about a specific condition,
   include all relevant conditions and exceptions.
8. Keep answers simple, accurate, and well structured.
9. Cite the exact PDF filename and page number.
10. Never cite a page that does not support the answer.

Previous Conversation:
{history_text}

Retrieved PDF Context:
{context}

Current Student Question:
{question}

Answer:
"""

    # Send prompt to Ollama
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

        answer = response.json()["response"]

        return answer.strip()

    except requests.exceptions.ConnectionError:
        return "Cannot connect to Ollama. Please make sure Ollama is running."

    except requests.exceptions.RequestException as error:
        return f"Error communicating with Ollama: {error}"


if __name__ == "__main__":

    print("\nWelcome to your RAG Study Assistant!")

    chat_history = []

    while True:

        question = input("\nAsk your question (or type exit): ").strip()

        if question.lower() == "exit":
            print("Thank you for using the Study Assistant!")
            break

        if question:

            answer = generate_answer(question, chat_history)

            print("\nAI Answer:")
            print(answer)

            chat_history.append({
                "role": "user",
                "content": question
            })

            chat_history.append({
                "role": "assistant",
                "content": answer
            })
