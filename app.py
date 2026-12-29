
from pathlib import Path
import streamlit as st
import os

from answer_generator import generate_answer
from vector_store import build_vector_store
from summarizer import summarize_pdf
from quiz_generator import generate_quiz
from flashcard_generator import generate_flashcards
from important_questions import generate_important_questions


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="RAG Study Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# CUSTOM CSS
# ==========================================


st.markdown("""
<style>

/* Main application */
.stApp {
    background: linear-gradient(135deg, #080d1c 0%, #10172b 55%, #17132e 100%);
    color: #f1f5f9;
    font-family: 'Segoe UI', sans-serif;
}

/* Remove top header background */
header[data-testid="stHeader"] {
    background: transparent;
}

/* Main content spacing */
.block-container {
    padding-top: 2.5rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #111a30;
    border-right: 1px solid #273653;
}

section[data-testid="stSidebar"] * {
    color: #e2e8f0;
}

section[data-testid="stSidebar"] h1 {
    color: #a5b4fc;
    font-weight: 800;
}

/* Main headings */
h1 {
    color: #a5b4fc !important;
    font-weight: 800 !important;
    letter-spacing: -1px;
}

h2, h3 {
    color: #e2e8f0 !important;
    font-weight: 700 !important;
}

/* Paragraphs and labels */
p, label, .stMarkdown {
    color: #cbd5e1;
}

/* Dashboard cards */
div[data-testid="stMetric"] {
    background: linear-gradient(145deg, #1c2948, #202044);
    border: 1px solid #35466c;
    padding: 24px;
    border-radius: 18px;
    box-shadow: 0 8px 24px rgba(0,0,0,0.18);
}

div[data-testid="stMetricLabel"] {
    color: #a5b4fc !important;
}

div[data-testid="stMetricValue"] {
    color: #ffffff !important;
    font-size: 2rem;
    font-weight: 800;
}

/* Buttons */
.stButton > button,
.stDownloadButton > button {
    background: linear-gradient(90deg, #6366f1, #9333ea);
    color: white !important;
    border: none;
    border-radius: 12px;
    padding: 10px 22px;
    font-weight: 700;
    transition: 0.25s ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: linear-gradient(90deg, #818cf8, #a855f7);
    transform: translateY(-2px);
    box-shadow: 0 5px 18px rgba(129, 140, 248, 0.3);
}

/* Input fields */
.stTextInput input,
.stTextArea textarea,
.stSelectbox div[data-baseweb="select"] {
    background-color: #1b2742 !important;
    color: white !important;
    border: 1px solid #3b4b70 !important;
    border-radius: 10px !important;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: #17233c;
    border: 1px dashed #7184bd;
    border-radius: 16px;
    padding: 14px;
}

/* Radio navigation */
section[data-testid="stSidebar"] div[role="radiogroup"] label {
    background: #1a2743;
    padding: 9px 12px;
    border-radius: 10px;
    margin-bottom: 7px;
    transition: 0.2s;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background: #303d65;
}

/* Expanders */
div[data-testid="stExpander"] {
    background: #17233c;
    border: 1px solid #344568;
    border-radius: 14px;
}

/* Chat messages */
div[data-testid="stChatMessage"] {
    background: #192541;
    border: 1px solid #344568;
    border-radius: 15px;
    padding: 12px;
}

/* Horizontal separators */
hr {
    border-color: #2c3b5d;
    margin-top: 25px;
    margin-bottom: 25px;
}

/* Success and info messages */
div[data-testid="stAlert"] {
    border-radius: 12px;
}

/* Scrollbar */
::-webkit-scrollbar {
    width: 8px;
}
::-webkit-scrollbar-thumb {
    background: #5969a0;
    border-radius: 10px;
}


/* Modern dashboard hero and tool cards */
.dashboard-hero {
    padding: 34px;
    border-radius: 22px;
    background: linear-gradient(120deg, #252c59, #49317c, #263e70);
    border: 1px solid #5969a0;
    margin-bottom: 26px;
    box-shadow: 0 10px 30px rgba(0,0,0,0.2);
}
.dashboard-hero h1 {
    color: #ffffff !important;
    font-size: 38px;
    margin: 0 0 10px 0;
}
.dashboard-hero p {
    color: #e0e7ff;
    font-size: 16px;
    margin: 0;
}
.dashboard-card {
    background: linear-gradient(145deg, #1b2947, #242344);
    border: 1px solid #394b73;
    border-radius: 18px;
    padding: 22px;
    min-height: 145px;
    margin-bottom: 10px;
    transition: all 0.25s ease;
}
.dashboard-card:hover {
    border-color: #9585ff;
    box-shadow: 0 10px 25px rgba(99,102,241,0.18);
}
.dashboard-card h3 {
    color: #c4b5fd !important;
    font-size: 19px;
    margin-top: 0;
}
.dashboard-card p {
    color: #cbd5e1;
    font-size: 14px;
}

</style>
""", unsafe_allow_html=True)



# ==========================================
# NAVIGATION CALLBACK
# ==========================================
def navigate_to(page_name):
    # Streamlit runs this callback before recreating the sidebar radio.
    st.session_state.page = page_name


# ==========================================
# SESSION STATE
# ==========================================

defaults = {
    "messages": [],
    "processed_files": [],
    "generated_quiz": [],
    "quiz_version": 0,
    "quiz_result": None,
    "quiz_pdf": None,
    "pdf_summary": "",
    "summary_file": None,
    "generated_flashcards": [],
    "flashcards_file": None,
    "important_questions": [],
    "important_questions_file": None,
    "page": "Dashboard"
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("📚 RAG Assistant")

st.sidebar.caption(
    "Your personal AI learning companion"
)

st.sidebar.divider()

pages = [
    "Dashboard",
    "Upload PDFs",
    "PDF Summarizer",
    "AI Quiz",
    "Flashcards",
    "Important Questions",
    "Chat with PDF"
]

selected_page = st.sidebar.radio(
    "Navigation",
    pages,
    key="page"
)


# ==========================================
# PDF UPLOAD
# ==========================================

st.sidebar.divider()
st.sidebar.subheader("📤 Upload Study Materials")

uploaded_files = st.sidebar.file_uploader(
    "Choose PDF files",
    type=["pdf"],
    accept_multiple_files=True
)

if st.sidebar.button(
    "⚙️ Process PDFs",
    use_container_width=True
):

    if not uploaded_files:
        st.sidebar.warning(
            "Please upload at least one PDF first."
        )

    else:

        upload_folder = Path("uploads")
        upload_folder.mkdir(exist_ok=True)

        successful_files = []
        failed_files = []

        for uploaded_file in uploaded_files:

            pdf_path = (
                upload_folder /
                Path(uploaded_file.name).name
            )

            with open(pdf_path, "wb") as file:
                file.write(uploaded_file.getvalue())

            try:

                with st.spinner(
                    f"Processing {uploaded_file.name}..."
                ):

                    success = build_vector_store(
                        str(pdf_path)
                    )

                if success:
                    successful_files.append(
                        uploaded_file.name
                    )
                else:
                    failed_files.append(
                        uploaded_file.name
                    )

            except Exception as error:

                failed_files.append(
                    uploaded_file.name
                )

                st.sidebar.error(
                    f"{uploaded_file.name}: {error}"
                )

        if successful_files:

            st.session_state.processed_files = list(
                dict.fromkeys(
                    st.session_state.processed_files
                    + successful_files
                )
            )

            st.session_state.messages = []

            st.sidebar.success(
                f"{len(successful_files)} PDF(s) processed!"
            )

        if failed_files:

            st.sidebar.error(
                "Failed: " + ", ".join(failed_files)
            )


# ==========================================
# SIDEBAR DOCUMENT LIST
# ==========================================

st.sidebar.divider()
st.sidebar.subheader("📂 Uploaded Documents")

if st.session_state.processed_files:

    for filename in st.session_state.processed_files:
        st.sidebar.caption(f"📄 {filename}")

else:

    st.sidebar.info(
        "Upload and process PDFs to get started."
    )

st.sidebar.divider()

st.sidebar.caption(
    "Powered by RAG + Ollama + Streamlit"
)


# ==========================================
# MAIN HEADER
# ==========================================

st.markdown(
    """
    <div style="padding: 12px 0;">
        <h1 style="color: #8B9CFF;">
            📚 RAG Study Assistant
        </h1>
        <p style="color: #AAB2C8; font-size: 16px;">
            Your intelligent AI-powered learning companion.
            Learn smarter with your study materials.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

st.divider()


# ==========================================
# HELPER FUNCTION
# ==========================================

def select_pdf(label, key):

    if not st.session_state.processed_files:

        st.warning(
            "Please upload and process a PDF first."
        )

        return None

    return st.selectbox(
        label,
        st.session_state.processed_files,
        key=key
    )


# ==========================================
# DASHBOARD
# ==========================================

if selected_page == "Dashboard":

    st.markdown("""
    <div class="dashboard-hero">
        <h1>📚 RAG Study Assistant</h1>
        <p>Your intelligent AI-powered learning companion.
        Learn smarter, revise faster and prepare confidently.</p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("👋 Welcome to Your Study Dashboard")
    st.write("Manage your study materials and explore your AI learning tools.")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("📄 Processed PDFs", len(st.session_state.processed_files))

    with col2:
        st.metric("🤖 AI Study Tools", 5)

    with col3:
        st.metric("💬 Chat Messages", len(st.session_state.messages))

    st.divider()
    st.subheader("🚀 Explore Your AI Study Tools")
    st.caption("Choose a tool to start learning.")

    row1 = st.columns(2)

    with row1[0]:
        st.markdown("""
        <div class="dashboard-card">
            <h3>📑 PDF Summarizer</h3>
            <p>Turn lengthy study documents into simple,
            easy-to-understand summaries.</p>
        </div>
        """, unsafe_allow_html=True)
        st.button(
            "Open Summarizer →",
            key="dash_summary",
            use_container_width=True,
            on_click=navigate_to,
            args=("PDF Summarizer",)
        )

    with row1[1]:
        st.markdown("""
        <div class="dashboard-card">
            <h3>📝 AI Quiz Generator</h3>
            <p>Generate multiple-choice questions and
            test your understanding.</p>
        </div>
        """, unsafe_allow_html=True)
        st.button(
            "Open AI Quiz →",
            key="dash_quiz",
            use_container_width=True,
            on_click=navigate_to,
            args=("AI Quiz",)
        )

    row2 = st.columns(2)

    with row2[0]:
        st.markdown("""
        <div class="dashboard-card">
            <h3>🗂️ Flashcard Generator</h3>
            <p>Create question-and-answer cards
            for quick revision and memorization.</p>
        </div>
        """, unsafe_allow_html=True)
        st.button(
            "Open Flashcards →",
            key="dash_flashcards",
            use_container_width=True,
            on_click=navigate_to,
            args=("Flashcards",)
        )

    with row2[1]:
        st.markdown("""
        <div class="dashboard-card">
            <h3>📚 Important Questions</h3>
            <p>Generate important exam questions
            with answers from your study notes.</p>
        </div>
        """, unsafe_allow_html=True)
        st.button(
            "Explore Questions →",
            key="dash_important",
            use_container_width=True,
            on_click=navigate_to,
            args=("Important Questions",)
        )

    row3 = st.columns(2)

    with row3[0]:
        st.markdown("""
        <div class="dashboard-card">
            <h3>💬 Chat with PDF</h3>
            <p>Ask questions about your uploaded PDFs
            and receive context-based answers.</p>
        </div>
        """, unsafe_allow_html=True)
        st.button(
            "Start PDF Chat →",
            key="dash_chat",
            use_container_width=True,
            on_click=navigate_to,
            args=("Chat with PDF",)
        )

    with row3[1]:
        st.markdown("""
        <div class="dashboard-card">
            <h3>📤 Upload Documents</h3>
            <p>Add your study PDFs and build your
            personal document knowledge base.</p>
        </div>
        """, unsafe_allow_html=True)
        st.button(
            "Upload Study PDFs →",
            key="dash_upload",
            use_container_width=True,
            on_click=navigate_to,
            args=("Upload PDFs",)
        )

    st.divider()
    st.markdown("""
    <div style="text-align:center; padding:15px;">
        <p style="color:#94a3b8;">
            ✨ Powered by Retrieval-Augmented Generation (RAG)
        </p>
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# UPLOAD PDF PAGE
# ==========================================

elif selected_page == "Upload PDFs":

    st.header("📤 Upload Study Materials")

    st.write(
        "Upload PDF documents using the sidebar, "
        "then click Process PDFs."
    )

    if st.session_state.processed_files:

        st.subheader("Processed Documents")

        for filename in st.session_state.processed_files:
            st.write(f"📄 {filename}")

    else:

        st.info(
            "No documents have been processed yet."
        )


# ==========================================
# PDF SUMMARIZER
# ==========================================

elif selected_page == "PDF Summarizer":

    st.header("📑 PDF Summarizer")

    st.write(
        "Generate an AI-powered summary of your study material."
    )

    selected_pdf = select_pdf(
        "Select a PDF to summarize",
        "summary_pdf"
    )

    if selected_pdf:

        if st.button("✨ Generate PDF Summary"):

            pdf_path = Path("uploads") / selected_pdf

            with st.spinner("Generating PDF summary..."):

                summary = summarize_pdf(str(pdf_path))

            st.session_state.pdf_summary = summary
            st.session_state.summary_file = selected_pdf

        if (
            st.session_state.pdf_summary
            and st.session_state.get("summary_file") == selected_pdf
        ):

            st.subheader("📖 Document Summary")
            st.markdown(st.session_state.pdf_summary)


# ==========================================
# AI QUIZ GENERATOR
# ==========================================

elif selected_page == "AI Quiz":

    st.header("📝 AI Quiz Generator")

    st.write(
        "Generate MCQ questions from your uploaded PDF "
        "and test your knowledge."
    )

    selected_pdf = select_pdf(
        "Select PDF for quiz",
        "quiz_pdf_select"
    )

    if selected_pdf:

        number_of_questions = st.selectbox(
            "Number of Questions",
            [5, 10, 15],
            key="quiz_question_count"
        )

        if st.button("✨ Generate Quiz"):

            pdf_path = Path("uploads") / selected_pdf

            with st.spinner("Generating your quiz..."):

                try:
                    questions = generate_quiz(
                        str(pdf_path),
                        number_of_questions
                    )

                    st.session_state.generated_quiz = questions
                    st.session_state.quiz_result = None
                    st.session_state.quiz_pdf = selected_pdf

                except Exception as error:
                    st.error(f"Quiz generation failed: {error}")

        quiz = st.session_state.generated_quiz

        if (
            quiz
            and st.session_state.get("quiz_pdf") == selected_pdf
        ):

            st.divider()
            st.subheader("📝 Answer the Questions")

            with st.form("quiz_form"):

                user_answers = {}

                for i, question in enumerate(quiz):

                    st.markdown(
                        f"### Q{i + 1}. {question['question']}"
                    )

                    options = question["options"]

                    selected = st.radio(
                        "Choose your answer:",
                        options=list(options.keys()),
                        format_func=lambda key, opts=options: (
                            f"{key}. {opts[key]}"
                        ),
                        key=f"quiz_answer_{i}",
                        index=None
                    )

                    user_answers[i] = selected

                    st.divider()

                submitted = st.form_submit_button(
                    "✅ Submit Answers",
                    use_container_width=True
                )

            if submitted:

                score = 0

                for i, question in enumerate(quiz):

                    if user_answers[i] == question["answer"]:
                        score += 1

                st.session_state.quiz_result = {
                    "score": score,
                    "answers": user_answers
                }

            if st.session_state.quiz_result is not None:

                result = st.session_state.quiz_result

                score = result["score"]
                total = len(quiz)

                st.divider()
                st.subheader("📊 Quiz Result")

                st.success(
                    f"Your Score: {score}/{total} "
                    f"({score / total * 100:.1f}%)"
                )

                st.subheader("📖 Answer Review")

                for i, question in enumerate(quiz):

                    correct_answer = question["answer"]
                    selected_answer = result["answers"][i]

                    st.markdown(
                        f"**Q{i + 1}. {question['question']}**"
                    )

                    if selected_answer is None:
                        st.write("Your answer: Not answered")
                    else:
                        st.write(
                            f"Your answer: {selected_answer}. "
                            f"{question['options'][selected_answer]}"
                        )

                    st.write(
                        f"Correct answer: {correct_answer}. "
                        f"{question['options'][correct_answer]}"
                    )

                    if selected_answer == correct_answer:
                        st.success("Correct answer!")
                    else:
                        st.error("Incorrect answer!")

                    st.divider()

                if st.button("🔄 Generate New Quiz"):
                    st.session_state.generated_quiz = []
                    st.session_state.quiz_result = None
                    st.session_state.quiz_pdf = None
                    st.rerun()


# ==========================================
# FLASHCARD GENERATOR
# ==========================================

elif selected_page == "Flashcards":

    st.header("🗂️ AI Flashcard Generator")

    st.write(
        "Generate question-and-answer flashcards from your PDF."
    )

    selected_pdf = select_pdf(
        "Select PDF for flashcards",
        "flashcard_pdf_select"
    )

    if selected_pdf:

        number_of_cards = st.selectbox(
            "Number of Flashcards",
            [5, 10, 15],
            key="flashcard_count"
        )

        if st.button("✨ Generate Flashcards"):

            pdf_path = Path("uploads") / selected_pdf

            with st.spinner("Creating flashcards..."):

                cards = generate_flashcards(
                    str(pdf_path),
                    number_of_cards
                )

            st.session_state.generated_flashcards = cards
            st.session_state.flashcards_file = selected_pdf

        cards = st.session_state.generated_flashcards

        if (
            cards
            and st.session_state.get("flashcards_file") == selected_pdf
        ):

            st.subheader("📚 Your Flashcards")

            for index, card in enumerate(cards, start=1):

                with st.expander(f"Card {index}: {card['question']}"):

                    st.markdown("**Answer:**")
                    st.write(card["answer"])


# ==========================================
# IMPORTANT QUESTIONS GENERATOR
# ==========================================

elif selected_page == "Important Questions":

    st.header("📝 AI Important Questions Generator")

    st.write(
        "Generate important university exam questions "
        "with answers from your PDF."
    )

    important_pdf = select_pdf(
        "Select PDF for important questions",
        "important_questions_pdf"
    )

    if important_pdf:

        number_of_questions = st.slider(
            "Number of questions",
            min_value=5,
            max_value=20,
            value=10,
            key="important_questions_count"
        )

        if st.button("✨ Generate Important Questions"):

            pdf_path = Path("uploads") / important_pdf

            with st.spinner(
                "Preparing important questions and answers..."
            ):

                questions = generate_important_questions(
                    str(pdf_path),
                    number_of_questions
                )

            st.session_state.important_questions = questions
            st.session_state.important_questions_file = important_pdf

        questions = st.session_state.important_questions

        if (
            questions
            and st.session_state.get("important_questions_file")
            == important_pdf
        ):

            st.subheader("📚 Important Questions with Answers")

            for index, item in enumerate(questions, start=1):

                with st.expander(
                    f"Q{index}. {item['question']}"
                ):

                    st.markdown("**Answer:**")
                    st.write(item["answer"])


# ==========================================
# CHAT WITH STUDY NOTES
# ==========================================

elif selected_page == "Chat with PDF":

    st.header("💬 Chat with Your Study Notes")

    st.caption(
        "Ask questions about your uploaded PDFs. "
        "You can also ask follow-up questions."
    )

    if not st.session_state.processed_files:

        st.info(
            "Upload and process a PDF first."
        )

    else:

        for message in st.session_state.messages:

            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        question = st.chat_input(
            "Ask something about your notes..."
        )

        if question:

            st.session_state.messages.append({
                "role": "user",
                "content": question
            })

            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):

                with st.spinner(
                    "Searching your notes and generating answer..."
                ):

                    chat_history = (
                        st.session_state.messages[:-1]
                    )

                    answer = generate_answer(
                        question,
                        chat_history
                    )

                st.markdown(answer)

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer
            })

        if st.button("🗑️ Clear Chat"):

            st.session_state.messages = []
            st.rerun()
