
"""
UMKM Business Assistant with RAG
Cara menjalankan:
streamlit run project_app.py
"""

import os
import streamlit as st
from pathlib import Path
from dotenv import load_dotenv

from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings
)

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage
)

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader
)

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS


# ==========================================
# 1. KONFIGURASI APLIKASI
# ==========================================

st.set_page_config(
    page_title="UMKM Business Assistant",
    page_icon="💼",
    layout="centered"
)

st.title("💼 UMKM Business Assistant")

st.markdown(
    """
    Asisten digital untuk membantu UMKM memahami
    bisnis, pemasaran, dan pengelolaan usaha.
    """
)


# ==========================================
# 2. MEMBACA API KEY
# ==========================================

load_dotenv()

gemini_api_key = os.getenv("GEMINI_API_KEY")

if not gemini_api_key:
    st.error("GEMINI_API_KEY tidak ditemukan di file .env")
    st.stop()


# ==========================================
# 3. KONFIGURASI MODEL GEMINI
# ==========================================

client_gemini = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=gemini_api_key,
    temperature=0.7
)


# ==========================================
# 4. KONFIGURASI EMBEDDING
# ==========================================

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    google_api_key=gemini_api_key
)


# ==========================================
# 5. MEMBACA DOKUMEN KNOWLEDGE BASE
# ==========================================

@st.cache_resource
def load_vectorstore():

    folder_path = Path(__file__).resolve().parent / "knowledge_base"

    if not folder_path.exists():
        folder_path.mkdir()

    documents = []

    for file_path in folder_path.iterdir():

        if file_path.suffix.lower() == ".pdf":

            loader = PyPDFLoader(str(file_path))
            documents.extend(loader.load())

        elif file_path.suffix.lower() == ".txt":

            loader = TextLoader(
                str(file_path),
                encoding="utf-8"
            )
            documents.extend(loader.load())

        elif file_path.suffix.lower() == ".docx":

            loader = Docx2txtLoader(str(file_path))
            documents.extend(loader.load())

    if not documents:
        return None

    # Memecah dokumen menjadi potongan kecil
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = text_splitter.split_documents(documents)

    # Membuat vector database
    vectorstore = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    return vectorstore


# ==========================================
# 6. MEMUAT VECTOR DATABASE
# ==========================================

with st.spinner("Memuat knowledge base UMKM..."):
    vectorstore = load_vectorstore()

if vectorstore is None:
    st.warning(
        "Belum ada dokumen referensi. "
        "Masukkan PDF, DOCX, atau TXT ke folder knowledge_base."
    )
    st.stop()

st.success("Knowledge base berhasil dimuat.")


# ==========================================
# 7. SYSTEM PROMPT
# ==========================================

system_prompt = """
Kamu adalah UMKM Business Assistant.

Tugas kamu adalah membantu pengguna memahami
dan mengembangkan bisnis UMKM di Indonesia.

Gunakan bahasa Indonesia yang ramah,
jelas, praktis, dan mudah dipahami.

Jawablah pertanyaan berdasarkan konteks dokumen
referensi yang diberikan.

Jika informasi yang ditanyakan tidak tersedia
dalam dokumen referensi, sampaikan dengan jujur
bahwa informasi tersebut belum ditemukan.

Jangan mengarang isi dokumen atau sumber referensi.

Kamu boleh memberikan penjelasan umum tambahan,
tetapi bedakan dengan jelas dari informasi
yang berasal dari dokumen referensi.

Fokus pada:
- Ide dan peluang usaha
- Strategi pemasaran
- Branding produk
- Pengelolaan modal
- Perhitungan harga jual
- Keuntungan dan BEP
- Pengembangan UMKM
"""


# ==========================================
# 8. CHAT HISTORY
# ==========================================

if "chat_history" not in st.session_state:

    st.session_state["chat_history"] = [
        SystemMessage(content=system_prompt)
    ]


# ==========================================
# 9. MENAMPILKAN CHAT HISTORY
# ==========================================

for chat in st.session_state["chat_history"]:

    if isinstance(chat, SystemMessage):
        continue

    if isinstance(chat, HumanMessage):
        role = "user"

    elif isinstance(chat, AIMessage):
        role = "assistant"

    else:
        continue

    with st.chat_message(role):
        st.markdown(chat.text)


# ==========================================
# 10. INPUT PERTANYAAN
# ==========================================

user_prompt = st.chat_input(
    "Tanyakan sesuatu tentang UMKM atau bisnis..."
)


# ==========================================
# 11. PROSES RAG
# ==========================================

if user_prompt:

    # Menampilkan pertanyaan pengguna
    with st.chat_message("user"):
        st.markdown(user_prompt)

    # Menyimpan pertanyaan asli
    user_message = HumanMessage(
        content=user_prompt
    )

    st.session_state["chat_history"].append(
        user_message
    )

    try:

        with st.chat_message("assistant"):

            with st.spinner("Mencari informasi referensi..."):

                # Retrieval: mencari dokumen relevan
                retrieved_docs = vectorstore.similarity_search(
                    user_prompt,
                    k=4
                )

                # Menggabungkan isi dokumen
                context = "\n\n".join(
                    doc.page_content
                    for doc in retrieved_docs
                )

                # Membuat prompt yang berisi konteks
                rag_prompt = f"""
                Gunakan konteks berikut untuk menjawab
                pertanyaan pengguna.

                KONTEXT DOKUMEN:
                {context}

                PERTANYAAN:
                {user_prompt}

                Jawablah dengan bahasa Indonesia
                yang jelas dan mudah dipahami.
                """

                # Menyalin history untuk dikirim ke Gemini
                messages = st.session_state["chat_history"].copy()

                # Mengganti pertanyaan terakhir dengan prompt RAG
                messages[-1] = HumanMessage(
                    content=rag_prompt
                )

                # Mengirim prompt dan history ke Gemini
                response = client_gemini.invoke(
                    messages
                )

                # Menampilkan jawaban
                st.markdown(response.text)

                # Menampilkan sumber referensi
                with st.expander("📚 Sumber referensi"):

                    for doc in retrieved_docs:

                        source = Path(
                            doc.metadata.get("source", "Dokumen")
                        ).name

                        page = doc.metadata.get("page")

                        if page is not None:
                            st.write(
                                f"- {source} (Halaman {page + 1})"
                            )
                        else:
                            st.write(f"- {source}")

        # Menyimpan jawaban AI
        st.session_state["chat_history"].append(
            response
        )

    except Exception as e:

        st.error(
            "Terjadi kesalahan saat memproses pertanyaan."
        )

        st.caption(str(e))
