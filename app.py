"""Asisten UMKM: Chatbot konsultasi bisnis berbasis RAG menggunakan Streamlit, FAISS, dan Gemini."""

import html
import json
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

from umkm_tools import TOOL_MAP, UMKM_FINANCE_TOOLS


# 1. KONFIGURASI HALAMAN & DIREKTORI

st.set_page_config(
    page_title="Asisten UMKM",
    page_icon=":material/storefront:",
    layout="centered",
    initial_sidebar_state="expanded",
)

PROJECT_DIR = Path(__file__).resolve().parent
VECTORSTORE_DIR = PROJECT_DIR / "vectorstore"

load_dotenv(PROJECT_DIR / ".env")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

STARTER_TOPICS = [
    {
        "icon": ":material/calculate:",
        "label": "Menghitung harga jual & BEP produk",
        "prompt": "Bagaimana cara menghitung harga jual produk dan titik impas (BEP) untuk UMKM?",
    },
    {
        "icon": ":material/verified_user:",
        "label": "Syarat & alur mengurus NIB di OSS",
        "prompt": "Apa saja langkah dan syarat mengurus NIB melalui sistem OSS untuk usaha kecil?",
    },
    {
        "icon": ":material/account_balance_wallet:",
        "label": "Memisahkan kas usaha & pribadi",
        "prompt": "Bagaimana cara membuat pembukuan sederhana agar arus kas usaha tidak tercampur dengan uang pribadi?",
    },
    {
        "icon": ":material/campaign:",
        "label": "Strategi branding UMKM pemula",
        "prompt": "Bagaimana strategi branding dan pemasaran di media sosial yang efektif untuk UMKM pemula?",
    },
    {
        "icon": ":material/price_change:",
        "label": "Simulasi HPP & harga jual (contoh)",
        "prompt": "Hitung HPP untuk produksi 100 pcs dengan bahan baku Rp600.000, kemasan Rp150.000, dan tenaga kerja Rp250.000, lalu simulasikan opsi harga jualnya jika biaya tetap Rp1.500.000 per bulan.",
    },
    {
        "icon": ":material/monitoring:",
        "label": "Hitung BEP & laba bersih (contoh)",
        "prompt": "Jika HPP produk Rp12.000, harga jual Rp20.000, dan biaya tetap Rp2.400.000 per bulan, berapa BEP-nya dan berapa keuntungan serta margin jika terjual 400 unit?",
    },
]



# 2. GAYA VISUAL & TIPOGRAFI

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

:root {
    --palette-aqua: #87CBD0;
    --palette-aqua-soft: #EEF8F9;
    --palette-aqua-deep: #155E63;
    --palette-coral: #E4573A;
    --palette-coral-soft: #FFF5F0;
    --palette-peach: #FFEBE0;
    --bg-main: #FFFFFF;
    --border-soft: #ECEAE6;
    --border-peach: #F2D7C8;
    --text-ink: #18181B;
    --text-muted: #52525B;
}

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    color: var(--text-ink);
}

.stApp {
    background-color: var(--bg-main);
}

.block-container {
    max-width: 820px;
    padding-top: 2.25rem;
    padding-bottom: 5rem;
}

/* Sidebar dengan nuansa #FFEBE0 */
[data-testid="stSidebar"] {
    background-color: var(--palette-peach);
    border-right: 1px solid var(--border-peach);
}

.sidebar-brand {
    padding: 0.25rem 0 0.85rem 0;
    border-bottom: 1px solid var(--border-peach);
    margin-bottom: 1rem;
}

.sidebar-eyebrow {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    font-weight: 500;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--palette-coral);
    margin-bottom: 0.25rem;
}

.sidebar-title {
    font-size: 1.32rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    line-height: 1.2;
    color: var(--text-ink);
    margin: 0;
}

.sidebar-desc {
    font-size: 0.84rem;
    line-height: 1.5;
    color: var(--text-muted);
    margin-top: 0.45rem;
}

.stat-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0.6rem;
    margin: 0.75rem 0 1.1rem 0;
}

.stat-box {
    background: var(--bg-main);
    border: 1px solid var(--border-peach);
    border-radius: 10px;
    padding: 0.65rem 0.8rem;
}

.stat-label {
    font-size: 0.72rem;
    color: var(--text-muted);
    margin-bottom: 0.15rem;
}

.stat-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.08rem;
    font-weight: 500;
    font-variant-numeric: tabular-nums;
    color: var(--text-ink);
}

/* Tombol & Expander di Sidebar */
[data-testid="stSidebar"] [data-testid="stExpander"] {
    background-color: rgba(255, 255, 255, 0.78);
    border: 1px solid var(--border-peach);
    border-radius: 10px;
}

[data-testid="stSidebar"] .stButton > button {
    background-color: var(--bg-main);
    border: 1px solid var(--border-peach);
    border-radius: 10px;
    color: var(--text-ink);
    transition: border-color 180ms ease, color 180ms ease, background-color 180ms ease;
}

[data-testid="stSidebar"] .stButton > button:hover:not(:disabled) {
    border-color: var(--palette-coral);
    color: var(--palette-coral);
    background-color: var(--bg-main);
}

/* Header Utama */
.hero-header {
    padding-bottom: 1.25rem;
    border-bottom: 1px solid var(--border-soft);
    margin-bottom: 1.5rem;
}

.hero-accent-bar {
    display: flex;
    gap: 6px;
    margin-bottom: 0.85rem;
}

.accent-seg-aqua {
    width: 36px;
    height: 4px;
    border-radius: 999px;
    background: var(--palette-aqua);
}

.accent-seg-coral {
    width: 16px;
    height: 4px;
    border-radius: 999px;
    background: var(--palette-coral);
}

.hero-title {
    font-size: 2.05rem;
    font-weight: 700;
    letter-spacing: -0.03em;
    line-height: 1.15;
    color: var(--text-ink);
    margin: 0 0 0.5rem 0;
}

.hero-subtitle {
    font-size: 0.96rem;
    line-height: 1.6;
    color: var(--text-muted);
    max-width: 62ch;
    margin: 0;
}

/* Empty state & Starter cards */
.empty-intro {
    margin: 0.25rem 0 0.95rem 0;
}

.empty-intro-title {
    font-size: 0.92rem;
    font-weight: 600;
    color: var(--text-ink);
    margin-bottom: 0.2rem;
}

.empty-intro-sub {
    font-size: 0.84rem;
    color: var(--text-muted);
}

div[data-testid="stMainBlockContainer"] .stButton > button {
    background-color: var(--bg-main);
    border: 1px solid var(--border-soft);
    border-radius: 10px;
    padding: 0.9rem 1rem;
    text-align: left;
    justify-content: flex-start;
    color: var(--text-ink);
    min-height: 62px;
    transition: border-color 180ms ease, background-color 180ms ease, transform 180ms ease, box-shadow 180ms ease;
    box-shadow: 0 1px 2px rgba(24, 24, 27, 0.03);
}

div[data-testid="stMainBlockContainer"] .stButton > button:hover {
    border-color: var(--palette-aqua);
    background-color: var(--palette-aqua-soft);
    transform: translateY(-1px);
    box-shadow: 0 4px 12px rgba(135, 203, 208, 0.22);
    color: var(--palette-aqua-deep);
}

div[data-testid="stMainBlockContainer"] .stButton > button:active {
    transform: scale(0.99);
}

div[data-testid="stMainBlockContainer"] .stButton > button p {
    font-size: 0.88rem;
    font-weight: 500;
    line-height: 1.4;
}

/* Chat Bubbles */
[data-testid="stChatMessage"] {
    background-color: var(--bg-main);
    border: 1px solid var(--border-soft);
    border-radius: 12px;
    padding: 0.95rem 1.15rem;
    margin-bottom: 0.8rem;
    box-shadow: 0 1px 3px rgba(24, 24, 27, 0.03);
}

[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background-color: var(--palette-aqua-soft);
    border-color: #CBE8EA;
    box-shadow: none;
}

[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p {
    line-height: 1.65;
    font-size: 0.94rem;
}

/* Avatar warna selaras palet */
[data-testid="stChatMessageAvatarUser"] {
    background-color: var(--palette-aqua) !important;
    color: var(--text-ink) !important;
}

[data-testid="stChatMessageAvatarAssistant"] {
    background-color: var(--palette-coral) !important;
    color: #FFFFFF !important;
}

/* Source badges inside expander */
.source-chip {
    display: inline-block;
    background: var(--palette-aqua-soft);
    border: 1px solid var(--palette-aqua);
    border-radius: 6px;
    padding: 0.22rem 0.55rem;
    margin: 0.15rem 0.3rem 0.35rem 0;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    color: var(--palette-aqua-deep);
}

.snippet-card {
    background: var(--palette-coral-soft);
    border-left: 3px solid var(--palette-coral);
    padding: 0.55rem 0.8rem;
    margin: 0.45rem 0 0.65rem 0;
    border-radius: 0 6px 6px 0;
    font-size: 0.82rem;
    line-height: 1.5;
    color: var(--text-muted);
}

.snippet-meta {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 500;
    color: var(--palette-coral);
    margin-bottom: 0.2rem;
}

.tool-card {
    background: var(--palette-aqua-soft);
    border-left: 3px solid var(--palette-aqua-deep);
    padding: 0.6rem 0.85rem;
    margin: 0.45rem 0 0.65rem 0;
    border-radius: 0 6px 6px 0;
    font-size: 0.82rem;
    line-height: 1.5;
    color: var(--text-ink);
}

.tool-meta {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    font-weight: 600;
    color: var(--palette-aqua-deep);
    margin-bottom: 0.25rem;
}

/* Chat Input */
[data-testid="stChatInput"] > div {
    border-radius: 12px;
    border-color: var(--border-soft);
}

[data-testid="stChatInput"] > div:focus-within {
    border-color: var(--palette-aqua);
    box-shadow: 0 0 0 1px var(--palette-aqua);
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)



# 3. VALIDASI KONFIGURASI SISTEM

if not GEMINI_API_KEY:
    st.error("GEMINI_API_KEY tidak ditemukan. Pastikan file `.env` sudah diisi dengan benar.")
    st.stop()

if not VECTORSTORE_DIR.exists() or not (VECTORSTORE_DIR / "index.faiss").exists():
    st.error("Folder `vectorstore` atau berkas `index.faiss` belum tersedia. Jalankan proses indexing terlebih dahulu.")
    st.stop()


# 4. INISIALISASI MODEL & VECTORSTORE

@st.cache_resource
def load_models():
    """Memuat model LLM Gemini dan model embedding untuk RAG."""
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=GEMINI_API_KEY,
    )
    embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001",
        google_api_key=GEMINI_API_KEY,
    )
    return llm, embeddings


@st.cache_resource
def load_vectorstore():
    """Memuat basis data vektor FAISS lokal dari disk."""
    _, embeddings = load_models()
    return FAISS.load_local(
        str(VECTORSTORE_DIR),
        embeddings,
        allow_dangerous_deserialization=True,
    )


def get_indexed_sources(vectorstore):
    """Mengambil daftar nama dokumen unik yang tersimpan di docstore FAISS."""
    doc_dict = getattr(vectorstore.docstore, "_dict", {})
    sources = {
        Path(doc.metadata["source"]).name
        for doc in doc_dict.values()
        if "source" in doc.metadata
    }
    return sorted(sources)


def format_source_entry(doc):
    """Menyusun label nama berkas, nomor halaman (jika ada), dan cuplikan isi chunk."""
    source_name = Path(doc.metadata.get("source", "Dokumen")).name
    page = doc.metadata.get("page")
    label = f"{source_name} (hal. {page + 1})" if page is not None else source_name
    excerpt = " ".join(doc.page_content.split())
    if len(excerpt) > 260:
        excerpt = excerpt[:257].rstrip() + "..."
    return {"label": label, "excerpt": excerpt}


def extract_answer_text(response):
    """Menormalisasi konten jawaban dari LangChain AIMessage menjadi string."""
    if isinstance(response.content, str):
        return response.content
    return "\n".join(
        item["text"]
        for item in response.content
        if isinstance(item, dict) and item.get("type") == "text"
    )



# 5. FUNGSI RAG, MEMORY & FUNCTION CALLING CHATBOT

MAX_TOOL_ITERATIONS = 5
MAX_HISTORY_MESSAGES = 10


def build_history_messages(chat_history, max_messages=MAX_HISTORY_MESSAGES):
    """Mengonversi riwayat chat Streamlit menjadi daftar pesan LangChain untuk konteks LLM."""
    if not chat_history:
        return []

    recent_history = chat_history[-max_messages:]
    history_messages = []

    for msg in recent_history:
        role = msg.get("role")
        content = msg.get("content", "")
        if role == "user":
            history_messages.append(HumanMessage(content=content))
        elif role == "assistant":
            tool_logs = msg.get("tool_logs") or []
            if tool_logs:
                tool_summary = "; ".join(
                    f"{log['name']}({json.dumps(log['args'], ensure_ascii=False)}) => {json.dumps(log['output'], ensure_ascii=False)}"
                    for log in tool_logs
                )
                content = f"{content}\n\n[Ringkasan hasil kalkulasi sebelumnya: {tool_summary}]"
            history_messages.append(AIMessage(content=content))

    return history_messages


def contextualize_question(llm, question, chat_history):
    """Menulis ulang pertanyaan lanjutan yang bergantung pada riwayat chat menjadi kueri pencarian mandiri untuk FAISS."""
    if not chat_history:
        return question

    history_lines = []
    for msg in chat_history[-6:]:
        speaker = "Pengguna" if msg.get("role") == "user" else "Asisten"
        text = " ".join(str(msg.get("content", "")).split())
        if len(text) > 350:
            text = text[:347].rstrip() + "..."
        history_lines.append(f"{speaker}: {text}")

    history_text = "\n".join(history_lines)
    rewrite_prompt = f"""
Berdasarkan riwayat percakapan di bawah, ubahlah pesan terbaru pengguna menjadi satu kalimat kueri pencarian yang lengkap dan mandiri dalam bahasa Indonesia untuk mencari dokumen di basis pengetahuan UMKM.

Aturan:
1. Jika pesan terbaru singkat atau merujuk jawaban sebelumnya (misalnya "belum", "iya", "kalau yang syariah gimana?", "terus cara daftarnya?"), gabungkan konteks dari riwayat percakapan agar maksudnya jelas untuk pencarian dokumen.
2. Jika pesan terbaru sudah lengkap dan berdiri sendiri, pertahankan maksud aslinya tanpa menambah topik baru.
3. Jangan menjawab pertanyaan. Keluarkan HANYA kalimat kueri pencarian akhirnya saja tanpa penjelasan tambahan.

RIWAYAT PERCAKAPAN:
{history_text}

PESAN TERBARU PENGGUNA:
{question}

KUERI PENCARIAN MANDIRI:
""".strip()

    try:
        rewritten = extract_answer_text(llm.invoke([HumanMessage(content=rewrite_prompt)])).strip()
        return rewritten or question
    except Exception:
        return question


def rag_chat(vectorstore, llm, question, k=3, chat_history=None):
    """Menggabungkan conversation history, retrieval FAISS, dan function calling Gemini."""
    history_messages = build_history_messages(chat_history or [])
    search_query = contextualize_question(llm, question, chat_history or [])
    retrieved_docs = vectorstore.similarity_search(search_query, k=k)

    context_blocks = []
    for i, doc in enumerate(retrieved_docs, start=1):
        source = Path(doc.metadata.get("source", "Dokumen")).name
        page = doc.metadata.get("page")
        header = f"[Sumber {i}: {source}"
        if page is not None:
            header += f", halaman {page + 1}"
        header += "]"
        context_blocks.append(f"{header}\n{doc.page_content}")

    context = "\n\n".join(context_blocks)

    system_prompt = """
Kamu adalah Asisten UMKM, chatbot pendamping bagi pelaku Usaha Mikro, Kecil, dan Menengah di Indonesia.

Ketentuan umum:
1. Gunakan bahasa Indonesia yang sederhana, ramah, jelas, dan terstruktur (gunakan poin, langkah, atau tabel jika membantu).
2. Perhatikan riwayat percakapan sebelumnya agar jawaban lanjutan (seperti "belum", "iya", atau rujukan ke topik dan angka sebelumnya) tetap nyambung dan kontekstual.
3. Untuk pertanyaan konsep, aturan, perizinan, atau panduan, jawablah berdasarkan KONTEKS dokumen referensi yang diberikan.
4. Jangan mengarang informasi, angka aturan, atau sumber di luar konteks dokumen maupun hasil perhitungan tool.
5. Jika informasi regulasi/panduan tidak tersedia di dokumen, sampaikan dengan jujur bahwa informasi tersebut belum ditemukan dalam basis pengetahuan.

Ketentuan Function Calling (Kalkulator Bisnis):
1. Tersedia fungsi/tool kalkulator untuk:
   - `hitung_hpp`: menghitung HPP total & per unit (metode produksi maupun dagang).
   - `hitung_bep`: menghitung titik impas (BEP unit & rupiah) dan penjualan untuk target laba.
   - `hitung_keuntungan_dan_margin`: menghitung omzet, laba kotor, laba bersih, gross margin, net margin, markup, dan dampak diskon.
   - `simulasi_harga_jual`: mensimulasikan beberapa skenario harga jual (berdasarkan target margin atau daftar harga uji).
2. Jika pengguna meminta perhitungan angka untuk topik di atas dan parameter yang dibutuhkan tersedia (termasuk dari percakapan sebelumnya), WAJIB panggil tool yang sesuai. Jangan menghitung angka secara manual tanpa memanggil tool.
3. Anda boleh memanggil lebih dari satu tool secara berurutan jika perlu (misalnya `hitung_hpp` terlebih dahulu lalu `hitung_bep` atau `simulasi_harga_jual`).
4. Jika pengguna meminta perhitungan tetapi angka penting belum diberikan (misalnya biaya tetap atau harga jual belum ada), jangan mengarang angka—jelaskan rumus singkatnya dan tanyakan data yang kurang.
5. Sajikan hasil perhitungan dari tool dengan format mata uang Rupiah yang rapi dan penjelasan praktis untuk pelaku UMKM.
"""

    user_prompt = f"""
KONTEKS DOKUMEN:
{context}

PERTANYAAN PENGGUNA:
{question}
"""

    llm_with_tools = llm.bind_tools(UMKM_FINANCE_TOOLS)
    messages = [
        SystemMessage(content=system_prompt.strip()),
        *history_messages,
        HumanMessage(content=user_prompt.strip()),
    ]

    tool_logs = []
    response = None

    for _ in range(MAX_TOOL_ITERATIONS):
        response = llm_with_tools.invoke(messages)
        messages.append(response)

        tool_calls = getattr(response, "tool_calls", None) or []
        if not tool_calls:
            break

        for tc in tool_calls:
            tool_name = tc["name"]
            tool_args = tc.get("args", {})
            tool_fn = TOOL_MAP.get(tool_name)

            if tool_fn is None:
                tool_output = {"status": "error", "pesan": f"Fungsi '{tool_name}' tidak ditemukan."}
            else:
                try:
                    tool_output = tool_fn.invoke(tool_args)
                except Exception as tool_err:
                    tool_output = {"status": "error", "pesan": f"Gagal menjalankan {tool_name}: {tool_err}"}

            tool_logs.append({
                "name": tool_name,
                "args": tool_args,
                "output": tool_output,
            })

            messages.append(
                ToolMessage(
                    content=json.dumps(tool_output, ensure_ascii=False),
                    tool_call_id=tc["id"],
                    name=tool_name,
                )
            )
    else:
        # Jika batas iterasi tool tercapai, panggil LLM tanpa tools untuk merangkum hasil akhir
        if response is not None and getattr(response, "tool_calls", None):
            response = llm.invoke(messages)

    answer = extract_answer_text(response) if response is not None else ""

    seen_labels = set()
    references = []
    for doc in retrieved_docs:
        entry = format_source_entry(doc)
        if entry["label"] not in seen_labels or entry["excerpt"]:
            seen_labels.add(entry["label"])
            references.append(entry)

    return answer, references, tool_logs


def render_tool_calls(tool_logs):
    """Menampilkan detail fungsi yang dipanggil LLM (Function Calling) beserta parameter dan hasilnya."""
    if not tool_logs:
        return

    with st.expander(f"Hasil Function Calling ({len(tool_logs)} pemanggilan)"):
        for idx, log in enumerate(tool_logs, start=1):
            safe_name = html.escape(log["name"])
            st.markdown(
                f'<div class="tool-card">'
                f'<div class="tool-meta">{idx}. {safe_name}()</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            st.caption("Argumen:")
            st.json(log["args"])
            st.caption("Hasil Perhitungan:")
            st.json(log["output"])


def render_references(references):
    """Menampilkan daftar dokumen rujukan beserta cuplikan konteks di dalam expander."""
    if not references:
        return

    unique_labels = list(dict.fromkeys(ref["label"] for ref in references))
    with st.expander(f"Sumber Referensi ({len(unique_labels)} dokumen)"):
        chips_html = "".join(
            f'<span class="source-chip">{html.escape(label)}</span>'
            for label in unique_labels
        )
        st.markdown(chips_html, unsafe_allow_html=True)

        for ref in references:
            safe_label = html.escape(ref["label"])
            safe_excerpt = html.escape(ref["excerpt"])
            st.markdown(
                f'<div class="snippet-card">'
                f'<div class="snippet-meta">{safe_label}</div>'
                f'{safe_excerpt}'
                f'</div>',
                unsafe_allow_html=True,
            )



# 6. MEMUAT KOMPONEN & STATE

try:
    llm, embeddings = load_models()
    vectorstore = load_vectorstore()
except Exception as err:
    st.error(f"Gagal memuat komponen RAG: {err}")
    st.stop()

indexed_sources = get_indexed_sources(vectorstore)
total_chunks = getattr(vectorstore.index, "ntotal", 0)

if "messages" not in st.session_state:
    st.session_state.messages = []


# 7. SIDEBAR KONTROL & INFORMASI RAG

with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-eyebrow">Pendamping Bisnis RAG</div>
            <h2 class="sidebar-title">Asisten UMKM</h2>
            
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="stat-grid">
            <div class="stat-box">
                <div class="stat-label">Dokumen</div>
                <div class="stat-value">{len(indexed_sources)}</div>
            </div>
            <div class="stat-box">
                <div class="stat-label">Potongan Indeks</div>
                <div class="stat-value">{total_chunks}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    top_k = st.slider(
        "Kedalaman referensi (Top-K)",
        min_value=2,
        max_value=6,
        value=3,
        help="Jumlah potongan dokumen paling relevan yang diambil dari FAISS untuk menjawab setiap pertanyaan.",
    )

    with st.expander("Dokumen di Basis Pengetahuan", expanded=False):
        if indexed_sources:
            for src in indexed_sources:
                st.caption(f"• {src}")
        else:
            st.caption("Belum ada metadata sumber.")

    with st.expander("Fungsi Kalkulator (Function Calling)", expanded=False):
        for tool_fn in UMKM_FINANCE_TOOLS:
            st.caption(f"• `{tool_fn.name}`")

    st.divider()

    if st.button(
        "Mulai Percakapan Baru",
        icon=":material/refresh:",
        use_container_width=True,
        disabled=len(st.session_state.messages) == 0,
        help="Menghapus tampilan chat dan memori percakapan pada sesi ini.",
    ):
        st.session_state.messages = []
        st.rerun()

    st.caption("Model: `gemini-3.5-flash-lite` · Embedding: `gemini-embedding-001`")


# 8. AREA UTAMA CHATBOT


st.markdown(
    """
    <div class="hero-header">
        <div class="hero-accent-bar">
            <span class="accent-seg-aqua"></span>
            <span class="accent-seg-coral"></span>
        </div>
        <h1 class="hero-title">Asisten UMKM Indonesia</h1>
        <p class="hero-subtitle">
            Tanyakan seputar perencanaan modal, pembukuan arus kas, penetapan harga &amp; BEP,
            pemasaran digital, legalitas NIB/OSS, hingga perpajakan dasar usaha.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Menampilkan riwayat percakapan yang sudah tersimpan
for message in st.session_state.messages:
    avatar = ":material/person:" if message["role"] == "user" else ":material/storefront:"
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            render_tool_calls(message.get("tool_logs", []))
            render_references(message.get("references", []))

# Input dari chat_input atau tombol topik awal
typed_question = st.chat_input("Tanyakan seputar usaha, harga jual, pembukuan, atau izin UMKM...")
pending_question = st.session_state.pop("pending_question", None)
active_question = pending_question or typed_question

# Tampilan awal (empty state) jika belum ada percakapan
if not st.session_state.messages and not active_question:
    st.markdown(
        """
        <div class="empty-intro">
            <div class="empty-intro-title">Mulai dari topik yang sering ditanyakan</div>
            <div class="empty-intro-sub">Pilih salah satu topik di bawah atau ketik pertanyaanmu sendiri pada kolom chat.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns(2, gap="small")
    for idx, topic in enumerate(STARTER_TOPICS):
        target_col = col_left if idx % 2 == 0 else col_right
        with target_col:
            if st.button(
                topic["label"],
                key=f"starter_{idx}",
                icon=topic["icon"],
                use_container_width=True,
            ):
                st.session_state.pending_question = topic["prompt"]
                st.rerun()

# Memproses pertanyaan aktif
if active_question:
    prior_history = list(st.session_state.messages)
    st.session_state.messages.append({
        "role": "user",
        "content": active_question,
    })

    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(active_question)

    with st.chat_message("assistant", avatar=":material/storefront:"):
        with st.spinner("Menelusuri basis pengetahuan & menghitung analisis bisnis..."):
            try:
                answer, references, tool_logs = rag_chat(
                    vectorstore,
                    llm,
                    active_question,
                    k=top_k,
                    chat_history=prior_history,
                )
                st.markdown(answer)
                render_tool_calls(tool_logs)
                render_references(references)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "tool_logs": tool_logs,
                    "references": references,
                })
            except Exception as err:
                st.error(f"Terjadi kesalahan saat memproses pertanyaan: {err}")
