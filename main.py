import os
import sqlite3
import streamlit as st
from pypdf import PdfReader
import chromadb
from google import genai
from google.genai import types

# --- 1. CONFIGURACIÓN E INICIALIZACIÓN ---
st.set_page_config(page_title="Asistente Personal Completo", page_icon="🤖", layout="wide")

# Intentar obtener la clave desde el entorno o pedirla en la interfaz
API_KEY = os.environ.get("GEMINI_API_KEY")

with st.sidebar:
    st.header("🔑 Configuración de API")
    if not API_KEY:
        API_KEY = st.text_input("Pega tu Gemini API Key aquí:", type="password")
        st.caption("Consíguela gratis en [Google AI Studio](https://aistudio.google.com/app/apikey)")

if not API_KEY:
    st.info("👈 Por favor, ingresa tu API Key en la barra lateral izquierda para activar el asistente.")
    st.stop()

client = genai.Client(api_key=API_KEY)
DB_NAME = "asistente_historial.db"


# --- 2. PERSISTENCIA DE CHAT (SQLite) ---
def init_db() -> None:
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS mensajes
                 (
                     id
                     INTEGER
                     PRIMARY
                     KEY
                     AUTOINCREMENT,
                     role
                     TEXT,
                     content
                     TEXT
                 )''')
    conn.commit()
    conn.close()


def load_chat_history() -> list[dict[str, str]]:
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("SELECT role, content FROM mensajes ORDER BY id ASC")
    rows = c.fetchall()
    conn.close()
    return [{"role": str(r[0]), "content": str(r[1])} for r in rows]


def save_message(role: str, content: str) -> None:
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("INSERT INTO mensajes (role, content) VALUES (?, ?)", (role, content))
    conn.commit()
    conn.close()


def clear_db() -> None:
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("DELETE FROM mensajes")
    conn.commit()
    conn.close()


init_db()


# --- 3. MOTOR VECTORIAL RAG (ChromaDB + Gemini Embeddings) ---
@st.cache_resource
def get_vector_collection():
    chroma_client = chromadb.Client()
    return chroma_client.get_or_create_collection(name="pdf_docs")


collection = get_vector_collection()


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 150) -> list[str]:
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


def get_embedding(text: str) -> list[float]:
    response = client.models.embed_content(
        model="text-embedding-004",
        contents=text,
    )
    if response.embeddings and len(response.embeddings) > 0:
        emb_values = response.embeddings[0].values
        if emb_values is not None:
            return list(emb_values)
    return []


def index_pdf_with_metadata(file_obj) -> int:
    pdf_reader = PdfReader(file_obj)
    chunks_list: list[str] = []
    metadatas_list: list[dict[str, str | int]] = []
    file_name = getattr(file_obj, "name", "documento.pdf")

    for page_num, page in enumerate(pdf_reader.pages, start=1):
        text = page.extract_text()
        if text:
            page_chunks = chunk_text(text)
            for chk in page_chunks:
                chunks_list.append(chk)
                metadatas_list.append({"pagina": page_num, "archivo": file_name})

    if not chunks_list:
        return 0

    embeddings_list = [get_embedding(chk) for chk in chunks_list]
    ids_list = [f"chunk_{i}_{file_name}" for i in range(len(chunks_list))]

    collection.add(
        documents=chunks_list,
        embeddings=embeddings_list,
        metadatas=metadatas_list,
        ids=ids_list
    )
    return len(chunks_list)


def search_relevant_chunks(query: str, n_results: int = 3) -> str:
    if collection.count() == 0:
        return ""

    query_vec = get_embedding(query)
    results = collection.query(
        query_embeddings=[query_vec],
        n_results=min(n_results, collection.count())
    )

    docs = results.get('documents')
    metas = results.get('metadatas')

    if not docs or not metas or not docs[0] or not metas[0]:
        return ""

    retrieved_docs = docs[0]
    retrieved_meta = metas[0]

    formatted: list[str] = []
    for doc_item, meta_item in zip(retrieved_docs, retrieved_meta):
        file_name = meta_item.get('archivo', 'desconocido') if isinstance(meta_item, dict) else 'desconocido'
        page_num = meta_item.get('pagina', '?') if isinstance(meta_item, dict) else '?'
        formatted.append(f"[Fuente: Archivo '{file_name}', Página {page_num}]\n{doc_item}")

    return "\n\n---\n\n".join(formatted)


# --- 4. INTERFAZ DE USUARIO (Streamlit) ---
if "messages" not in st.session_state:
    st.session_state.messages = load_chat_history()

with st.sidebar:
    st.header("📄 Gestión de PDF (RAG)")
    uploaded_pdf = st.file_uploader("Cargar PDF largo", type=["pdf"])

    if uploaded_pdf is not None and st.button("Procesar e Indexar Documento"):
        with st.spinner("Leyendo páginas, generando embeddings e indexando..."):
            total = index_pdf_with_metadata(uploaded_pdf)
            if total > 0:
                st.success(f"Indexado con éxito: {total} fragmentos cargados.")
            else:
                st.warning("No se pudo extraer texto del PDF.")

    st.divider()
    st.header("⚙️ Historial & Base de Datos")
    st.info(f"Fragmentos en la base vectorial: {collection.count()}")

    if st.button("🗑️ Borrar Historial de Chat"):
        clear_db()
        st.session_state.messages = []
        st.rerun()

st.title("🤖 Asistente Personal Avanzado")

# Mostrar historial cargado
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Capturar entrada del usuario
user_input = st.chat_input("Escribe tu consulta...")

if user_input:
    prompt_str = str(user_input)

    st.session_state.messages.append({"role": "user", "content": prompt_str})
    save_message("user", prompt_str)
    with st.chat_message("user"):
        st.markdown(prompt_str)

    context = search_relevant_chunks(prompt_str)

    system_instruction = """
    Eres un asistente personal analítico, preciso y profesional. 
    Si hay contexto de documentos disponible, responde basándote strictly en él.
    ES OBLIGATORIO que cites explícitamente la página del documento de donde obtienes la información (ejemplo: 'Según la página 5 del documento...').
    """

    formatted_contents: list[types.Content] = []

    for msg in st.session_state.messages[:-1]:
        api_role = "user" if msg["role"] == "user" else "model"
        formatted_contents.append(
            types.Content(
                role=api_role,
                parts=[types.Part.from_text(text=msg["content"])]
            )
        )

    if context:
        user_prompt_with_context = f"Contexto recuperado del documento:\n{context}\n\nConsulta del usuario: {prompt_str}"
    else:
        user_prompt_with_context = prompt_str

    formatted_contents.append(
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=user_prompt_with_context)]
        )
    )

    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        full_response = ""

        try:
            stream_res = client.models.generate_content_stream(
                model="gemini-3.6-flash",
                contents=formatted_contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.3
                )
            )

            for chunk_item in stream_res:
                if chunk_item.text:
                    full_response += chunk_item.text
                    response_placeholder.markdown(full_response + "▌")

            response_placeholder.markdown(full_response)

        except Exception as e:
            st.error(f"Error de generación: {e}")
            full_response = "Ocurrió un error al procesar tu solicitud."

    st.session_state.messages.append({"role": "assistant", "content": full_response})
    save_message("assistant", full_response)