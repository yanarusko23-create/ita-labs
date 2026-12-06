"""app.py — вебінтерфейс RAG-асистента (Streamlit). Запуск: streamlit run app.py"""
import os
import streamlit as st
from dotenv import load_dotenv

# 1. Завантаження змінних оточення з .env
load_dotenv()

from rag_engine import (load_and_preprocess_pdf, split_documents, init_vector_store,
                        generate_rag_answer, PDF_PATH, CHROMA_PERSIST_DIR)

st.set_page_config(page_title="RAG Corporate Assistant", page_icon="📚", layout="wide")
st.title("📚 RAG-асистент нормативної документації університету")
st.caption("Лабораторна робота № 7: Побудова RAG-системи на основі ChromaDB та Streamlit")

# Отримання ключа з оточення
env_groq_key = os.getenv("GROQ_API_KEY", "")

# Бокова панель керування
with st.sidebar:
    st.header("🔑 Налаштування доступу")
    groq_key = st.text_input("Groq API Key (gsk_...):", value=env_groq_key, type="password")
    if env_groq_key:
        st.success("Ключ успішно завантажено з .env")
    st.markdown("---")
    uploaded_pdf = st.file_uploader("Завантажте PDF регламенту:", type=["pdf"])
    reindex_clicked = st.button("Переіндексувати документ")
    st.markdown("---")
    extra_query = st.text_input("Додаткове формулювання для пошуку (multi-query):", value="Комісія зобов'язана",
                                help="Пошук йде за запитанням і за цим короткім формулюванням, результати об'єднуються. "
                                     "Модель отримує лише оригінальне запитання.")

# Ініціалізація векторного сховища в сесії Streamlit
if "vector_db" not in st.session_state or reindex_clicked:
    target_path = None
    if uploaded_pdf is not None:
        target_path = os.path.join(".", uploaded_pdf.name)
        with open(target_path, "wb") as f:
            f.write(uploaded_pdf.getbuffer())
    elif os.path.exists(PDF_PATH):
        target_path = PDF_PATH

    if target_path:
        with st.spinner("Індексація документа в ChromaDB..."):
            raw_docs = load_and_preprocess_pdf(target_path)
            chunks = split_documents(raw_docs, chunk_size=800, chunk_overlap=150)
            # Нова індексація лише за потреби: при завантаженні файла або натисканні кнопки
            force = reindex_clicked or uploaded_pdf is not None or not os.path.exists(CHROMA_PERSIST_DIR)
            st.session_state.vector_db = init_vector_store(chunks, force_reload=force)
            st.success(f"Базу знань сформовано з {len(chunks)} фрагментів!")
    else:
        st.info(f"Будь ласка, завантажте PDF-файл або додайте '{PDF_PATH}' у папку проєкту.")

# Робоча зона запиту
user_query = st.text_input("Введіть ваше запитання до документа:")

if st.button("Надіслати запит", type="primary"):
    active_key = groq_key or env_groq_key
    if not active_key:
        st.error("Введіть Groq API Key у боковому меню або вкажіть його у файлі .env!")
    elif "vector_db" not in st.session_state:
        st.error("Векторна база даних ще не ініціалізована.")
    elif not user_query.strip():
        st.warning("Введіть текст запитання.")
    else:
        try:
            with st.spinner("Семантичний пошук у ChromaDB та генерація відповіді..."):
                answer, retrieved_docs = generate_rag_answer(st.session_state.vector_db, user_query, active_key,
                                                              extra_queries=[extra_query.strip()] if extra_query.strip() else None)
        except Exception as e:
            st.error(f"Помилка під час виклику моделі: {e}")
        else:
            col_ans, col_sources = st.columns([6, 4])
            with col_ans:
                st.subheader("🤖 Відповідь моделі:")
                st.markdown(answer)
            with col_sources:
                st.subheader("📄 Першоджерела (Top-k чанки):")
                for idx, (doc, dist) in enumerate(retrieved_docs, 1):
                    page_idx = doc.metadata.get("page", 0) + 1
                    sim = 1.0 - dist
                    with st.expander(f"Фрагмент #{idx} | Стор. {page_idx} | Схожість: {sim:.2f}"):
                        st.write(doc.page_content)
