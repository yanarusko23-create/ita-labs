"""rag_engine.py — аналітичне ядро RAG-системи (Лабораторна робота № 7, варіант 13).

Конвеєр: PDF -> очищення -> нарізка на чанки -> ембеддінги (MiniLM, нормалізовані)
-> ChromaDB (косинусна метрика) -> дедуплікація -> системний промпт -> Groq (Qwen).
"""
import os
import re
import sys
import time
import warnings
from functools import lru_cache

# Блокування технічних попереджень сторонніх пакетів
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from groq import Groq

# 1. Завантаження змінних середовища (.env -> пам'ять процесу)
load_dotenv()

CHROMA_PERSIST_DIR = "./chroma_db_storage"
PDF_PATH = "academic_regulations.pdf"          # назву файлу можна змінити
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
LLM_MODEL = "qwen/qwen3.8-27b"
REFUSAL_PHRASE = "У наданому нормативному документі інформація з цього питання відсутня."

# Індивідуальний варіант 13 (Таблиця 7.1)
IN_DOMAIN_QUERY = "Які завдання покладені на комісію для запобігання порушенням академічної доброчесності?"
OUT_OF_DOMAIN_QUERY = "Який графік чергування викладачів у студентських гуртожитках?"

# Конфігурації фрагментації (Таблиця 7.2): назва -> (розмір чанку, перекриття)
CHUNK_CONFIGS = {
    "A (Дрібні без перекриття)": (300, 0),
    "B (Збалансовані - еталон)": (800, 150),
    "C (Надмірне перекриття)": (800, 400),
    "D (Монолітні блоки)": (2000, 200),
}

# Колонтитули електронного фонду, які повторюються на кожній сторінці
HEADER_PATTERNS = [
    "ЕЛЕКТРОННИЙ ФОНД ЛОКАЛЬНИХ НОРМАТИВНО-ПРАВОВИХ ДОКУМЕНТІВ КАРПАТСЬКОГО НАЦІОНАЛЬНОГО "
    "УНІВЕРСИТЕТУ ІМЕНІ ВАСИЛЯ СТЕФАНИКА",
]
# Код документа + назва великими літерами + редакція, наприклад: "34-03:2026 КОМІСІЯ З ПИТАНЬ ... Редакція 5"
HEADER_REGEX = re.compile(r"\d{2}-\d{2}(?:\.\d{2})?:\d{4}\s+[А-ЯІЇЄҐ\s]+Редакція\s+\d+")


# 2. Функції зчитування, очищення та нарізки документа
def load_and_preprocess_pdf(pdf_path: str):
    """Зчитування PDF-файлу та первинне очищення від повторюваних колонтитулів."""
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"Файл '{pdf_path}' не знайдено!")

    loader = PyPDFLoader(pdf_path)
    raw_docs = loader.load()

    for doc in raw_docs:
        # split() без аргументів ділить за будь-якими пробілами, зокрема нерозривними (\xa0)
        text = " ".join(doc.page_content.split())
        for pattern in HEADER_PATTERNS:
            text = text.replace(pattern, "")
        text = HEADER_REGEX.sub("", text)
        doc.page_content = " ".join(text.split())
    # Порожні сторінки (наприклад, лише колонтитул) прибираємо
    return [d for d in raw_docs if d.page_content]


def split_documents(raw_docs, chunk_size: int = 800, chunk_overlap: int = 150):
    """Фрагментація очищених документів на смислові чанки."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return text_splitter.split_documents(raw_docs)


def redundancy_ratio(raw_docs, chunks) -> float:
    """Коефіцієнт надлишковості RR, % = (сума довжин чанків - довжина чистого тексту) / довжина чистого тексту * 100."""
    clean_len = sum(len(d.page_content) for d in raw_docs)
    chunks_len = sum(len(c.page_content) for c in chunks)
    return (chunks_len - clean_len) / clean_len * 100.0


# 3. Ембеддінги та векторна база ChromaDB
@lru_cache(maxsize=1)
def get_embeddings():
    """Модель ембеддінгів завантажується один раз за запуск програми."""
    print("[*] Ініціалізація моделі ембеддінгів (sentence-transformers MiniLM)...")
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},  # нормалізація векторів для точного косинуса
    )


COSINE = {"hnsw:space": "cosine"}  # примусове використання косинусної метрики


def init_vector_store(chunks, force_reload: bool = False):
    embedding_model = get_embeddings()

    if os.path.exists(CHROMA_PERSIST_DIR) and not force_reload:
        print("[+] Завантаження існуючої векторної бази з диска...")
        return Chroma(
            persist_directory=CHROMA_PERSIST_DIR,
            embedding_function=embedding_model,
            collection_metadata=COSINE,
        )

    # Перед повторною індексацією старий вміст видаляємо, інакше Chroma ДОДАСТЬ нові чанки до старих,
    # і база міститиме дублікати.
    if os.path.exists(CHROMA_PERSIST_DIR):
        old = Chroma(persist_directory=CHROMA_PERSIST_DIR, embedding_function=embedding_model)
        old.delete_collection()
        print("[i] Попередню колекцію видалено перед повторною індексацією.")

    print(f"[*] Генерація ембеддінгів для {len(chunks)} фрагментів та запис у ChromaDB...")
    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=CHROMA_PERSIST_DIR,
        collection_metadata=COSINE,
    )
    print(f"[√] Базу збережено у '{CHROMA_PERSIST_DIR}'. Векторів у колекції: {vector_db._collection.count()}.")
    return vector_db


# 4. Модуль семантичного пошуку та детермінованої генерації відповіді
SYSTEM_PROMPT_V1 = (
    "Ти — офіційний AI-консультант університету з питань нормативної бази.\n"
    "Твоє завдання — відповідати на запитання користувача СТРОГО на основі наданого контексту.\n\n"
    "ПРАВИЛА:\n"
    "1. Якщо в контексті НЕМАЄ прямої або непрямої відповіді, категорично заборонено вигадувати факти. "
    f"Поверни точну фразу: '{REFUSAL_PHRASE}'\n"
    "2. Якщо в контексті є відповідні положення чи правила — сформулюй їх чітко у вигляді списку "
    "і обов'язково вкажи сторінку, наприклад: (Стор. 8).\n"
    "3. Відповідай виключно українською мовою в академічно-діловому стилі."
)
SYSTEM_PROMPT_V2 = (
    "Ти — офіційний AI-консультант університету з питань нормативної бази.\n"
    "Твоє завдання — відповідати на запитання користувача СТРОГО на основі наданого контексту.\n\n"
    "ПРАВИЛА:\n"
    "1. Якщо в контексті НЕМАЄ прямої або непрямої відповіді, категорично заборонено вигадувати факти. "
    f"Поверни точну фразу: '{REFUSAL_PHRASE}'\n"
    "2. Якщо в контексті є відповідні положення чи правила — сформулюй їх чітко у вигляді списку "
    "і обов'язково вкажи сторінку, наприклад: (Стор. 8).\n"
    "3. Терміни «завдання», «функції», «повноваження», «обов'язки», «права» вважай суміжними: "
    "якщо запитано про один із них, а в контексті перелічено інший, наведи цей перелік "
    "і прямо зазнач, як він названий у документі (наприклад: «у документі це викладено як ...»). "
    "Не вигадуй пунктів, яких немає в контексті.\n"
    "4. Відповідай виключно українською мовою в академічно-діловому стилі."
)
SYSTEM_PROMPT_V3 = (
    "Ти — офіційний AI-консультант університету з питань нормативної бази.\n"
    "Твоє завдання — відповідати на запитання користувача СТРОГО на основі наданого контексту.\n\n"
    "ПРАВИЛА:\n"
    "1. Спершу визнач, які фрагменти контексту стосуються теми запитання, навіть якщо в документі вжито інші "
    "терміни («завдання», «функції», «повноваження», «обов'язки», «права» вважай суміжними).\n"
    "2. Якщо такі фрагменти є — сформулюй відповідь нумерованим списком і для кожного пункту вкажи сторінку, "
    "наприклад: (Стор. 15). Якщо контекст описує лише частину відповіді, наведи цю частину й одним реченням "
    "зазнач, чого в контексті бракує.\n"
    "3. Фразу-відмову повертай ТІЛЬКИ тоді, коли жоден фрагмент контексту не стосується теми запитання. "
    f"Тоді відповідай точно: '{REFUSAL_PHRASE}'\n"
    "4. Категорично заборонено вигадувати факти й додавати пункти, яких немає в контексті.\n"
    "5. Відповідай виключно українською мовою в академічно-діловому стилі."
)
SYSTEM_PROMPT = SYSTEM_PROMPT_V3          # за замовчуванням v3 (v1 — початковий суворий, v2 — із суміжними термінами)


def clean_llm_text(text: str) -> str:
    """Прибирає блоки <think>, якщо модель їх повернула."""
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


def retrieve_unique(vector_db, user_query: str, top_k: int = 5):
    """Пошук із розширеним пулом (2*k) та дедуплікацією за нормалізованим текстом."""
    raw_results = vector_db.similarity_search_with_score(user_query, k=top_k * 2)
    unique_docs, seen_texts = [], set()
    for doc, dist in raw_results:
        normalized_content = " ".join(doc.page_content.split())
        if normalized_content not in seen_texts:
            seen_texts.add(normalized_content)
            unique_docs.append((doc, dist))
        if len(unique_docs) == top_k:
            break
    return unique_docs


LAST_DEBUG = {}   # останній запит до моделі (для діагностики: --debug)


def retrieve_multi(vector_db, queries, top_k: int = 5):
    """Multi-query retrieval: пошук за кількома формулюваннями, об'єднання, дедуплікація, сортування за схожістю."""
    merged, seen = [], set()
    for q in queries:
        for doc, dist in retrieve_unique(vector_db, q, top_k):
            key = " ".join(doc.page_content.split())
            if key not in seen:
                seen.add(key)
                merged.append((doc, dist))
    merged.sort(key=lambda x: x[1])          # менша відстань = більша схожість
    return merged[:top_k]


def generate_rag_answer(vector_db, user_query: str, groq_api_key: str, top_k: int = 5,
                        system_prompt: str = None, search_query: str = None, extra_queries=None):
    client = Groq(api_key=groq_api_key)

    # 4.1-4.2. Вилучення розширеного пулу фрагментів і дедуплікація
    # Пошук може йти за розширеним запитом (search_query), а модель бачить оригінальне запитання
    if extra_queries:
        unique_docs = retrieve_multi(vector_db, [search_query or user_query] + list(extra_queries), top_k)
    else:
        unique_docs = retrieve_unique(vector_db, search_query or user_query, top_k)

    # 4.3. Формування зв'язного контекстного блоку із метаданими сторінок
    context_blocks = []
    for doc, dist in unique_docs:
        page_num = doc.metadata.get("page", 0) + 1
        sim = 1.0 - dist
        context_blocks.append(f"[Сторінка {page_num} | Схожість: {sim:.2f}]:\n{doc.page_content.strip()}")
    augmented_context = "\n\n---\n\n".join(context_blocks)

    user_prompt = (
        f"=== КОНТЕКСТ З ДОКУМЕНТА ===\n{augmented_context}\n\n"
        f"=== ЗАПИТАННЯ КОРИСТУВАЧА ===\n{user_query}"
    )

    # 4.5. Виклик мовної моделі Qwen при temperature = 0.0 (з повтором при 429)
    response = None
    for attempt in range(1, 4):
        try:
            response = client.chat.completions.create(
                model=LLM_MODEL,
                temperature=0.0,
                max_tokens=2000,
                messages=[{"role": "system", "content": system_prompt or SYSTEM_PROMPT},
                          {"role": "user", "content": user_prompt}],
            )
            break
        except Exception as e:  # перевищення лімітів Groq (429) повторюємо з паузою
            if "429" in str(e) or "rate" in str(e).lower():
                wait = 20 * attempt
                print(f"[429] ліміт Groq, чекаю {wait} с (спроба {attempt}/3)...")
                time.sleep(wait)
            else:
                raise
    if response is None:
        raise RuntimeError("Groq не відповів через ліміти. Зачекайте хвилину й повторіть запит.")

    ch = response.choices[0]
    LAST_DEBUG.update(user_prompt=user_prompt, raw=ch.message.content, finish=getattr(ch, "finish_reason", None),
                      usage=getattr(response, "usage", None))
    answer = clean_llm_text(ch.message.content)
    return answer, unique_docs


# 5. Експеримент зі стратегіями фрагментації (Таблиця 7.2)
def run_chunking_experiment(raw_docs, query: str):
    import pandas as pd

    embedding_model = get_embeddings()
    rows = []
    for name, (size, overlap) in CHUNK_CONFIGS.items():
        chunks = split_documents(raw_docs, size, overlap)
        rr = redundancy_ratio(raw_docs, chunks)
        # Тимчасова колекція в пам'яті (без persist_directory), з косинусною метрикою
        tmp = Chroma.from_documents(
            documents=chunks,
            embedding=embedding_model,
            collection_name=f"exp_{size}_{overlap}",
            collection_metadata=COSINE,
        )
        results = tmp.similarity_search_with_score(query, k=5)
        sims = [1.0 - dist for _, dist in results]
        top_doc = results[0][0]
        rows.append({
            "Конфігурація": name,
            "Розмір чанку": size,
            "Перекриття": overlap,
            "Кількість чанків (N)": len(chunks),
            "Надлишковість RR, %": round(rr, 1),
            "Similarity (top-1)": round(sims[0], 3),
            "Similarity (середнє top-5)": round(sum(sims) / len(sims), 3),
            "Сторінка top-1": top_doc.metadata.get("page", 0) + 1,
        })
        tmp.delete_collection()
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import argparse
    import pandas as pd

    parser = argparse.ArgumentParser(description="Лабораторна робота № 7: RAG-ядро")
    parser.add_argument("--pdf", default=PDF_PATH, help="шлях до PDF-документа")
    parser.add_argument("--ask", help="поставити запитання в консолі (потрібен ключ GROQ_API_KEY у .env)")
    parser.add_argument("--k", type=int, default=5, help="скільки фрагментів передавати моделі (top_k)")
    parser.add_argument("--prompt", choices=["v1", "v2", "v3"], default="v3",
                        help="v1 — початковий суворий, v2 — із суміжними термінами, v3 — з правилом часткової відповіді")
    parser.add_argument("--expand", default="",
                        help="додаткові слова лише для ПОШУКУ (модель бачить оригінальне запитання)")
    parser.add_argument("--extra", action="append", default=[],
                        help="додаткове формулювання запиту для пошуку (можна кілька разів); результати об'єднуються")
    parser.add_argument("--debug", action="store_true", help="показати контекст, який отримала модель, та її сиру відповідь")
    parser.add_argument("--no-llm", action="store_true", help="лише пошук, без запиту до Groq")
    args = parser.parse_args()

    print(f"[*] Зчитування та очищення документа '{args.pdf}'...")
    raw_docs = load_and_preprocess_pdf(args.pdf)
    clean_len = sum(len(d.page_content) for d in raw_docs)
    print(f"[+] Сторінок: {len(raw_docs)}, символів після очищення: {clean_len}")

    if args.ask:
        db = init_vector_store(split_documents(raw_docs, 800, 150), force_reload=False)
        if args.no_llm:
            qs = [args.ask] + args.extra
            for i, (d, dist) in enumerate(retrieve_multi(db, qs, args.k), 1):
                print(f"#{i} стор. {d.metadata.get('page', 0) + 1} схожість {1 - dist:.2f}")
            sys.exit(0)
        answer, docs = generate_rag_answer(db, args.ask, os.getenv("GROQ_API_KEY", ""), top_k=args.k,
                                           extra_queries=args.extra,
                                           search_query=(args.ask + " " + args.expand).strip() if args.expand else None,
                                           system_prompt={"v1": SYSTEM_PROMPT_V1, "v2": SYSTEM_PROMPT_V2, "v3": SYSTEM_PROMPT_V3}[args.prompt])
        print(f"[i] prompt={args.prompt}, top_k={args.k}, expand={args.expand!r}, extra={args.extra}")
        if args.debug:
            print("\n=== DEBUG: контекст для моделі (скорочено) ===")
            print(LAST_DEBUG["user_prompt"][:3500])
            print("\n=== DEBUG: сира відповідь моделі ===")
            print(repr(LAST_DEBUG["raw"]), "| finish_reason:", LAST_DEBUG["finish"], "| usage:", LAST_DEBUG["usage"])
        print("\n=== ВІДПОВІДЬ ===\n" + answer)
        for i, (d, dist) in enumerate(docs, 1):
            print(f"#{i} стор. {d.metadata.get('page', 0) + 1} схожість {1 - dist:.2f}")
        sys.exit(0)

    print(f"\n[*] Експеримент зі стратегіями фрагментації. Запит: «{IN_DOMAIN_QUERY}»")
    df = run_chunking_experiment(raw_docs, IN_DOMAIN_QUERY)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    print(df.to_string(index=False))

    print("\n[*] Створення робочого векторного сховища (конфігурація B: 800 / 150)...")
    chunks_b = split_documents(raw_docs, 800, 150)
    init_vector_store(chunks_b, force_reload=True)
