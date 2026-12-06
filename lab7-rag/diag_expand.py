"""diag_expand.py — чи знаходить пошук стор. 15-16 при розширеному запиті (без Groq)."""
import warnings
warnings.filterwarnings("ignore")
from rag_engine import init_vector_store, retrieve_unique, IN_DOMAIN_QUERY

db = init_vector_store([], force_reload=False)
variants = {
    "0. Оригінальний запит": IN_DOMAIN_QUERY,
    "1. + «Комісія зобов'язана»": IN_DOMAIN_QUERY + " Комісія зобов'язана",
    "2. + «обов'язки, права, функції»": IN_DOMAIN_QUERY + " обов'язки, права, функції Комісії",
    "3. + «Комісія має право, зобов'язана»": IN_DOMAIN_QUERY + " Комісія має право і зобов'язана",
}
for name, q in variants.items():
    print(f"\n=== {name} ===")
    for i, (d, dist) in enumerate(retrieve_unique(db, q, 5), 1):
        print(f"#{i} стор. {d.metadata.get('page', 0) + 1} схожість {1 - dist:.2f}")
