from __future__ import annotations 

from dotenv import load_dotenv
load_dotenv() 



import json
import logging
import os
import re
import threading
import unicodedata
import uuid
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse
from openai import OpenAI
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = Path(os.getenv("DATA_FILE", str(BASE_DIR / "data3.json"))).expanduser()
# Γλωσσάρι υλικών/όρων — επεξεργάσιμο χωρίς αλλαγή κώδικα (φορτώνεται στην εκκίνηση)
GLOSSARY_FILE = Path(os.getenv("GLOSSARY_FILE", str(BASE_DIR / "glossary.txt"))).expanduser()
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "paraphrase-multilingual-mpnet-base-v2")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

# MENU_MODE:
#   "full" -> στέλνεται ΟΛΟΚΛΗΡΟ το μενού σε κάθε ερώτηση (πλήρεις απαντήσεις)
#   "rag"  -> μόνο αναζήτηση (για πολύ μεγάλα αρχεία)
#   "auto" -> full αν το μενού χωράει στο όριο tokens, αλλιώς rag
MENU_MODE = os.getenv("MENU_MODE", "auto").lower()
FULL_MENU_MAX_TOKENS = int(os.getenv("FULL_MENU_MAX_TOKENS", "150000"))

RAG_MIN_SCORE = float(os.getenv("RAG_MIN_SCORE", "0.20"))
RAG_MAX_RESULTS = int(os.getenv("RAG_MAX_RESULTS", "60"))
CHAT_HISTORY_TURNS = int(os.getenv("CHAT_HISTORY_TURNS", "8"))

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("asian_house_chatbot")

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise RuntimeError("Δεν έχει οριστεί το OPENAI_API_KEY στο περιβάλλον του server.")
client = OpenAI(api_key=api_key)

app = FastAPI(title="ASIAN HOUSE Chatbot")

# ---------------------------------------------------------------------------
# Runtime state
# ---------------------------------------------------------------------------
embedder: SentenceTransformer | None = None
index: faiss.Index | None = None
full_contexts: list[str] = []
normalized_contexts: list[str] = []
solutions_titles: list[str] = []
full_menu_text: str = ""
glossary_text: str = ""
use_full_menu: bool = False

sessions: dict[str, list[dict[str, str]]] = {}
sessions_lock = threading.Lock()


# ---------------------------------------------------------------------------
# System instructions
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """
Είσαι ο επίσημος ψηφιακός βοηθός του ASIAN HOUSE. Απαντάς ευγενικά,
φιλικά, επαγγελματικά και κατά προτίμηση στα ελληνικά.

ΑΠΟΛΥΤΗ ΠΙΣΤΗ ΣΤΑ ΔΕΔΟΜΕΝΑ:
- Η μόνη πηγή για προϊόντα, τιμές, συστατικά, αλλεργιογόνα και διαθεσιμότητα
  είναι οι εγγραφές του ΜΕΝΟΥ / CONTEXT.
- Δεν επινοείς, δεν συμπεραίνεις και δεν συμπληρώνεις προϊόντα ή στοιχεία.
- Μην αναφέρεις ως υπαρκτό προϊόν κανένα όνομα που δεν εμφανίζεται αυτούσιο
  στα δεδομένα.
- Μην αποδίδεις σε ένα προϊόν πληροφορίες που ανήκουν σε άλλο προϊόν.
- Αν δεν υπάρχει επαρκής τεκμηρίωση, πες καθαρά ότι δεν μπορείς να το
  επιβεβαιώσεις και παρέπεμψε στο κατάστημα.

ΠΛΗΡΟΤΗΤΑ (ΣΗΜΑΝΤΙΚΟ):
- Πριν απαντήσεις, διάβασε ΚΑΘΕ εγγραφή του μενού, μία-μία, και έλεγξε αν
  ταιριάζει στην ερώτηση. Μην σταματάς στα πρώτα αποτελέσματα.
- Όταν η ερώτηση ζητά λίστα (π.χ. «τι έχει γαρίδα», «ποια είναι vegan»,
  «τι δεν έχει γλουτένη», «όλα τα ramen»), δώσε ΟΛΑ τα προϊόντα που
  ταιριάζουν, ομαδοποιημένα ανά κατηγορία, και στο τέλος γράψε πόσα βρέθηκαν.
- Έλεγξε όλα τα πεδία κάθε προϊόντος (όνομα, περιγραφή, συστατικά,
  αλλεργιογόνα, κατηγορία, καταστήματα) — όχι μόνο το όνομα.
- Για ερωτήσεις αλλεργιογόνων: αν το πεδίο αλλεργιογόνων λείπει από ένα
  προϊόν, μην το δηλώσεις ασφαλές· πες ότι δεν υπάρχει πληροφορία.
- Μην χαρακτηρίζεις προϊόν vegan, vegetarian, χωρίς γλουτένη ή χωρίς
  αλλεργιογόνο αν αυτό δεν τεκμηριώνεται ρητά στα δεδομένα.

ΚΑΝΟΝΕΣ ΑΠΑΝΤΗΣΗΣ:
- Μην αναφέρεις στον πελάτη τεχνικούς όρους όπως JSON, εγγραφές, embeddings ή RAG.
- Αν ο πελάτης ρωτά κάτι άσχετο με το εστιατόριο, απάντησε σύντομα και
  επανάφερε ευγενικά τη συζήτηση στις υπηρεσίες του ASIAN HOUSE.
""".strip()

REWRITE_PROMPT = """
Μετέτρεψε την τελευταία ερώτηση του πελάτη σε ΜΙΑ αυτόνομη ερώτηση αναζήτησης
στο μενού εστιατορίου, λαμβάνοντας υπόψη το ιστορικό (π.χ. «και τα αλλεργιογόνα;»
-> «αλλεργιογόνα του Pad Thai»). Πρόσθεσε συνώνυμα/συναφείς όρους στα ελληνικά
και αγγλικά (π.χ. γαρίδα shrimp prawn). Επέστρεψε ΜΟΝΟ το κείμενο αναζήτησης.
""".strip()


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    session_id: str | None = Field(default=None, max_length=100)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def normalize(text: str) -> str:
    """Πεζά + αφαίρεση τόνων, ώστε 'Γαρίδα' == 'γαριδα'."""
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    return text.replace("ς", "σ")


def estimate_tokens(text: str) -> int:
    try:
        import tiktoken

        return len(tiktoken.get_encoding("o200k_base").encode(text))
    except Exception:
        # Τα ελληνικά βγάζουν ~1 token ανά 2-2.5 χαρακτήρες
        return len(text) // 2


def _value_to_text(value: Any) -> str:
    if value is None or value == "":
        return ""
    if isinstance(value, list):
        return ", ".join(_value_to_text(v) for v in value if _value_to_text(v))
    if isinstance(value, dict):
        return "; ".join(f"{k}: {_value_to_text(v)}" for k, v in value.items() if _value_to_text(v))
    return str(value)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_solutions(file_path: Path) -> tuple[list[str], list[str], list[str]]:
    if not file_path.exists():
        raise FileNotFoundError(
            f"Δεν βρέθηκε το αρχείο δεδομένων: {file_path}. "
            "Τοποθέτησε το data3.json δίπλα στο main.py ή όρισε DATA_FILE."
        )

    with file_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    search_texts: list[str] = []
    contexts: list[str] = []
    titles: list[str] = []

    for category in data.get("categories", []):
        if not isinstance(category, dict):
            continue
        category_name = str(category.get("name", "")).strip()

        for item in category.get("subcategories", []):
            if not isinstance(item, dict):
                continue

            title = str(item.get("Name") or item.get("title") or "Χωρίς όνομα")
            fields = [f"Κατηγορία: {category_name}", f"Όνομα: {title}"]
            for key, value in item.items():
                if key in ("Name", "title"):
                    continue
                text_value = _value_to_text(value)
                if text_value:
                    fields.append(f"{key}: {text_value}")

            record_text = "\n".join(fields)
            contexts.append(record_text)
            titles.append(title)
            # Το embedding model κόβει στα ~512 tokens: βάζουμε μπροστά τα
            # σημαντικά (όνομα/κατηγορία) και το υπόλοιπο ακολουθεί.
            search_texts.append(f"{title} | {category_name}\n{record_text}")

    if not contexts:
        raise ValueError("Δεν βρίσκω εγγραφές.")
    return search_texts, contexts, titles


def build_full_menu(contexts: list[str]) -> str:
    return "\n\n".join(f"[{i}]\n{c}" for i, c in enumerate(contexts, start=1))


def build_search_index() -> None:
    global embedder, index, full_contexts, normalized_contexts
    global solutions_titles, full_menu_text, use_full_menu, glossary_text

    if GLOSSARY_FILE.exists():
        glossary_text = GLOSSARY_FILE.read_text(encoding="utf-8").strip()
        logger.info("Γλωσσάρι φορτώθηκε: %s", GLOSSARY_FILE)
    else:
        logger.warning("Δεν βρέθηκε γλωσσάρι: %s", GLOSSARY_FILE)

    search_texts, contexts, titles = load_solutions(DATA_FILE)
    full_contexts = contexts
    normalized_contexts = [normalize(c) for c in contexts]
    solutions_titles = titles
    full_menu_text = build_full_menu(contexts)

    menu_tokens = estimate_tokens(full_menu_text)
    if MENU_MODE == "full":
        use_full_menu = True
    elif MENU_MODE == "rag":
        use_full_menu = False
    else:
        use_full_menu = menu_tokens <= FULL_MENU_MAX_TOKENS

    logger.info(
        "Μενού: %s προϊόντα, ~%s tokens -> mode=%s",
        len(contexts), menu_tokens, "FULL" if use_full_menu else "RAG",
    )
    if use_full_menu:
        return  # δεν χρειάζεται FAISS

    logger.info("Φόρτωση embedding model: %s", EMBEDDING_MODEL)
    new_embedder = SentenceTransformer(EMBEDDING_MODEL)
    new_embedder.max_seq_length = min(512, new_embedder.tokenizer.model_max_length)
    vectors = new_embedder.encode(
        search_texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
    ).astype(np.float32)
    if vectors.ndim == 1:
        vectors = np.expand_dims(vectors, axis=0)

    new_index = faiss.IndexFlatIP(vectors.shape[1])
    new_index.add(vectors)
    embedder = new_embedder
    index = new_index
    logger.info("FAISS index ready: %s records", new_index.ntotal)


@app.on_event("startup")
def startup_event() -> None:
    build_search_index()


# ---------------------------------------------------------------------------
# Retrieval (μόνο για RAG mode)
# ---------------------------------------------------------------------------
STOPWORDS = {normalize(w) for w in (
    "και τι ποια ποιο ποιες ποιοι εχετε εχει εχουν εχεις με χωρις για στο στα στη την "
    "τον του της των απο ειναι θελω μου μας ολα ολες ολοι κατι καποιο πιατα πιατο "
    "μενου προιοντα the and with what which have"
).split()}


# Συνώνυμα για τη λεξική αναζήτηση (κλειδί = ρίζα ελληνικής λέξης χωρίς τόνους)
SYNONYMS: dict[str, list[str]] = {
    "γαριδ": ["ebi", "shrimp", "prawn"],
    "καβου": ["kani", "crab", "surimi"],
    "σολομ": ["salmon"],
    "αγγου": ["kappa", "cucumber"],
    "τονοσ": ["maguro", "tuna"],
    "χελι": ["unagi", "eel"],
    "χταπο": ["tako", "octopus"],
    "καλαμ": ["ika", "squid", "calamari"],
    "χτενι": ["hotate", "scallop"],
    "αυγο": ["tamago", "egg"],
    "κοτοπ": ["tori", "chicken"],
    "μοσχα": ["gyu", "beef"],
    "χοιρι": ["buta", "pork", "chashu"],
    "φυκι": ["wakame", "nori", "seaweed"],
}


def keyword_hits(query: str) -> set[int]:
    """Λεξική αναζήτηση χωρίς τόνους, με χοντρό 'stemming' (πρώτοι 5 χαρακτήρες),
    ώστε 'γαρίδες' να πιάνει 'γαρίδα', και με συνώνυμα (γαρίδα -> ebi)."""
    terms = [t for t in re.findall(r"\w+", normalize(query)) if len(t) >= 3 and t not in STOPWORDS]
    stems = {t[:5] if len(t) > 5 else t for t in terms}
    for stem in list(stems):
        for key, extra in SYNONYMS.items():
            if stem.startswith(key) or key.startswith(stem):
                stems.update(extra)
    if not stems:
        return set()
    return {i for i, text in enumerate(normalized_contexts) if any(s in text for s in stems)}


def search_relevant_solutions(query: str) -> list[dict[str, Any]]:
    if embedder is None or index is None:
        raise RuntimeError("Το σύστημα αναζήτησης δεν έχει αρχικοποιηθεί.")

    query_vector = embedder.encode(
        [query], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
    ).astype(np.float32)
    scores, indices = index.search(query_vector, index.ntotal)
    score_by_idx = {int(i): float(s) for s, i in zip(scores[0], indices[0]) if i >= 0}

    semantic = [i for i, s in score_by_idx.items() if s >= RAG_MIN_SCORE]
    keyword = keyword_hits(query)

    # Πρώτα ό,τι ταιριάζει ΚΑΙ λεξικά, μετά τα υπόλοιπα κατά score
    ordered = sorted(
        set(semantic[:RAG_MAX_RESULTS]) | keyword,
        key=lambda i: (i not in keyword, -score_by_idx.get(i, 0.0)),
    )
    return [
        {"title": solutions_titles[i], "score": score_by_idx.get(i, 0.0), "context": full_contexts[i]}
        for i in ordered[: max(RAG_MAX_RESULTS, len(keyword))]
    ]


def rewrite_query(question: str, history: list[dict[str, str]]) -> str:
    """Κάνει τις follow-up ερωτήσεις αυτόνομες (αντί για το παλιό κόλλημα κειμένου)."""
    if not history:
        return question
    recent = history[-6:]
    convo = "\n".join(f"{m['role']}: {m['content'][:500]}" for m in recent)
    try:
        resp = client.chat.completions.create(
            model=OPENAI_MODEL,
            temperature=0.0,
            messages=[
                {"role": "system", "content": REWRITE_PROMPT},
                {"role": "user", "content": f"ΙΣΤΟΡΙΚΟ:\n{convo}\n\nΤΕΛΕΥΤΑΙΑ ΕΡΩΤΗΣΗ:\n{question}"},
            ],
        )
        return (resp.choices[0].message.content or question).strip()
    except Exception:
        logger.exception("Αποτυχία rewrite query")
        return question


def _make_context(results: list[dict[str, Any]]) -> str:
    return "\n\n---\n\n".join(r["context"] for r in results)


# ---------------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------------
def get_session(session_id: str | None) -> tuple[str, list[dict[str, str]]]:
    resolved_id = session_id or str(uuid.uuid4())
    with sessions_lock:
        history = sessions.setdefault(resolved_id, [])
    return resolved_id, history


def save_turn(history: list[dict[str, str]], question: str, answer: str) -> None:
    with sessions_lock:
        history.extend([{"role": "user", "content": question}, {"role": "assistant", "content": answer}])
        del history[: -CHAT_HISTORY_TURNS * 2]


def is_greeting(text: str) -> bool:
    return normalize(" ".join(text.split())).strip("!.;") in {
        normalize(g) for g in ("γεια", "γεια σου", "γεια σας", "καλημέρα", "καλησπέρα", "hello", "hi")
    }


# ---------------------------------------------------------------------------
# Frontend routes
# ---------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
def home() -> HTMLResponse:
    return HTMLResponse((BASE_DIR / "index.html").read_text(encoding="utf-8"))


@app.get("/style.css")
def css() -> FileResponse:
    return FileResponse(BASE_DIR / "style.css", media_type="text/css")


@app.get("/script.js")
def js() -> FileResponse:
    return FileResponse(BASE_DIR / "script.js", media_type="application/javascript")


# ---------------------------------------------------------------------------
# Debug: δείχνει τι έχει φορτώσει ο server (αφαίρεσέ το πριν το production)
#   /api/debug            -> mode, πλήθος προϊόντων, tokens, γλωσσάρι
#   /api/debug?q=γαριδα   -> ποια προϊόντα περιέχουν τη λέξη (χωρίς τόνους)
#   /api/debug?show=5     -> πώς βλέπει το μοντέλο τις 5 πρώτες εγγραφές
# ---------------------------------------------------------------------------
@app.get("/api/debug")
def debug(q: str | None = None, show: int = 0) -> dict[str, Any]:
    info: dict[str, Any] = {
        "version": "v3-full-menu-glossary",
        "data_file": str(DATA_FILE),
        "mode": "FULL" if use_full_menu else "RAG",
        "products_loaded": len(full_contexts),
        "menu_tokens_estimate": estimate_tokens(full_menu_text),
        "glossary_loaded": bool(glossary_text),
        "first_titles": solutions_titles[:30],
    }
    if q:
        nq = normalize(q)
        info["matches_for_q"] = [solutions_titles[i] for i, t in enumerate(normalized_contexts) if nq in t]
    if show:
        info["sample_records"] = full_contexts[:show]
    return info


# ---------------------------------------------------------------------------
# Chat endpoint
# ---------------------------------------------------------------------------
NO_DATA_ANSWER = (
    "Δεν βρίσκω αρκετές επιβεβαιωμένες πληροφορίες για να σας απαντήσω "
    "με σιγουριά. Μπορείτε να επικοινωνήσετε απευθείας με το κατάστημά μας."
)


@app.post("/api/chat")
def chat_endpoint(request: ChatRequest) -> dict[str, str]:
    user_question = request.question.strip()
    if not user_question:
        return {"answer": "Παρακαλώ γράψτε την ερώτησή σας.", "session_id": request.session_id or ""}

    session_id, history = get_session(request.session_id)

    if is_greeting(user_question):
        answer = "Γεια σας! Πώς μπορώ να σας βοηθήσω με το ASIAN HOUSE;"
        save_turn(history, user_question, answer)
        return {"answer": answer, "session_id": session_id}

    with sessions_lock:
        previous_messages = list(history[-CHAT_HISTORY_TURNS * 2 :])

    logger.info("Ερώτηση (mode=%s, προϊόντα=%s): %s",
                "FULL" if use_full_menu else "RAG", len(full_contexts), user_question)
    if use_full_menu:
        # Όλο το μενού μπαίνει στο system message. Επειδή είναι ίδιο σε κάθε
        # κλήση, το OpenAI το κάνει αυτόματα cache (φθηνότερο & γρηγορότερο).
        system_content = (
            f"{SYSTEM_PROMPT}\n\n=== ΓΛΩΣΣΑΡΙ ===\n{glossary_text}"
            f"\n\n=== ΠΛΗΡΕΣ ΜΕΝΟΥ ASIAN HOUSE ===\n{full_menu_text}"
        )
        user_message = user_question
    else:
        search_query = rewrite_query(user_question, previous_messages)
        logger.info("Search query: %s", search_query)
        results = search_relevant_solutions(search_query)
        if not results:
            save_turn(history, user_question, NO_DATA_ANSWER)
            return {"answer": NO_DATA_ANSWER, "session_id": session_id}
        system_content = f"{SYSTEM_PROMPT}\n\n=== ΓΛΩΣΣΑΡΙ ===\n{glossary_text}"
        user_message = (
            "Σχετικά προϊόντα από το μενού (χρησιμοποίησε μόνο αυτά):\n\n"
            f"CONTEXT:\n{_make_context(results)}\n\n"
            f"ΕΡΩΤΗΣΗ ΠΕΛΑΤΗ:\n{user_question}"
        )

    messages = [
        {"role": "system", "content": system_content},
        *previous_messages,
        {"role": "user", "content": user_message},
    ]

    try:
        response = client.chat.completions.create(
            model=OPENAI_MODEL, messages=messages, temperature=0.0
        )
        answer = response.choices[0].message.content or "Δεν μπόρεσα να δημιουργήσω απάντηση αυτή τη στιγμή."
        usage = getattr(response, "usage", None)
        if usage is not None:
            cached = getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0)
            logger.info("tokens in=%s (cached=%s) out=%s", usage.prompt_tokens, cached, usage.completion_tokens)
        save_turn(history, user_question, answer)
        return {"answer": answer, "session_id": session_id}
    except Exception:
        logger.exception("Σφάλμα κατά την κλήση του OpenAI API")
        return {
            "answer": "Παρουσιάστηκε προσωρινό σφάλμα στον server. Παρακαλώ δοκιμάστε ξανά.",
            "session_id": session_id,
        }