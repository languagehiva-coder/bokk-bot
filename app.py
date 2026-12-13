import glob
import json
import os
import pickle
import re
import time
from datetime import datetime, timedelta, timezone

import streamlit as st
import streamlit.components.v1 as components
from google import genai
from google.genai import errors, types
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

API_KEY = ""  # <-- paste your Gemini key between the quotes (local testing only)
MODEL = "gemini-3.5-flash-lite"
SOLVE_MODEL = "gemini-4-hydrogen"  # strong model for solving
BACKUP_MODEL = "gemini-3.8-flash"  # used if the strong model is busy or fails
BOOKS_DIR = "books"

st.set_page_config(page_title="Book Bot", page_icon="📚")


def get_secret(name):
    try:
        return st.secrets[name]
    except Exception:
        return os.environ.get(name)


# ---------- login: every person has their own history ----------
def get_users():
    try:
        users = dict(st.secrets["users"])
    except Exception:
        users = {}
    if not users and get_secret("APP_PASSWORD"):
        users = {"me": get_secret("APP_PASSWORD")}
    return users


USERS = get_users()
if USERS:
    if "user" not in st.session_state:
        st.title("📚 Book Bot")
        with st.form("login"):
            name = st.text_input("Username")
            pw = st.text_input("Password", type="password")
            ok = st.form_submit_button("Login")
        if ok:
            if name in USERS and str(USERS[name]) == pw:
                st.session_state.user = name
                st.rerun()
            else:
                st.error("Wrong username or password.")
        st.stop()
    USER = st.session_state.user
else:
    USER = "local"


# ---------- Firestore: saves the history for 30 days ----------
KEEP_DAYS = 30


@st.cache_resource
def get_db():
    raw = get_secret("FIREBASE_JSON")
    if not raw:
        return None, "FIREBASE_JSON is not set"
    try:
        from google.cloud import firestore
        from google.oauth2 import service_account

        info = json.loads(raw)
        creds = service_account.Credentials.from_service_account_info(info)
        return firestore.Client(credentials=creds, project=info["project_id"]), None
    except Exception as e:
        return None, str(e)


db, db_error = get_db()


def db_load(user):
    from google.cloud.firestore_v1.base_query import FieldFilter

    docs = db.collection("chats").where(filter=FieldFilter("user", "==", user)).stream()
    rows = sorted((d.to_dict() for d in docs), key=lambda r: r["created"])[-200:]
    return [
        {"role": r["role"], "content": r["content"],
         "mermaid": r.get("mermaid"), "sources": r.get("sources")}
        for r in rows
    ]


def db_save(user, msg):
    if not db:
        return
    try:
        db.collection("chats").add({
            "user": user,
            "role": msg["role"],
            "content": msg["content"],
            "mermaid": msg.get("mermaid"),
            "sources": msg.get("sources"),
            "created": datetime.now(timezone.utc),
        })
    except Exception as e:
        st.sidebar.warning(f"Could not save history: {e}")


def db_delete_old():
    from google.cloud.firestore_v1.base_query import FieldFilter

    cutoff = datetime.now(timezone.utc) - timedelta(days=KEEP_DAYS)
    for d in db.collection("chats").where(filter=FieldFilter("created", "<", cutoff)).stream():
        d.reference.delete()


def db_delete_user(user):
    from google.cloud.firestore_v1.base_query import FieldFilter

    for d in db.collection("chats").where(filter=FieldFilter("user", "==", user)).stream():
        d.reference.delete()


api_key = API_KEY or get_secret("GEMINI_API_KEY")
if not api_key:
    st.error("GEMINI_API_KEY is not set. Check .streamlit/secrets.toml")
    st.stop()
client = genai.Client(api_key=api_key)


def solve_with_fallback(contents):
    """Try the strong model, retry once, then use backup models if Google has errors."""
    tries = [(SOLVE_MODEL, 0), (SOLVE_MODEL, 3), (BACKUP_MODEL, 0), (MODEL, 0)]
    last = None
    for model, wait in tries:
        try:
            if wait:
                time.sleep(wait)
            return client.models.generate_content(model=model, contents=contents).text
        except errors.APIError as e:
            last = e
            print(f"Model {model} failed: {e}", flush=True)
    raise last


# ---------- load books once (slow part is saved on disk) ----------
CACHE_FILE = "chunks_cache.pkl"


def extract_chunks():
    paths = sorted(glob.glob(f"{BOOKS_DIR}/*.pdf"))
    signature = [(p, os.path.getsize(p)) for p in paths]  # no date: it changes on GitHub/cloud

    # reuse the saved result if the books did not change
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, "rb") as f:
                saved = pickle.load(f)
            if saved["signature"] == signature:
                return saved["chunks"]
        except Exception:
            pass

    chunks = []  # (book, page, text)
    for path in paths:
        book = os.path.basename(path)
        reader = PdfReader(path)
        total = len(reader.pages)
        for i, page in enumerate(reader.pages, start=1):
            if i % 20 == 0 or i == total:
                print(f"Reading {book}: page {i}/{total}", flush=True)
            text = (page.extract_text() or "").strip()
            for start in range(0, len(text), 900):
                piece = text[max(0, start - 150): start + 900].strip()
                if len(piece) > 80:
                    chunks.append((book, i, piece))

    with open(CACHE_FILE, "wb") as f:
        pickle.dump({"signature": signature, "chunks": chunks}, f)
    return chunks


@st.cache_resource(show_spinner="Reading books (first time is slow, look at the CMD window)...")
def load_index():
    chunks = extract_chunks()
    if not chunks:
        return None, None, []
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), sublinear_tf=True)
    matrix = vec.fit_transform([c[2] for c in chunks])
    return vec, matrix, chunks


vec, matrix, chunks = load_index()
if not chunks:
    st.warning("No readable text found. Put text-based PDFs in the 'books' folder.")
    st.stop()


def search(query, k=6):
    sims = cosine_similarity(vec.transform([query]), matrix)[0]
    top = sims.argsort()[::-1][:k]
    return [chunks[i] for i in top]


def show_mermaid(code):
    components.html(
        f"""<pre class="mermaid">{code}</pre>
        <script type="module">
        import mermaid from "https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.esm.min.mjs";
        mermaid.initialize({{startOnLoad:true}});
        </script>""",
        height=450,
        scrolling=True,
    )


# ---------- chat history ----------
if "messages" not in st.session_state:
    st.session_state.messages = []
    if db:
        try:
            db_delete_old()  # remove messages older than 30 days
            st.session_state.messages = db_load(USER)
        except Exception as e:
            st.sidebar.warning(f"Could not load history: {e}")

with st.sidebar:
    if USERS:
        st.write(f"👤 {USER}")
    if db:
        if st.button("🗑️ Delete my history"):
            try:
                db_delete_user(USER)
            except Exception as e:
                st.warning(f"Could not delete: {e}")
            st.session_state.messages = []
            st.rerun()
    else:
        st.caption("History is NOT saved after refresh.")
        if db_error and db_error != "FIREBASE_JSON is not set":
            st.warning(f"Firestore error: {db_error}")
        if st.button("🗑️ New chat"):
            st.session_state.messages = []
            st.rerun()
    if USERS and st.button("Logout"):
        del st.session_state["user"]
        st.session_state.pop("messages", None)
        st.rerun()

st.markdown(
    "<style>[data-testid='stChatMessage'] p, [data-testid='stChatMessage'] li "
    "{unicode-bidi: plaintext;}</style>",
    unsafe_allow_html=True,
)
st.title("📚 Book Bot")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg.get("image"):
            st.image(msg["image"], width=300)
        st.markdown(msg["content"])
        if msg.get("mermaid"):
            show_mermaid(msg["mermaid"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for s in msg["sources"]:
                    st.write(s)

# ---------- input box with paperclip for images ----------
prompt = st.chat_input(
    "Ask a question or attach a photo...",
    accept_file=True,
    file_type=["png", "jpg", "jpeg"],
)

if prompt:
    text = (prompt.text or "").strip()
    files = prompt.files or []
    img = files[0] if files else None

    user_msg = {"role": "user", "content": text or "📷 (photo)"}
    if img:
        user_msg["image"] = img.getvalue()
    st.session_state.messages.append(user_msg)
    db_save(USER, user_msg)
    with st.chat_message("user"):
        if img:
            st.image(img.getvalue(), width=300)
        st.markdown(user_msg["content"])

    with st.chat_message("assistant"):
        question = text
        if img:
            with st.spinner("Reading the photo..."):
                r = client.models.generate_content(
                    model=MODEL,
                    contents=[
                        types.Part.from_bytes(data=img.getvalue(), mime_type=img.type or "image/jpeg"),
                        "Write exactly the question text in this image (including options if any). Output only the text.",
                    ],
                )
                question = (text + "\n" + r.text.strip()).strip()

        # step 1: find the topic/formulas needed, to search the books better
        with st.spinner("Searching the books..."):
            kw = client.models.generate_content(
                model=MODEL,
                contents=(
                    "List 8 short search keywords (topic name, laws, formulas names, "
                    "key terms) that a textbook would use to teach how to solve this "
                    "problem. Use the same language as the problem. Output only the "
                    f"keywords separated by spaces.\n\nProblem:\n{question}"
                ),
            ).text
        hits = search(question + " " + kw, k=8)
        context = "\n\n".join(f"[{b} - page {p}]\n{t}" for b, p, t in hits)

        # last few messages, so follow-up questions work
        history = "\n".join(
            f"{m['role']}: {m['content']}" for m in st.session_state.messages[-7:-1]
        )

        full_prompt = f"""You are a very careful, precise math and physics tutor.
Solve the problem truly step by step, like a teacher writing on the board.

RULES:
1. Structure: write numbered steps (1, 2, 3, ...). In each step say what you do
   and why (name the law/formula/property), then show the calculation in LaTeX.
   Do NOT skip algebra or arithmetic steps. One idea per step.
2. Use the BOOK EXCERPTS below as your reference: use the formulas, definitions,
   methods and notation of the books, and mention the book name and page when you
   use them. If something needed is not in the books, you may use standard
   knowledge, but say clearly in Persian: "این بخش در کتاب‌ها نیست."
3. Write all formulas and numbers with LaTeX: $...$ inline, $$...$$ for block equations.
4. Before the final answer, double-check: verify by substituting back, or check
   the units and the arithmetic. If you find a mistake, fix it.
5. If the problem has options (a/b/c/d or 1/2/3/4), compare your result with the
   options and finish with a last line like: **جواب نهایی: گزینه ۳ → مقدار**.
   If there are no options, finish with: **جواب نهایی: مقدار**.
6. ALWAYS write the whole explanation in PERSIAN (Farsi), even if the problem or the
   books are in English. Only formulas stay in LaTeX. Write all labels in Persian too.
7. DO NOT draw a diagram by default. Add ONE ```mermaid diagram only if the problem
   truly cannot be understood without it (rare). Most problems need no diagram.

PREVIOUS CHAT:
{history}

BOOK EXCERPTS:
{context}

PROBLEM:
{question}"""

        with st.spinner("Solving..."):
            ans = solve_with_fallback(full_prompt)

        m = re.search(r"```mermaid\s*(.*?)```", ans, re.S)
        text_part = re.sub(r"```mermaid.*?```", "", ans, flags=re.S).strip()
        code = m.group(1).strip() if m else None
        sources = [f"{b} — page {p}" for b, p, _ in hits]

        st.markdown(text_part)
        if code:
            show_mermaid(code)
        with st.expander("Sources"):
            for s in sources:
                st.write(s)

    assistant_msg = {"role": "assistant", "content": text_part, "mermaid": code, "sources": sources}
    st.session_state.messages.append(assistant_msg)
    db_save(USER, assistant_msg)
