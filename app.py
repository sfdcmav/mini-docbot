import os, re
from pathlib import Path
from typing import List, Dict
from flask import Flask, request, render_template, send_from_directory, jsonify
import numpy as np
from rank_bm25 import BM25Okapi
from pypdf import PdfReader
from docx import Document as DocxDocument
import markdown as md
from random import randint


DOC_DIR = Path('docs')
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120
TOP_K = 5
ALLOWED_EXT = {'.txt', '.md', '.pdf', '.docx'}
ST_AVAILABLE = False  # FAST path (no embeddings)

app = Flask(__name__)

GOOGLE_KEY = os.getenv("GOOGLE_API_KEY")

# Gemini (Google AI Studio) — optional
if GOOGLE_KEY:
    import google.generativeai as genai
    genai.configure(api_key=GOOGLE_KEY)
    # Fast + good for demos; swap to "gemini-1.5-pro" if you want stronger reasoning
    GEMINI_MODEL = genai.GenerativeModel("gemini-1.5-flash")
else:
    GEMINI_MODEL = None


def load_text_from_file(path: Path) -> str:
    ext = path.suffix.lower()
    try:
        if ext == '.pdf':
            reader = PdfReader(str(path))
            return '\n'.join(page.extract_text() or '' for page in reader.pages)
        elif ext == '.docx':
            doc = DocxDocument(str(path))
            return '\n'.join(p.text for p in doc.paragraphs)
        elif ext == '.md':
            with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                raw = f.read()
            html = md.markdown(raw)
            return re.sub(r'<[^>]+>', ' ', html)
        else:
            with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                return f.read()
    except Exception as e:
        return f'[Error reading {path.name}: {e}]'

def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    if not text: return []
    chunks, i = [], 0
    while i < len(text):
        chunk = text[i:i+size].strip()
        if chunk: chunks.append(chunk)
        i += max(1, size - overlap)
    return chunks

class Index:
    def __init__(self):
        self.docs: List[Dict] = []
        self.bm25 = None

    def build(self):
        files = [p for p in DOC_DIR.glob('**/*') if p.suffix.lower() in ALLOWED_EXT]
        files.sort()
        self.docs.clear()
        all_texts = []
        for p in files:
            text = load_text_from_file(p)
            for ci, ch in enumerate(chunk_text(text)):
                self.docs.append({'doc_id': len(self.docs), 'file': p.name, 'path': str(p), 'chunk_id': ci, 'text': ch})
                all_texts.append(ch)
        tokenized = [self._tok(d['text']) for d in self.docs]
        self.bm25 = BM25Okapi(tokenized) if tokenized else None

    def _tok(self, s: str):
        return re.findall(r'\w+', s.lower())

    def search(self, query: str, k: int = TOP_K) -> List[Dict]:
        if not self.bm25 or not self.docs: return []
        scores = self.bm25.get_scores(self._tok(query))
        import numpy as _np
        top_idx = _np.argsort(scores)[::-1][:k]
        out = []
        for idx in top_idx:
            d = self.docs[int(idx)]
            out.append({'score': float(scores[int(idx)]), **d})
        return out

index = Index()
index.build()

SYSTEM_PROMPT = (
    "You are a helpful utility helpdesk assistant. "
    "Answer ONLY using the provided context. "
    "If the answer is not in the context, say you couldn't find it and suggest the closest relevant info. "
    "Be concise and practical. End with 'Sources:' listing the filenames you used."
)

def synthesize_answer(query: str, hits: list) -> str:
    # Fallback extractive if no LLM or no hits
    if not hits or GEMINI_MODEL is None:
        if not hits:
            return "I couldn't find relevant content in the provided documents."
        best = hits[0]
        snippet = best["text"][:800]
        return f"Here's what I found in {best['file']} (chunk {best['chunk_id']}):\n\n{snippet}"

    context = "\n\n".join(
        [f"# Source: {h['file']} [chunk {h['chunk_id']}]\n{h['text']}" for h in hits]
    )
    try:
        # Gemini expects a single prompt (can be a list of parts). Keep it simple:
        prompt = f"{SYSTEM_PROMPT}\n\nContext:\n{context}\n\nUser question: {query}"
        resp = GEMINI_MODEL.generate_content(prompt)
        return (resp.text or "").strip() if resp else "I couldn't generate a response."
    except Exception as e:
        # Graceful fallback
        best = hits[0]
        return best["text"][:800] if best else f"LLM error: {e}"


HELP_INTENTS = [
    {"name":"move_in","patterns":[r"\bmove[- ]?in\b",r"\bstart(ing)? service\b",r"\bnew account\b"],
     "steps":[
        "Confirm service address + start date",
        "Verify identity (DL/SSN last-4 or KBA)",
        "Check deposit/credit policy",
        "Select rate plan (TOU/flat) and confirm",
        "Schedule meter read/field visit if required",
        "Send welcome email/SMS with portal setup"
     ]},
    {"name":"move_out","patterns":[r"\bmove[- ]?out\b",r"\bstop service\b",r"\bclosing account\b"],
     "steps":[
        "Confirm stop date + forwarding address",
        "Final read (remote or field order)",
        "Explain proration & final bill delivery",
        "Offer payment plan if balance due",
        "Send closure confirmation"
     ]},
    {"name":"user_setup","patterns":[r"\b(set ?up|create) (user|account|portal)\b",r"\bfirst login\b"],
     "steps":[
        "Capture email/phone; send activation link",
        "Verify identity via OTP/KBA",
        "Enroll in eBill + autopay (optional)",
        "Enable outage alerts & preferences"
     ]},
    {"name":"password_reset","patterns":[r"\bpassword reset\b", r"\bforgot password\b"],
     "steps":[
        "Send reset link to verified contact",
        "Verify OTP; enforce strong password",
        "Confirm login; suggest MFA"
     ]}
]

def detect_helpdesk(query: str):
    hits=[]
    for it in HELP_INTENTS:
        if any(re.search(p, query, flags=re.I) for p in it["patterns"]):
            hits.append({"name":it["name"], "steps":it["steps"]})
    return hits


@app.route('/')
def home():
    return render_template('index.html')

@app.route("/mock/create_ticket", methods=["POST"])
def create_ticket():
    data = request.get_json(force=True)
    return {"ticket_id": f"HD-{randint(10000,99999)}", "intent": data.get("intent")}

@app.route('/health')
def health():
    return {'status': 'ok', 'docs': len(index.docs)}

@app.route('/ask', methods=['POST'])
def ask():
    data = request.get_json(force=True)
    query = data.get('query', '').strip()
    if not query:
        return jsonify({'error': 'empty query'}), 400
    hits = index.search(query, k=TOP_K)
    answer = synthesize_answer(query, hits)
    suggested = detect_helpdesk(query)
    citations = [{'file': h['file'], 'chunk_id': h['chunk_id'], 'score': round(h['score'],3)} for h in hits]
    return jsonify({'answer': answer, 'citations': citations, 'helpdesk': suggested})

@app.route('/embed')
def embed():
    return send_from_directory('static', 'embed.html')

if __name__ == '__main__':
    DOC_DIR.mkdir(exist_ok=True)
    app.run(host='0.0.0.0', port=int(os.getenv('PORT', 3000)), debug=True)