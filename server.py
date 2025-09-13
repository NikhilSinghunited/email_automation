from __future__ import annotations
 
import os
import re
import json
import time
import base64
import asyncio
from pathlib import Path
from typing import Optional, List, Dict, TypedDict, Any
from email.utils import formatdate, make_msgid, parseaddr
from email.mime.text import MIMEText
 
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from dotenv import load_dotenv
from bs4 import BeautifulSoup
 
# ---- LangChain / Groq / FAISS ----
from langchain_groq import ChatGroq
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document
from langchain.schema import SystemMessage, HumanMessage
 
# ---- LangGraph ----
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver  # we'll pass thread_id to avoid errors
 
# ---- Gmail API ----
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
 
load_dotenv()
 
# ------------------ Config ------------------
DB_PATH = "vectorstore_db"                 # FAISS folder
SOURCE_FILE = Path("airlines_policy.md")
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
EMBED_MODEL = "all-MiniLM-L6-v2"
TOP_K_DEFAULT = 3
 
# Gmail
CLIENT_SECRET_FILE = "credentials.json"
TOKEN_FILE = "token.json"
SCOPES = [
    "https://www.googleapis.com/auth/gmail.modify",
    "https://www.googleapis.com/auth/gmail.send",
]
TARGET_LABEL_NAME = "agentbox"
REPLIED_LABEL_NAME = "agent-replied"
POLL_INTERVAL_SECONDS = 6
BATCH_SIZE = 5  # max emails per cycle
 
# LLM
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama3-70b-8192")  # don't put key here!
 
SYSTEM_PROMPT = """You are a helpful assistant.
If you don't know the answer with certainty, say "I don’t know" instead of guessing.
Never make up facts, URLs, or numbers.
Answer only based on the provided context.
"""
 
# Draft / Validate prompts (as requested)
DRAFTING_SYSTEM_PROMPT = (
    "You are a helpful and polite customer support agent for Swiss Air. "
    "Use ONLY the provided policy/context documents to answer. Be concise, polite, and do not invent facts. "
    "If the documents don't contain the needed information, say you do not have enough information and will escalate."
)
DRAFTING_USER_TEMPLATE = """Retrieved Documents:
---
{retrieved_docs}
---
 
Customer Email:
---
{email_content}
---
 
Your Reply:
"""
 
VALIDATION_SYSTEM_PROMPT = (
    "You are a quality assurance validator. Evaluate a draft email reply using only the provided context documents. "
    "Return STRICT JSON with keys: is_valid (boolean), reason (string). "
    "Criteria: (1) Reply must be factually consistent with context, (2) Contains no PII, (3) Polite tone."
)
VALIDATION_USER_TEMPLATE = """Context Documents:
---
{retrieved_docs}
---
 
Draft Reply:
---
{draft_reply}
---
 
Return JSON only with keys "is_valid" and "reason".
"""
 
# ------------------ Globals ------------------
_embeddings: Optional[SentenceTransformerEmbeddings] = None
_vectorstore: Optional[FAISS] = None
 
def get_embeddings() -> SentenceTransformerEmbeddings:
    global _embeddings
    if _embeddings is None:
        _embeddings = SentenceTransformerEmbeddings(model_name=EMBED_MODEL)
    return _embeddings
 
def vs_exists() -> bool:
    return Path(DB_PATH).exists() and any(Path(DB_PATH).glob("*"))
 
def get_vectorstore() -> FAISS:
    global _vectorstore
    if _vectorstore is not None:
        return _vectorstore
    if not vs_exists():
        raise RuntimeError("Vector DB not found. Call /rebuild first.")
    _vectorstore = FAISS.load_local(DB_PATH, get_embeddings(), allow_dangerous_deserialization=True)
    return _vectorstore
 
# ------------------ LLM ------------------
def llm_answer(question: str, context: str) -> str:
    if not GROQ_API_KEY:
        return "(LLM not configured)"
    llm = ChatGroq(temperature=0, groq_api_key=GROQ_API_KEY, model=GROQ_MODEL)
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"Context:\n{context}\n\nQuestion: {question}")
    ]
    return llm.invoke(messages).content.strip()
 
def make_llm() -> ChatGroq:
    if not GROQ_API_KEY:
        raise RuntimeError("Set GROQ_API_KEY and GROQ_MODEL")
    return ChatGroq(temperature=0.2, groq_api_key=GROQ_API_KEY, model=GROQ_MODEL)
 
LLM: Optional[ChatGroq] = None  # set on startup
 
def llm_invoke(system_prompt: str, user_content: str) -> str:
    res = LLM.invoke([SystemMessage(content=system_prompt), HumanMessage(content=user_content)])
    return (res.content or "").strip()
 
# ------------------ Build / Rebuild ------------------
def rebuild_db() -> Dict:
    global _vectorstore
    if not SOURCE_FILE.exists():
        raise FileNotFoundError(f"{SOURCE_FILE} not found. Put your content there.")
    text = SOURCE_FILE.read_text(encoding="utf-8")
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = splitter.split_text(text)
    docs = [Document(page_content=ch) for ch in chunks]
    vs = FAISS.from_documents(docs, get_embeddings())
    vs.save_local(DB_PATH)
    _vectorstore = vs
    return {"chunks_indexed": len(docs), "db_path": DB_PATH}
 
# ------------------ Gmail helpers ------------------
def authenticate_gmail():
    creds = None
    if os.path.exists(TOKEN_FILE):
        creds = Credentials.from_authorized_user_file(TOKEN_FILE, SCOPES)
    if not creds or not creds.valid:
        flow = InstalledAppFlow.from_client_secrets_file(CLIENT_SECRET_FILE, SCOPES)
        creds = flow.run_local_server(port=8080)
        with open(TOKEN_FILE, "w") as f:
            f.write(creds.to_json())
    return creds
 
def gmail_service():
    return build("gmail", "v1", credentials=authenticate_gmail())
 
def get_label_id(service, name: str) -> Optional[str]:
    labels = service.users().labels().list(userId="me").execute().get("labels", [])
    for lbl in labels:
        if lbl["name"].lower() == name.lower():
            return lbl["id"]
    return None
 
def get_or_create_label_id(service, name: str) -> str:
    lid = get_label_id(service, name)
    if lid:
        return lid
    body = {"name": name, "labelListVisibility": "labelShow", "messageListVisibility": "show"}
    created = service.users().labels().create(userId="me", body=body).execute()
    return created["id"]
 
def fetch_target_messages(service, max_results=BATCH_SIZE) -> List[dict]:
    q = f'label:{TARGET_LABEL_NAME} is:unread -from:me -label:{REPLIED_LABEL_NAME} -in:chats'
    res = service.users().messages().list(userId="me", q=q, maxResults=max_results).execute()
    return res.get("messages", [])
 
def get_message_detail(service, msg_id: str) -> dict:
    return service.users().messages().get(userId="me", id=msg_id, format="full").execute()
 
def decode_body(payload: dict) -> str:
    def clean(s: str) -> str:
        if "<html" in s.lower():
            soup = BeautifulSoup(s, "html.parser")
            t = soup.get_text()
            t = re.sub(r"\n\s*\n", "\n\n", t)
            return t.strip()
        return s.strip()
 
    body = ""
    if "data" in payload.get("body", {}):
        data = payload["body"]["data"]
        body = base64.urlsafe_b64decode(data).decode("utf-8", errors="ignore")
    else:
        parts = payload.get("parts", []) or []
        stack = parts[:]
        while stack:
            p = stack.pop()
            if p.get("mimeType") in ["text/plain", "text/html"]:
                data = p.get("body", {}).get("data")
                if data:
                    body = base64.urlsafe_b64decode(data).decode("utf-8", errors="ignore")
                    break
            if p.get("parts"):
                stack.extend(p["parts"])
    return clean(body)
 
def header(headers: List[dict], name: str) -> str:
    for h in headers:
        if h.get("name") == name:
            return h.get("value", "")
    return ""
 
def send_gmail_reply(service, thread_id: str, to_addr: str, subject: str, in_reply_to: Optional[str], text: str):
    if not subject.lower().startswith("re:"):
        subject = "Re: " + subject
    msg = MIMEText(text, _charset="utf-8")
    msg["To"] = to_addr
    msg["Subject"] = subject
    msg["Date"] = formatdate(localtime=True)
    msg["Message-ID"] = make_msgid()
    if in_reply_to:
        msg["In-Reply-To"] = in_reply_to
        msg["References"] = in_reply_to
    raw = base64.urlsafe_b64encode(msg.as_bytes()).decode("utf-8")
    service.users().messages().send(userId="me", body={"raw": raw, "threadId": thread_id}).execute()
 
def mark_replied_and_read(service, msg_id: str, replied_label_id: str):
    service.users().messages().modify(
        userId="me",
        id=msg_id,
        body={"addLabelIds": [replied_label_id], "removeLabelIds": ["UNREAD"]},
    ).execute()
 
# ------------------ Agent State ------------------
class AgentState(TypedDict):
    email_content: str
    original_sender: str
    retrieved_docs: List[str]
    draft_reply: str
    validation_result: dict
    rewrite_count: int
    final_reply: str
    log: List[str]
    # internal metadata for Gmail
    _gmail_meta: Dict[str, Any]
 
STATUS = {"state": "idle"}
RUN_LOGS: List[Dict[str, Any]] = []
MAX_LOGS = 100
 
def log_line(state: AgentState, msg: str):
    state["log"].append(msg)
 
# ------------------ Nodes ------------------
def retrieve_context(state: AgentState) -> AgentState:
    # use FAISS retriever
    vs = get_vectorstore()
    docs = vs.similarity_search(state["email_content"], k=max(1, TOP_K_DEFAULT))
    state["retrieved_docs"] = [d.page_content for d in docs]
    log_line(state, f"retrieve_context: got {len(state['retrieved_docs'])} docs")
    return state
 
def draft_reply(state: AgentState) -> AgentState:
    retrieved = "\n\n---\n\n".join(state["retrieved_docs"]) or "(no docs)"
    user_block = DRAFTING_USER_TEMPLATE.format(retrieved_docs=retrieved, email_content=state["email_content"])
    state["draft_reply"] = llm_invoke(DRAFTING_SYSTEM_PROMPT, user_block)
    log_line(state, "draft_reply: drafted")
    return state
 
def validate_reply(state: AgentState) -> AgentState:
    retrieved = "\n\n---\n\n".join(state["retrieved_docs"]) or "(no docs)"
    val_user = VALIDATION_USER_TEMPLATE.format(retrieved_docs=retrieved, draft_reply=state["draft_reply"])
    raw = llm_invoke(VALIDATION_SYSTEM_PROMPT, val_user).strip().strip("`").strip()
    try:
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("not a dict")
        ok = bool(data.get("is_valid"))
        reason = str(data.get("reason", ""))
        state["validation_result"] = {"is_valid": ok, "reason": reason}
    except Exception:
        state["validation_result"] = {"is_valid": False, "reason": "Validator returned invalid JSON."}
    log_line(state, f"validate_reply: {state['validation_result']}")
    return state
 
def rewrite_reply(state: AgentState) -> AgentState:
    fb = state["validation_result"].get("reason", "No reason")
    guidance = (
        "Revise the reply so it is strictly supported by the context and contains no PII. "
        "If the context lacks the answer, say so and escalate politely."
    )
    prompt = (
        f"Context:\n{chr(10).join(state['retrieved_docs'])}\n\n"
        f"Original Draft:\n{state['draft_reply']}\n\n"
        f"Validator Feedback:\n{fb}\n\n"
        f"{guidance}\n\n"
        f"Return only the revised email body."
    )
    state["draft_reply"] = llm_invoke(DRAFTING_SYSTEM_PROMPT, prompt)
    state["rewrite_count"] += 1
    log_line(state, f"rewrite_reply: rewrite_count={state['rewrite_count']}")
    return state
 
def send_email(state: AgentState) -> AgentState:
    svc = gmail_service()
    replied_label_id = get_or_create_label_id(svc, REPLIED_LABEL_NAME)
    meta = state["_gmail_meta"]
    send_gmail_reply(
        svc,
        thread_id=meta["thread_id"],
        to_addr=meta["from_addr"],
        subject=meta["subject"],
        in_reply_to=meta.get("message_id"),
        text=state["draft_reply"],
    )
    mark_replied_and_read(svc, meta["msg_id"], replied_label_id)
    state["final_reply"] = state["draft_reply"]
    log_line(state, "send_email: sent + marked read + labeled agent-replied")
    return state
 
def escalate(state: AgentState) -> AgentState:
    state["final_reply"] = ""
    log_line(state, "escalate: handing off to human (max rewrites exceeded)")
    return state
 
def route_after_validate(state: AgentState):
    if state["validation_result"].get("is_valid"):
        return "send_email"
    if state["rewrite_count"] < 2:
        return "rewrite_reply"
    return "escalate"
 
# Build the graph
builder = StateGraph(AgentState)
builder.add_node("retrieve_context", retrieve_context)
builder.add_node("draft_reply", draft_reply)
builder.add_node("validate_reply", validate_reply)
builder.add_node("rewrite_reply", rewrite_reply)
builder.add_node("send_email", send_email)
builder.add_node("escalate", escalate)
builder.set_entry_point("retrieve_context")
builder.add_edge("retrieve_context", "draft_reply")
builder.add_edge("draft_reply", "validate_reply")
builder.add_conditional_edges("validate_reply", route_after_validate, {
    "send_email": "send_email",
    "rewrite_reply": "rewrite_reply",
    "escalate": "escalate",
})
builder.add_edge("rewrite_reply", "validate_reply")
builder.add_edge("send_email", END)
builder.add_edge("escalate", END)
 
CHECKPOINTER = MemorySaver()
GRAPH = builder.compile(checkpointer=CHECKPOINTER)  # we will pass thread_id at invoke()
 
# ------------------ Processing one Gmail message ------------------
def process_message(detail: dict) -> Dict[str, Any]:
    payload = detail.get("payload", {})
    headers = payload.get("headers", [])
 
    from_raw = header(headers, "From") or ""
    from_addr = parseaddr(from_raw)[1]
    subject = header(headers, "Subject") or ""
    message_id = header(headers, "Message-Id") or header(headers, "Message-ID")
    body_text = decode_body(payload)
    thread_id = detail.get("threadId")
    msg_id = detail.get("id")
 
    # Build initial state
    state: AgentState = {
        "email_content": body_text,
        "original_sender": from_addr,
        "retrieved_docs": [],
        "draft_reply": "",
        "validation_result": {},
        "rewrite_count": 0,
        "final_reply": "",
        "log": [],
        "_gmail_meta": {
            "from_addr": from_addr,
            "subject": subject,
            "message_id": message_id,
            "thread_id": thread_id,
            "msg_id": msg_id,
        },
    }
    log_line(state, f"start: from={from_addr} subject={subject}")
 
    # Run graph with thread_id so MemorySaver is happy
    result = GRAPH.invoke(state, config={"configurable": {"thread_id": msg_id}})
 
    RUN_LOGS.append({
        "from": from_addr,
        "subject": subject,
        "log": result["log"],
        "retrieved_docs": result["retrieved_docs"],
        "final_reply": result["final_reply"],
        "validation_result": result["validation_result"],
        "rewrite_count": result["rewrite_count"],
        "status": "sent" if result["final_reply"] else "escalated",
        "ts": int(time.time()),
    })
    if len(RUN_LOGS) > MAX_LOGS:
        del RUN_LOGS[0]
 
    return {"processed": 1}
 
# ------------------ Poller (async) ------------------
RUNNING = True
 
async def poll_loop():
    global RUNNING
    svc = gmail_service()
    get_or_create_label_id(svc, REPLIED_LABEL_NAME)  # ensure exists
 
    while RUNNING:
        try:
            STATUS["state"] = "processing"
            msgs = fetch_target_messages(svc, max_results=BATCH_SIZE)
            if not msgs:
                STATUS["state"] = "idle"
                await asyncio.sleep(POLL_INTERVAL_SECONDS)
                continue
 
            # fetch full details and process sequentially (simple & safe); can parallelize if needed
            for m in msgs:
                detail = get_message_detail(svc, m["id"])
                try:
                    process_message(detail)
                except Exception as inner_e:
                    RUN_LOGS.append({"from":"", "subject":"", "log":[f"process_error: {inner_e}"], "retrieved_docs":[], "final_reply":"", "validation_result":{}, "rewrite_count":0, "status":"error", "ts": int(time.time())})
                    if len(RUN_LOGS) > MAX_LOGS: del RUN_LOGS[0]
 
            STATUS["state"] = "idle"
        except Exception as e:
            RUN_LOGS.append({"from":"", "subject":"", "log":[f"poll_error: {e}"], "retrieved_docs":[], "final_reply":"", "validation_result":{}, "rewrite_count":0, "status":"error", "ts": int(time.time())})
            if len(RUN_LOGS) > MAX_LOGS: del RUN_LOGS[0]
            STATUS["state"] = "idle"
            await asyncio.sleep(POLL_INTERVAL_SECONDS)
 
# ------------------ FastAPI ------------------
app = FastAPI(title="FAISS RAG + LangGraph Gmail Agent")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)
 
class AskIn(BaseModel):
    q: str
    top_k: Optional[int] = TOP_K_DEFAULT
 
@app.get("/health")
def health():
    return {
        "ok": True,
        "db_present": vs_exists(),
        "embeddings_loaded": _embeddings is not None,
        "llm": bool(GROQ_API_KEY),
    }
 
@app.post("/rebuild")
def rebuild():
    info = rebuild_db()
    return {"status": "rebuilt", **info}
 
@app.post("/ask")
def ask(payload: AskIn):
    # ensure DB exists
    try:
        vectorstore = get_vectorstore()
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))
 
    k = max(1, int(payload.top_k or TOP_K_DEFAULT))
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    docs = retriever.get_relevant_documents(payload.q)
    context = "\n".join(d.page_content for d in docs)
    answer = llm_answer(payload.q, context) if GROQ_API_KEY else None
 
    return {
        "query": payload.q,
        "top_k": k,
        "answer": answer,
        "matches": [{"text": d.page_content} for d in docs],
    }
 
# New endpoints for the agent
class TriggerResponse(BaseModel):
    processed: int = 0
    note: Optional[str] = None
    error: Optional[str] = None
 
@app.get("/status")
def status():
    return {"status": STATUS["state"], "queued_logs": len(RUN_LOGS)}
 
@app.get("/logs")
def logs():
    return RUN_LOGS[-50:]
 
@app.post("/trigger-run", response_model=TriggerResponse)
def trigger_run():
    svc = gmail_service()
    target_id = get_label_id(svc, TARGET_LABEL_NAME)
    if not target_id:
        return {"processed": 0, "note": f"Label '{TARGET_LABEL_NAME}' not found."}
    msgs = fetch_target_messages(svc, max_results=1)
    if not msgs:
        return {"processed": 0, "note": f"no unread email with label:{TARGET_LABEL_NAME}"}
    detail = get_message_detail(svc, msgs[0]["id"])
    try:
        out = process_message(detail)
        return out
    except HttpError as e:
        return {"processed": 0, "error": str(e)}
 
# Simple UI
@app.get("/", response_class=HTMLResponse)
def ui():
    return """
<!doctype html>
<html>
<head>
<meta charset="utf-8" />
<title>Agent</title>
<style>
body{font-family:system-ui,-apple-system,Segoe UI,Roboto,Arial,sans-serif;max-width:900px;margin:24px auto;padding:0 16px}
.card{border:1px solid #ddd;border-radius:12px;padding:16px;margin-bottom:16px;box-shadow:0 1px 3px rgba(0,0,0,.05)}
.btn{padding:10px 14px;border:1px solid #333;border-radius:10px;background:#fff;cursor:pointer}
pre{white-space:pre-wrap;word-wrap:break-word;background:#fafafa;border:1px solid #eee;padding:12px;border-radius:8px}
small{color:#555}
</style>
</head>
<body>
  <h1>FAISS RAG + LangGraph Gmail Agent</h1>
  <div class="card">
    <button class="btn" onclick="trigger()">Process One Email Now</button>
    <span id="status"></span>
  </div>
  <div class="card">
    <h3>Recent Runs</h3>
    <div id="logs"></div>
  </div>
<script>
async function refresh(){
  const s = await fetch('/status').then(r=>r.json());
  document.getElementById('status').textContent = ' | status: '+s.status+' | logs: '+s.queued_logs;
  const logs = await fetch('/logs').then(r=>r.json());
  const wrap = document.getElementById('logs');
  wrap.innerHTML = logs.slice().reverse().map(x => `
    <div style="margin-bottom:14px">
      <div><b>${x.subject||'(no subject)'}</b> — <small>${x.status}</small></div>
      <details><summary>Explainability Log</summary><pre>${(x.log||[]).join('\\n')}</pre></details>
      <details><summary>Retrieved Docs (${(x.retrieved_docs||[]).length})</summary><pre>${(x.retrieved_docs||[]).join('\\n---\\n')}</pre></details>
      ${x.final_reply ? `<details open><summary>Final Reply</summary><pre>${x.final_reply}</pre></details>` : ''}
      <details><summary>Validation</summary><pre>${JSON.stringify(x.validation_result||{}, null, 2)}</pre></details>
    </div>`).join('');
}
async function trigger(){ await fetch('/trigger-run', {method:'POST'}); await refresh(); }
setInterval(refresh, 3000); refresh();
</script>
</body>
</html>
    """
 
# FastAPI lifespan
from pathlib import Path

@app.on_event("startup")
async def _startup():
    global LLM, _vectorstore
    LLM = make_llm()

    # Auto-build FAISS if missing
    try:
        if not vs_exists():
            info = rebuild_db()
            print(f"[startup] Built FAISS DB: {info}")
        _vectorstore = FAISS.load_local(DB_PATH, get_embeddings(), allow_dangerous_deserialization=True)
    except FileNotFoundError as e:
        # airlines_policy.md missing; start without RAG, but API stays up
        print(f"[startup] Skipping FAISS init: {e}")
    except Exception as e:
        print(f"[startup] FAISS init error: {e}")

    asyncio.create_task(poll_loop())

 
@app.on_event("shutdown")
async def _shutdown():
    global RUNNING
    RUNNING = False
 
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
 
 