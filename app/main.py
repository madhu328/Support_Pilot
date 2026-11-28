import os, sqlite3, secrets, time
from contextlib import closing
from pathlib import Path
from fastapi import FastAPI, HTTPException, Header
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from langsmith import Client, tracing_context
from app.engine import graph

app=FastAPI(title="SupportPilot",version="1.0.0")
ROOT=Path(__file__).resolve().parents[1]

def db():
    path=os.getenv("SUPPORT_DB","support.db")
    c=sqlite3.connect(path)
    c.row_factory=sqlite3.Row
    c.execute("CREATE TABLE IF NOT EXISTS tickets(id TEXT PRIMARY KEY, question TEXT, status TEXT, reply TEXT, created REAL)")
    c.execute("CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, handoff INTEGER, created REAL)")
    return c

def admin(key):
    expected=os.getenv("ADMIN_TOKEN")
    if not expected or not key or not secrets.compare_digest(expected,key):
        raise HTTPException(401,"Admin authentication required")

class Question(BaseModel):
    question:str=Field(min_length=1,max_length=1000)

class Reply(BaseModel):
    reply:str=Field(min_length=1,max_length=2000)

@app.get("/")
def home(): return FileResponse(ROOT/"static/index.html")

@app.get("/health")
def health(): return {"status":"ok","mode":"demo"}

@app.post("/api/chat")
def chat(body:Question):
    with tracing_context(enabled=False):
        result=graph.invoke({"question":body.question})
    result.pop("question",None)
    with closing(db()) as c:
        with c:
            c.execute("INSERT INTO events(handoff,created) VALUES (?,?)",(int(result["handoff"]),time.time()))
            if result["handoff"]:
                ticket=secrets.token_urlsafe(24)
                c.execute("INSERT INTO tickets VALUES (?,?,?,?,?)",(ticket,body.question,"open","",time.time()))
                result["ticket"]=ticket
    if os.getenv("SUPPORT_TRACE")=="true" and os.getenv("LANGSMITH_API_KEY"):
        try:
            Client().create_run(name="supportpilot-redacted",run_type="chain",inputs={"length_bucket":min(len(body.question)//50,20)},outputs={"intent":result["intent"],"handoff":result["handoff"]},project_name="supportpilot")
        except Exception:
            pass
    return result

@app.get("/api/tickets/{ticket}")
def ticket_status(ticket:str):
    with closing(db()) as c:
        row=c.execute("SELECT status,reply FROM tickets WHERE id=?",(ticket,)).fetchone()
    if not row: raise HTTPException(404,"Ticket not found")
    return dict(row)

@app.get("/api/admin")
def queue(x_admin_token:str|None=Header(default=None)):
    admin(x_admin_token)
    with closing(db()) as c:
        rows=[dict(r) for r in c.execute("SELECT * FROM tickets ORDER BY created DESC")]
        events=c.execute("SELECT count(*),coalesce(sum(handoff),0) FROM events").fetchone()
    return {"tickets":rows,"queries":events[0],"handoffs":events[1],"grounded_answer_rate":(events[0]-events[1])/events[0] if events[0] else None}

@app.post("/api/admin/{ticket}/resolve")
def resolve(ticket:str,body:Reply,x_admin_token:str|None=Header(default=None)):
    admin(x_admin_token)
    with closing(db()) as c:
        with c:
            cur=c.execute("UPDATE tickets SET status='resolved',reply=? WHERE id=? AND status='open'",(body.reply,ticket))
            if not cur.rowcount: raise HTTPException(404,"Open ticket not found")
    return {"status":"resolved"}
