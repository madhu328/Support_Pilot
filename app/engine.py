import json, re
from pathlib import Path
from typing import TypedDict
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda
from langgraph.graph import StateGraph, START, END

ROWS = json.loads(Path(__file__).with_name("knowledge.json").read_text(encoding="utf-8-sig"))
DOCS = [Document(page_content=r["text"], metadata={k:v for k,v in r.items() if k!="text"}) for r in ROWS]

def tokens(s):
    return set(re.findall(r"[a-z]+", s.lower()))

def rank(q):
    return sorted([(len(tokens(q)&tokens(d.metadata["keywords"])), d) for d in DOCS], key=lambda x:x[0], reverse=True)

class State(TypedDict, total=False):
    question: str
    intent: str
    confidence: float
    answer: str
    sources: list
    handoff: bool

def route(s):
    q=s["question"].lower()
    ranked=rank(q)
    best=ranked[0][0]
    explicit=bool(re.search(r"\b(human|agent|person|complaint|manager|my order|order number)\b",q))
    ambiguous=best==0 or ranked[1][0]==best
    return {"intent":"handoff" if explicit or ambiguous else ranked[0][1].metadata["intent"],"confidence":0.0 if explicit or ambiguous else min(0.95,0.65+0.1*best)}

def retrieve(s):
    ranked=rank(s["question"])
    d=ranked[0][1]
    return {"answer":d.page_content+" [1]", "sources":[{"id":d.metadata["id"],"title":d.metadata["title"],"text":d.page_content}], "handoff":False}

def escalate(s):
    return {"answer":"I cannot confidently answer this from the demo knowledge base. A human support ticket has been created.", "sources":[], "handoff":True}

g=StateGraph(State)
g.add_node("route",RunnableLambda(route))
g.add_node("retrieve",RunnableLambda(retrieve))
g.add_node("handoff",RunnableLambda(escalate))
g.add_edge(START,"route")
g.add_conditional_edges("route",lambda s:"handoff" if s["intent"]=="handoff" else "retrieve")
g.add_edge("retrieve",END)
g.add_edge("handoff",END)
graph=g.compile()
