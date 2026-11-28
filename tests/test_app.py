from fastapi.testclient import TestClient
from app.main import app
from app.engine import graph

def test_grounded():
    result=graph.invoke({"question":"What are the opening hours?"})
    assert not result["handoff"]
    assert result["sources"][0]["id"]=="hours"
    assert result["sources"][0]["text"] in result["answer"]

def test_ticket(tmp_path,monkeypatch):
    monkeypatch.setenv("SUPPORT_DB",str(tmp_path/"test.db"))
    monkeypatch.setenv("ADMIN_TOKEN","test-only-value")
    c=TestClient(app)
    assert c.get("/health").status_code==200
    assert c.get("/").status_code==200
    assert c.get("/api/admin").status_code==401
    d=c.post("/api/chat",json={"question":"I want a human"}).json()
    assert d["handoff"]
    t=d["ticket"]
    assert c.get("/api/tickets/"+t).json()["status"]=="open"
    headers={"X-Admin-Token":"test-only-value"}
    assert c.post("/api/admin/"+t+"/resolve",json={"reply":"We can assist."},headers=headers).status_code==200
    assert c.get("/api/tickets/"+t).json()["reply"]=="We can assist."
    assert c.get("/api/admin",headers=headers).json()["handoffs"]==1

def test_unknown():
    assert graph.invoke({"question":"What is the weather on Mars?"})["handoff"]
