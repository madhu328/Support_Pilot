import json
from app.engine import ROWS,graph,rank
from langsmith import tracing_context

def dataset():
    rows=[]
    for d in ROWS:
        for word in d["keywords"].split():
            rows.append({"question":f"Can you explain {word}?","reference":d["text"],"source":d["id"],"synthetic":True})
    for q in ["Do you sell insurance?","Can I book a flight?","Do you provide childcare?","What is your stock price?","How do I hire a lawyer?","Do you offer tutoring?","Is there a lunar branch?","Can I speak to a human?","What is my order number?","What is today's weather?","Do you sell bicycles?","Can you contact a manager?","Do you offer loans?","Can you review my complaint?"]:
        rows.append({"question":q,"reference":"Human handoff required","source":None,"synthetic":True})
    return rows

def compare():
    rows=dataset()
    results=[]
    with tracing_context(enabled=False):
        for row in rows:
            q=row["question"]
            result=graph.invoke({"question":q})
            naive=rank(q)[0][1]
            results.append({**row,"routed":result["sources"][0]["id"] if result["sources"] else None,"naive":naive.metadata["id"]})
    for mode in ("routed","naive"):
        correct=sum(r[mode]==r["source"] for r in results)
        print(f"{mode}: {correct}/{len(results)} expected route/source matches (not RAGAS)")
    return results

if __name__=="__main__":
    compare()

