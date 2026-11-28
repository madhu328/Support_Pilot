"""Optional RAGAS evaluation; requires explicitly configured judge credentials."""
import os
from eval.compare import dataset
from app.engine import graph,rank
from langsmith import tracing_context

def main():
    if os.getenv("RUN_PAID_JUDGE")!="yes":
        raise SystemExit("Set RUN_PAID_JUDGE=yes only if you accept judge API costs.")
    from ragas import EvaluationDataset, SingleTurnSample, evaluate
    from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference
    from langchain_openai import ChatOpenAI
    from ragas.llms import LangchainLLMWrapper
    judge=LangchainLLMWrapper(ChatOpenAI(model=os.environ["JUDGE_MODEL"]))
    for mode in ("routed","naive"):
        samples=[]
        with tracing_context(enabled=False):
            for row in dataset():
                if row["source"] is None: continue
                d=graph.invoke({"question":row["question"]})
                if mode=="routed":
                    contexts=[s["text"] for s in d["sources"]]
                    answer=d["answer"]
                else:
                    docs=[x[1] for x in rank(row["question"])[:3]]
                    contexts=[x.page_content for x in docs]
                    answer=contexts[0]
                samples.append(SingleTurnSample(user_input=row["question"],response=answer,retrieved_contexts=contexts,reference=row["reference"]))
        print(mode,evaluate(EvaluationDataset(samples=samples),metrics=[Faithfulness(),LLMContextPrecisionWithReference()],llm=judge))
if __name__=="__main__": main()
