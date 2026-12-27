"""Small held-out benchmark: retrieval metrics, phrase coverage and abstention."""
from pathlib import Path
import argparse,csv,json
from rag.engine import NotesIndex
ROOT=Path(__file__).resolve().parent
def evaluate(index,cases,generator=None):
    rows=[]
    for case in cases:
        response=index.answer(case["question"],generator=generator)
        relevant=lambda item: item["chunk"]["source"]==case["source"] and (case["page"] is None or item["chunk"]["page"]==case["page"])
        rank=next((i for i,r in enumerate(response["retrieved"],1) if relevant(r)),0) if case["source"] else 0
        correct=bool(not response["abstained"] and all(t.lower() in response["answer"].lower() for t in case["terms"]))
        rows.append({"question":case["question"],"source":case["source"] or "", "expected_page":case["page"],"first_relevant_rank":rank,
                     "recall_at_3":bool(rank),"phrase_coverage":correct if case["source"] else None,
                     "abstained":response["abstained"], "mode":response["mode"],"answer":response["answer"],"citations":"; ".join(response["citations"])})
    good=[x for x in rows if x["source"]]
    unknown=[x for x in rows if not x["source"]]
    n=len(good)
    metrics={"answerable_questions":n,"out_of_scope_questions":len(unknown),
             "recall_at_3":sum(x["recall_at_3"] for x in good)/n,
             "mean_reciprocal_rank":sum(1/x["first_relevant_rank"] if x["first_relevant_rank"] else 0 for x in good)/n,
             "answer_phrase_coverage":sum(x["phrase_coverage"] for x in good)/n,
             "answerable_response_rate":sum(not x["abstained"] for x in good)/n,
             "out_of_scope_abstention_rate":sum(x["abstained"] for x in unknown)/len(unknown)}
    return metrics,rows

def main():
    p=argparse.ArgumentParser(); p.add_argument("--llm",action="store_true");p.add_argument("--fresh",action="store_true"); p.add_argument("--model",default="HuggingFaceTB/SmolLM2-135M-Instruct");args=p.parse_args()
    idx=NotesIndex.from_directory(ROOT/"notes"); cases=json.loads((ROOT/("tests/fresh_questions.json" if args.fresh else "tests/heldout_questions.json")).read_text())
    gen=None
    if args.llm:
        from rag.generation import LocalGenerator
        gen=LocalGenerator(args.model)
    metrics,rows=evaluate(idx,cases,gen)
    tag=("fresh_" if args.fresh else "")+("llm" if gen else "extractive")
    (ROOT/"results"/f"{tag}_metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
    with (ROOT/"results"/f"{tag}_predictions.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    print(json.dumps(metrics,indent=2))
if __name__=="__main__": main()
