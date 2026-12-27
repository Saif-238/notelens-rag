from pathlib import Path
import argparse
from rag.engine import NotesIndex
ROOT=Path(__file__).resolve().parent
def main():
    p=argparse.ArgumentParser(description="Ask your local study notes.")
    p.add_argument("--notes",type=Path,default=ROOT/"notes")
    p.add_argument("--question","-q",help="One question; otherwise interactive")
    p.add_argument("--llm",action="store_true",help="Enable optional local SmolLM2")
    p.add_argument("--model",default="HuggingFaceTB/SmolLM2-135M-Instruct")
    args=p.parse_args()
    index=NotesIndex.from_directory(args.notes)
    generator=None
    if args.llm:
        from rag.generation import LocalGenerator
        generator=LocalGenerator(args.model)
    print(f"Indexed {len(index.chunks)} passages from {len({c.source for c in index.chunks})} documents.")
    def ask(q):
        r=index.answer(q,generator=generator)
        print(f"\n[{r['mode']}]\n{r['answer']}")
        if r["citations"]: print("Evidence sources:", "; ".join(r["citations"]))
        if generator and r["mode"]=="generated-unverified":
            print("Verify the generated response against these exact excerpts:")
            for e in r["evidence"]: print(f" - {e['text']} [{e['citation']}]")
        print()
    if args.question: ask(args.question); return
    while True:
        try: q=input("Question (or q to quit): ").strip()
        except (EOFError,KeyboardInterrupt): break
        if q.lower() in {"q","quit","exit"}: break
        if q: ask(q)
if __name__=="__main__": main()
