from __future__ import annotations
from dataclasses import dataclass, asdict
import io
import re
import math
from pathlib import Path
from typing import Iterable
import numpy as np
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS

SUPPORTED = {".pdf", ".txt", ".md"}
MAX_BYTES = 10 * 1024 * 1024
MAX_PAGES = 200
MAX_CHARS = 800_000
MAX_CHUNKS = 4000
MIN_SCORE = 0.10
MIN_COVERAGE = 0.42
ABSTAIN = "I could not find enough information in the indexed notes to answer that question."
STOP = set(ENGLISH_STOP_WORDS) | {"please", "tell", "explain", "define", "meaning", "notes", "according", "describe", "difference", "work", "works", "use", "used", "do", "does", "did", "how", "fix", "achieve", "should", "can", "measured", "distinguishes", "mean", "means"}

@dataclass(frozen=True)
class Chunk:
    source: str
    page: int | None
    section: int
    text: str

    @property
    def citation(self) -> str:
        return f"{self.source}, page {self.page}" if self.page is not None else f"{self.source}, section {self.section}"

def tokens(text: str) -> set[str]:
    def stem(w):
        # Minimal plural normalizer, designed for English study vocabulary.
        if len(w)>4 and w.endswith("ies"): return w[:-3]+"y"
        if len(w)>3 and w.endswith("s") and not w.endswith(("ss","us","is")): return w[:-1]
        return w
    return {stem(w.lower()) for w in re.findall(r"[A-Za-z][A-Za-z0-9-]+|\d+", text) if w.lower() not in STOP}

def make_chunks(text: str, source: str, page: int | None, limit: int = 120) -> list[Chunk]:
    paragraphs = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", text)]
    chunks = []
    for para in paragraphs:
        if not para: continue
        sentences = re.split(r"(?<=[.!?])\s+", para)
        current = []
        for sentence in sentences:
            if len(sentence.split()) > limit:
                if current:
                    chunks.append(Chunk(source,page,len(chunks)+1," ".join(current))); current=[]
                words=sentence.split()
                for start in range(0,len(words),limit-20):
                    chunks.append(Chunk(source,page,len(chunks)+1," ".join(words[start:start+limit])))
                    if start+limit>=len(words): break
                continue
            if sum(len(x.split()) for x in current)+len(sentence.split())>limit:
                chunks.append(Chunk(source,page,len(chunks)+1," ".join(current)))
                current=current[-1:] if current and len(current[-1].split())+len(sentence.split())<=limit else []
            current.append(sentence)
        if current: chunks.append(Chunk(source,page,len(chunks)+1," ".join(current)))
    return chunks

def read_document(filename: str, data: bytes) -> list[Chunk]:
    source=Path(filename).name; suffix=Path(source).suffix.lower()
    if suffix not in SUPPORTED: raise ValueError("Use PDF, TXT or MD files.")
    if len(data)>MAX_BYTES: raise ValueError("Maximum document size is 10 MB.")
    if suffix==".pdf":
        reader=PdfReader(io.BytesIO(data), strict=False)
        if reader.is_encrypted: raise ValueError("Encrypted PDF is not supported.")
        if len(reader.pages)>MAX_PAGES: raise ValueError("PDF exceeds 200 pages.")
        out=[]; total=0
        for i,page in enumerate(reader.pages,1):
            text=page.extract_text() or ""
            if "ILLUSTRATIVE STUDY NOTES / ORIGINAL DEMO CONTENT" in text:
                text=re.sub(r"(?m)^.*ILLUSTRATIVE STUDY NOTES / ORIGINAL DEMO CONTENT.*$","",text)
                text=re.sub(r"(?m)^Personal Notes RAG \| Fictional learning corpus.*$","",text)
                text=re.sub(r"(?m)^Page \d+\s*$","",text)
            total+=len(text)
            if total>MAX_CHARS: raise ValueError("Extracted document text exceeds limit.")
            out.extend(make_chunks(text,source,i))
    else:
        text=data.decode("utf-8-sig")
        if len(text)>MAX_CHARS: raise ValueError("Document text exceeds limit.")
        out=make_chunks(text,source,None)
    if not out: raise ValueError("No readable text. Scanned PDFs need OCR first.")
    return out

class NotesIndex:
    """Sparse word/character TF-IDF retrieval, fit only on documents."""
    def __init__(self,chunks: Iterable[Chunk]):
        self.chunks=list(chunks)
        if not self.chunks: raise ValueError("Add at least one readable document.")
        if len(self.chunks)>MAX_CHUNKS: raise ValueError("Corpus exceeds 4,000 chunks.")
        texts=[c.text for c in self.chunks]
        self.word=TfidfVectorizer(stop_words="english",ngram_range=(1,2),token_pattern=r"(?u)\b\w+\b",sublinear_tf=True)
        self.char=TfidfVectorizer(analyzer="char_wb",ngram_range=(3,5),sublinear_tf=True)
        self.word_matrix=self.word.fit_transform(texts)
        self.char_matrix=self.char.fit_transform(texts)
        self.termsets=[tokens(c.text) for c in self.chunks]
        self.idf={t:math.log((len(self.chunks)+1)/(1+sum(t in ts for ts in self.termsets)))+1
                  for t in set().union(*self.termsets)}
        self.oov_idf=math.log(len(self.chunks)+1)+1
    @classmethod
    def from_directory(cls,path):
        chunks=[]
        for file in sorted(Path(path).iterdir()):
            if file.is_file() and file.suffix.lower() in SUPPORTED and file.name.lower()!="readme.md":
                chunks.extend(read_document(file.name,file.read_bytes()))
        return cls(chunks)
    def search(self,question,k=3):
        if not question.strip() or not 1<=k<=20: raise ValueError("Provide a question and k from 1 to 20.")
        qwords=self.word.transform([question])
        qchars=self.char.transform([question])
        scores=.70*(self.word_matrix@qwords.T).toarray().ravel()+.30*(self.char_matrix@qchars.T).toarray().ravel()
        qterms=tokens(question)
        order=np.argsort(-scores,kind="stable")[:k]
        return [dict(chunk=asdict(self.chunks[int(i)]),citation=self.chunks[int(i)].citation,
                score=float(scores[int(i)]),matches=len(self.termsets[int(i)]&qterms)) for i in order]
    def answer(self,question,k=3,generator=None):
        results=self.search(question,k); qterms=tokens(question)
        def weight(ts): return sum(self.idf.get(t,self.oov_idf) for t in ts)
        total=weight(qterms)
        def coverage(text):
            return weight(qterms & tokens(text))/max(total,1e-9)
        supported=[r for r in results if r["score"]>=MIN_SCORE and r["matches"]>=1
                   and coverage(r["chunk"]["text"])>=MIN_COVERAGE]
        if not supported:
            return dict(answer=ABSTAIN,abstained=True,mode="abstain",citations=[],evidence=[],retrieved=results)
        ranked=[]
        for r in supported:
            for sentence in re.split(r"(?<=[.!?])\s+",r["chunk"]["text"]):
                common=qterms&tokens(sentence)
                if common and len(sentence.split())>=4:
                    ranked.append((coverage(sentence)+.45*len(common)/max(1,len(tokens(sentence)))**.5+r["score"]*.35,sentence,r))
        ranked.sort(key=lambda x:-x[0])
        if not ranked:
            return dict(answer=ABSTAIN,abstained=True,mode="abstain",citations=[],evidence=[],retrieved=results)
        chosen=[]; seen=set()
        for score,sentence,row in ranked:
            if sentence in seen or score<ranked[0][0]*.58: continue
            seen.add(sentence); chosen.append(dict(text=sentence,citation=row["citation"],score=row["score"]))
            if len(chosen)==3: break
        cite=list(dict.fromkeys(x["citation"] for x in chosen))
        extract="\n".join(f'{x["text"]} [{x["citation"]}]' for x in chosen)
        answer=extract; mode="extractive"
        if generator is not None:
            try:
                generated=generator.generate(question,chosen)
                if generated.strip(): answer=generated.strip(); mode="generated-unverified"
            except Exception: mode="extractive-fallback"
        return dict(answer=answer,mode=mode,abstained=False,citations=cite,evidence=chosen,retrieved=results)
