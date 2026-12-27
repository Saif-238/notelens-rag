"""Loopback-only study app, one local user, no storage of uploaded notes."""
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
from pathlib import Path
import argparse,base64,json,threading
from rag.engine import NotesIndex,read_document
ROOT=Path(__file__).resolve().parent
lock=threading.RLock()
index=NotesIndex.from_directory(ROOT/"notes")
generator=None
class Handler(BaseHTTPRequestHandler):
    def log_message(self,fmt,*args): pass
    def respond(self,status,body,content="application/json"):
        raw=body.encode("utf-8") if isinstance(body,str) else body
        self.send_response(status); self.send_header("Content-Type",content); self.send_header("Content-Length",str(len(raw)))
        self.send_header("Cache-Control","no-store"); self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("Content-Security-Policy","default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; frame-ancestors 'none'")
        self.end_headers(); self.wfile.write(raw)
    def js(self,status,data): self.respond(status,json.dumps(data))
    def do_GET(self):
        if self.path=="/": self.respond(200,(ROOT/"web"/"index.html").read_bytes(),"text/html; charset=utf-8")
        elif self.path=="/api/status":
            with lock: self.js(200,{"documents":sorted({c.source for c in index.chunks}),"chunks":len(index.chunks),"mode":"local LLM" if generator else "extractive"})
        else: self.js(404,{"error":"Not found"})
    def do_POST(self):
        global index
        # No CORS access; decline cross-origin browser submissions.
        origin=self.headers.get("Origin")
        if origin and origin not in {f"http://127.0.0.1:{self.server.server_port}",f"http://localhost:{self.server.server_port}"}:
            self.js(403,{"error":"Local origin only"}); return
        try:
            size=int(self.headers.get("Content-Length","0"))
            if not 0<size<=15*1024*1024: raise ValueError("Invalid request size.")
            data=json.loads(self.rfile.read(size))
            with lock:
                if self.path=="/api/ask":
                    q=str(data.get("question","")).strip()
                    if not q or len(q)>1000: raise ValueError("Enter a question of 1–1000 characters.")
                    self.js(200,index.answer(q,generator=generator))
                elif self.path=="/api/upload":
                    name=str(data["name"])
                    if len(name)>200 or "/" in name or "\\" in name: raise ValueError("Invalid file name.")
                    chunks=read_document(name,base64.b64decode(data["base64"],validate=True))
                    # Replacements avoid duplicate source names. New index only if successful.
                    index=NotesIndex([c for c in index.chunks if c.source!=name]+chunks)
                    self.js(200,{"added":name,"chunks":len(index.chunks)})
                elif self.path=="/api/reset":
                    index=NotesIndex.from_directory(ROOT/"notes"); self.js(200,{"reset":True})
                else: self.js(404,{"error":"Not found"})
        except (ValueError,KeyError,TypeError,UnicodeError) as e: self.js(400,{"error":str(e)})
        except Exception: self.js(400,{"error":"Could not process this document or request."})
def main():
    global generator
    p=argparse.ArgumentParser(description="Local personal notes web app")
    p.add_argument("--port",type=int,default=8765); p.add_argument("--llm",action="store_true")
    p.add_argument("--model",default="HuggingFaceTB/SmolLM2-135M-Instruct")
    args=p.parse_args()
    if args.llm:
        from rag.generation import LocalGenerator
        generator=LocalGenerator(args.model)
    print(f"Open http://127.0.0.1:{args.port} (Ctrl+C to stop)",flush=True)
    ThreadingHTTPServer(("127.0.0.1",args.port),Handler).serve_forever()
if __name__=="__main__": main()
