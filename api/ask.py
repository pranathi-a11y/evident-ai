import base64
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from pypdf import PdfReader
from research import answer


def parse(doc):
    name = doc["name"]
    if not isinstance(name, str) or not 0 < len(name) <= 180:
        raise ValueError("Invalid file name.")
    if "pdf" in doc:
        try:
            pdf = PdfReader(io.BytesIO(base64.b64decode(doc["pdf"], validate=True)))
            if len(pdf.pages) > 40 or pdf.is_encrypted:
                raise ValueError()
            pages = [page.extract_text() for page in pdf.pages]
        except Exception:
            raise ValueError("Use an unlocked, readable PDF of up to 40 pages.") from None
    else:
        pages = [doc["text"]]
    if not all(isinstance(p, str) for p in pages) or not any(p.strip() for p in pages):
        raise ValueError("No text found. Scans require OCR first.")
    return {"name": name, "pages": pages}


def run(payload):
    question = payload["question"].strip()
    if not 1 <= len(question) <= 300 or not 1 <= len(payload["docs"]) <= 8:
        raise ValueError("Enter a question up to 300 characters and select 1–8 sources.")
    docs = [parse(d) for d in payload["docs"]]
    if len({d["name"] for d in docs}) != len(docs):
        raise ValueError("Use distinct file names.")
    if sum(len(p) for d in docs for p in d["pages"]) > 160000:
        raise ValueError("Use fewer than 160,000 characters of text.")
    return answer(question, docs)


class handler(BaseHTTPRequestHandler):
    def send(self, status, data, mime="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/samples/demo.json"):
            name = "index.html" if self.path == "/" else "samples/demo.json"
            self.send(200, Path(name).read_bytes(), "text/html" if name.endswith("html") else "application/json")
        else:
            self.send_error(404)

    def do_POST(self):
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 4000000:
                raise ValueError("Use less than 3 MB of files.")
            result = run(json.loads(self.rfile.read(size)))
            self.send(200, json.dumps(result).encode())
        except (KeyError, TypeError, AttributeError, ValueError) as exc:
            reason = str(exc) if isinstance(exc, ValueError) else "Invalid request."
            self.send(400, json.dumps({"error": reason}).encode())
        except Exception:
            self.send(503, b'{"error":"Reader unavailable. Retry or check model download access."}')


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", 8000), handler).serve_forever()
