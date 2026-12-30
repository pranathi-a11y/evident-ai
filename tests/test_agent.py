import base64
import io
import json
from pathlib import Path
import unittest

from pypdf import PdfWriter
from pypdf.generic import DictionaryObject, NameObject, DecodedStreamObject

from api.ask import run
from research import answer

DOCS = json.loads(Path("samples/demo.json").read_text(encoding="utf8"))
CASES = [
    ("How many solar panels did North campus install?", "48", [0]),
    ("Compare North and South first quarter output", "5,200 kWh", [0, 1]),
    ("What caused the North outage?", "faulty inverter", [0]),
    ("Who is the South site manager?", "Asha Rao", [1]),
    ("Who was the independent auditor?", "Greenline Labs", [2]),
    ("What is the sampling interval?", "15-minute", [2]),
    ("Why did the audit exclude weekend readings?", "incomplete sensor logs", [2]),
    ("When did South campus install solar panels?", "January 2025", [1]),
    ("What was the project budget?", "not contain", []),
    ("What is the North campus battery capacity?", "not contain", []),
]


def example_pdf():
    writer = PdfWriter()
    writer.add_blank_page(400, 400)
    page = writer.add_blank_page(400, 400)
    font = DictionaryObject({NameObject("/" + k): NameObject("/" + v)
                             for k, v in dict(Type="Font", Subtype="Type1", BaseFont="Helvetica").items()})
    page["/Resources"][NameObject("/Font")] = DictionaryObject({NameObject("/F1"): font})
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 12 Tf 20 200 Td (The station is in Bengaluru.) Tj ET")
    page[NameObject("/Contents")] = writer._add_object(stream)
    output = io.BytesIO()
    writer.write(output)
    return base64.b64encode(output.getvalue()).decode()


class ResearchTests(unittest.TestCase):
    def test_examples(self):
        for q, expected, ids in CASES:
            with self.subTest(question=q):
                result = run(dict(question=q, docs=DOCS))
                self.assertIn(expected, result["answer"])
                refs = result["citations"]
                self.assertEqual([r["source"] for r in refs], [DOCS[i]["name"] for i in ids])
                for n, (r, i) in enumerate(zip(refs, ids), 1):
                    self.assertIn(f"[{n}]", result["answer"])
                    self.assertIn(r["quote"], DOCS[i]["text"])
                    self.assertTrue(r["highlight"])
                    self.assertIn(r["highlight"], r["quote"])

    def test_page_number(self):
        result = run(dict(question="Where is the station?", docs=[dict(name="a.pdf", pdf=example_pdf())]))
        self.assertEqual(result["citations"][0]["page"], 2)

    def test_invalid_inputs(self):
        for docs in [[], DOCS * 3, DOCS * 2, [dict(name="a", text=" ")], [dict(name="a", pdf="!bad")]]:
            with self.assertRaises(ValueError):
                run(dict(question="Where?", docs=docs))

    def test_no_cross_site_leak(self):
        self.assertFalse(answer("What caused the South outage?", DOCS)["citations"])

    def test_decimal(self):
        docs = [dict(name=str(i), text=f"Output was {i}.5 kWh.") for i in range(2)]
        self.assertNotIn("difference", answer("Compare output", docs)["answer"])


if __name__ == "__main__":
    print(json.dumps([dict(question=q, **answer(q, DOCS)) for q, _, _ in CASES],
                     ensure_ascii=False, indent=2))
