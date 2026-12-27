import unittest
from pathlib import Path
from rag.engine import NotesIndex, read_document, make_chunks
ROOT=Path(__file__).resolve().parents[1]
class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.idx=NotesIndex.from_directory(ROOT/"notes")
    def test_six_docs(self): self.assertEqual(len({c.source for c in self.idx.chunks}),6)
    def test_pdf_pages(self):
        chunks=read_document("ml_study_notes.pdf",(ROOT/"notes/ml_study_notes.pdf").read_bytes())
        self.assertEqual({c.page for c in chunks},{1,2})
    def test_txt(self): self.assertEqual(read_document("test.txt",b"A short sentence about study notes.")[0].source,"test.txt")
    def test_bad_file(self):
        with self.assertRaises(ValueError): read_document("wrong.exe",b"test")
    def test_empty_file(self):
        with self.assertRaises(ValueError): read_document("test.txt",b"")
    def test_large_chunk(self):
        chunks=make_chunks(" ".join(["word"]*400),"test.txt",None)
        self.assertTrue(all(len(c.text.split())<=120 for c in chunks))
    def test_query(self):
        result=self.idx.answer("What does LEFT JOIN preserve?")
        self.assertFalse(result["abstained"]);self.assertIn("every row",result["answer"]); self.assertIn("sql_study_notes.txt",result["citations"][0])
    def test_unknown(self): self.assertTrue(self.idx.answer("Who invented the telephone?")["abstained"])
    def test_generator_fallback(self):
        class Broken:
            def generate(self,*a): raise RuntimeError("not available")
        self.assertEqual(self.idx.answer("What does LEFT JOIN preserve?",generator=Broken())["mode"],"extractive-fallback")
    def test_generator_draft(self):
        class Mock:
            def generate(self,q,evidence): return "Generated draft"
        res=self.idx.answer("What does LEFT JOIN preserve?",generator=Mock())
        self.assertEqual(res["mode"],"generated-unverified");self.assertTrue(res["citations"])
if __name__=="__main__": unittest.main()
