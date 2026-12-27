import base64,json,threading,unittest
from urllib.request import urlopen,Request
from urllib.error import HTTPError
from http.server import ThreadingHTTPServer
import app
class WebTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server=ThreadingHTTPServer(("127.0.0.1",0),app.Handler)
        cls.worker=threading.Thread(target=cls.server.serve_forever,daemon=True); cls.worker.start()
        cls.url=f"http://127.0.0.1:{cls.server.server_port}"
    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown();cls.server.server_close();cls.worker.join()
    def post(self,path,payload):
        return json.load(urlopen(Request(self.url+path,data=json.dumps(payload).encode(),headers={"Content-Type":"application/json"}),timeout=5))
    def test_home(self):
        self.assertIn(b"NoteLens",urlopen(self.url).read())
    def test_status(self):
        self.assertEqual(len(json.load(urlopen(self.url+"/api/status"))["documents"]),6)
    def test_ask(self):
        self.assertIn("every row",self.post("/api/ask",{"question":"What does LEFT JOIN preserve?"})["answer"])
    def test_unsupported(self):
        with self.assertRaises(HTTPError): self.post("/api/upload",{"name":"test.exe","base64":"aGk="})
    def test_upload_and_reset(self):
        self.post("/api/upload",{"name":"test.txt","base64":base64.b64encode(b"The fictional project codename is Blue Lantern.").decode()})
        try:
            self.assertIn("Blue Lantern",self.post("/api/ask",{"question":"What is the fictional project codename?"})["answer"])
        finally: self.post("/api/reset",{})
    def test_cross_origin(self):
        with self.assertRaises(HTTPError) as e:
            urlopen(Request(self.url+"/api/reset",data=b"{}",headers={"Origin":"http://example.invalid","Content-Type":"application/json"}))
        self.assertEqual(e.exception.code,403)
if __name__=="__main__": unittest.main()
