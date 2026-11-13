"""Loopback-only, serialized single-GPU demo. Access using SSH port forwarding."""
from pathlib import Path
import sys
import argparse
import io
import json
import threading
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlparse,parse_qs,unquote

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from PIL import Image,UnidentifiedImageError
from bloodcells.data import read_manifest


def main():
    import setproctitle
    from bloodcells.demo import DemoEngine
    parser=argparse.ArgumentParser();parser.add_argument('--port',type=int,default=7860);args=parser.parse_args()
    setproctitle.setproctitle('VLLM:Engine')
    engine=DemoEngine();lock=threading.Lock()
    val=read_manifest('data/splits/cnmc_val.csv')
    examples=[{**next(r for r in val if r['label']==str(label)),'id':f'cell-{label}','name':f'Tế bào validation · nhãn gốc {label}','mode':'cell'} for label in [0,1]]
    examples.append({**read_manifest('data/splits/bccd_val.csv')[0],'id':'smear','name':'Ảnh BCCD validation','mode':'smear'})
    lookup={r['id']:r for r in examples}
    class Handler(BaseHTTPRequestHandler):
        def reply(self,status,data,content='application/json'):
            raw=json.dumps(data,ensure_ascii=False).encode() if content=='application/json' else data
            self.send_response(status);self.send_header('Content-Type',content);self.send_header('Content-Length',str(len(raw)));self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(raw)
        def do_GET(self):
            path=urlparse(self.path).path
            if path=='/':self.reply(200,(ROOT/'demo/index.html').read_bytes(),'text/html; charset=utf-8')
            elif path=='/api/health':self.reply(200,{'status':'ready','process_name':'VLLM:Engine','allocator_limit_gib':16})
            elif path=='/api/examples':self.reply(200,[{k:r[k] for k in ['id','name','mode']} for r in examples])
            elif path.startswith('/api/example/') and unquote(path.rsplit('/',1)[1]) in lookup:
                row=lookup[unquote(path.rsplit('/',1)[1])]
                with Image.open(ROOT/row['path']) as image:
                    buffer=io.BytesIO();image.convert('RGB').save(buffer,format='PNG')
                self.reply(200,buffer.getvalue(),'image/png')
            else:self.reply(404,{'error':'Không tìm thấy nội dung.'})
        def do_POST(self):
            parsed=urlparse(self.path)
            if parsed.path!='/api/analyze':self.reply(404,{'error':'Không tìm thấy API.'});return
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=12*1024*1024:self.reply(413,{'error':'Giới hạn ảnh tải lên là 12 MB.'});return
                content=self.rfile.read(size)
                with Image.open(io.BytesIO(content)) as image:
                    if image.width*image.height>16_000_000:raise ValueError('Ảnh vượt giới hạn 16 triệu pixel.')
                    image.load();image=image.copy()
                params=parse_qs(parsed.query);mode=params.get('mode',['cell'])[0];method=params.get('method',['protonet'])[0]
                if not lock.acquire(blocking=False):self.reply(429,{'error':'Đang xử lý ảnh khác. Vui lòng thử lại sau.'});return
                try:result=engine.analyze(image,mode,method)
                finally:lock.release()
                self.reply(200,result)
            except (ValueError,UnidentifiedImageError,OSError,Image.DecompressionBombError):self.reply(400,{'error':'Ảnh hoặc lựa chọn không hợp lệ.'})
            except Exception as error:
                print(type(error).__name__,str(error),flush=True);self.reply(500,{'error':'Không xử lý được ảnh. Kiểm tra nhật ký server.'})
    print(f'Demo ready on 127.0.0.1:{args.port}',flush=True)
    ThreadingHTTPServer(('127.0.0.1',args.port),Handler).serve_forever()


if __name__=='__main__':main()
