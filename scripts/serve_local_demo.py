"""Local GPU prototype: python scripts/serve_local_demo.py, then open http://127.0.0.1:7860"""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import sys
import threading
from urllib.parse import parse_qs, urlparse

os.environ.setdefault('HF_HUB_OFFLINE', '1')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from PIL import Image
from bloodcells.data import read_manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=7860)
    port = parser.parse_args().port
    from bloodcells.local_demo import LocalEngine
    engine, lock = LocalEngine(), threading.Lock()
    validation = read_manifest('data/splits/cnmc_val.csv')
    examples = {f'cell-{label}': {**next(r for r in validation if r['label'] == str(label)),
                                  'name': f'C-NMC validation, nhãn gốc {label}', 'mode': 'cell'} for label in [0, 1]}
    examples['smear'] = {**read_manifest('data/splits/bccd_val.csv')[0], 'name': 'BCCD validation', 'mode': 'smear'}
    page = (ROOT / 'demo/index.html').read_text(encoding='utf-8')
    page = page.replace('Mô hình · 20 ảnh mỗi lớp', 'Mô hình · học trên đủ tập train')
    page = page.replace('<option value="lora">', '<option value="lora" selected>')
    page = page.replace("score.textContent='Điểm bất thường: '+(100*c.score_abnormal_uncalibrated).toFixed(1)+'%';",
                        "score.textContent='Xác suất bất thường: '+(100*c.score_abnormal).toFixed(1)+'% · độ tin cậy '"
                        "+(100*c.confidence).toFixed(1)+'%'+(c.cell_size_in_training_range?'':' · kích thước ngoài phạm vi lúc huấn luyện');")
    page = page.replace("'Heatmap Input × Gradient'", "'Integrated Gradients, mốc nền đen'")
    page = page.replace('Điểm mô hình chưa được hiệu chuẩn.', 'Độ tin cậy được đo trên dữ liệu C-NMC, không áp dụng cho nguồn ảnh khác.')
    if 'c.score_abnormal)' not in page:
        raise RuntimeError('Demo page changed; update the score text replacement')

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, body, kind='application/json'):
            if kind == 'application/json':
                body = json.dumps(body, ensure_ascii=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urlparse(self.path).path
            name = path.rsplit('/', 1)[-1]
            if path == '/':
                self.reply(200, page.encode('utf-8'), 'text/html; charset=utf-8')
            elif path == '/api/health':
                self.reply(200, {'status': 'ready'})
            elif path == '/api/examples':
                self.reply(200, [{'id': key, 'name': r['name'], 'mode': r['mode']} for key, r in examples.items()])
            elif path.startswith('/api/example/') and name in examples:
                buffer = io.BytesIO()
                with Image.open(ROOT / examples[name]['path']) as image:
                    image.convert('RGB').save(buffer, format='PNG')
                self.reply(200, buffer.getvalue(), 'image/png')
            else:
                self.reply(404, {'error': 'Không tìm thấy nội dung.'})

        def do_POST(self):
            parsed = urlparse(self.path)
            if parsed.path != '/api/analyze':
                return self.reply(404, {'error': 'Không tìm thấy API.'})
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 12*1024*1024:
                    return self.reply(413, {'error': 'Giới hạn ảnh tải lên là 12 MB.'})
                with Image.open(io.BytesIO(self.rfile.read(size))) as image:
                    if image.width*image.height > 16_000_000:
                        raise ValueError('Image too large')
                    image.load()
                    image = image.copy()
                query = parse_qs(parsed.query)
                with lock:
                    result = engine.analyze(image, query.get('mode', ['cell'])[0], query.get('method', ['lora'])[0])
                self.reply(200, result)
            except (ValueError, OSError, Image.DecompressionBombError):
                self.reply(400, {'error': 'Ảnh không hợp lệ hoặc không tìm thấy tế bào nhuộm màu.'})
            except Exception as error:
                print(type(error).__name__, error, flush=True)
                self.reply(500, {'error': 'Không xử lý được ảnh.'})

    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    print(f'Ready: http://127.0.0.1:{port}', flush=True)
    server.serve_forever()


if __name__ == '__main__':
    main()
