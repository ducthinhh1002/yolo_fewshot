"""Hosted inference for the blood-cell screening prototype (Hugging Face Space, CPU).

The weights live in a private model repository. They are downloaded at start-up with the HF_TOKEN secret and are
never served: this process only answers the fixed routes below. The local demo pages
(scripts/serve_web_demo.py, scripts/serve_local_demo.py) forward their requests here.

    GET  /                      demo page
    GET  /api/health            {"status": "loading" | "ready" | "error"}
    GET  /api/examples          example images (public dataset samples)
    GET  /api/example/<id>      one example as PNG; /api/thumb/<id> for a small copy
    POST /api/analyze?mode=cell|smear&method=lora|protonet|baseline&lang=en|vi     body: image bytes

To run the same service on a machine that already has the weights (no download, optional GPU):
    set MODEL_REPO=  &  set WEIGHTS_DIR=.  &  set DEVICE=cuda  &  python space/app.py
Set THREADS to limit the CPU threads on a shared machine.
Set DEMO_KEY to require that key (header X-Demo-Key) on every /api/ call except /api/health.
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hmac
import io
import json
import os
from pathlib import Path
import sys
import threading
from urllib.parse import parse_qs, urlparse

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
CODE = ROOT if (ROOT / 'bloodcells').exists() else ROOT.parent  # Space: flat copy; repository: space/ sub-folder
sys.path.insert(0, str(CODE))
MODEL_REPO = os.environ.get('MODEL_REPO', 'peterparrker123/fewshot-blood-cell-screening')
WEIGHTS = Path(os.environ.get('WEIGHTS_DIR', '/tmp/weights'))
FILES = ['runs/local_crosssource/models/reinhard_aug/20261115/*/best.pt',
         'runs/local_crosssource/cache/reinhard/train_features.npy', 'runs/local_crosssource/cache/reinhard/train_labels.npy',
         'runs/local_crosssource/reference.json', 'runs/local_crosssource/demo_calibration.json', 'models/improve23_full_best.pt']
MAX_UPLOAD = 12*1024*1024
KEY = os.environ.get('DEMO_KEY', '')  # empty: open service


def load_examples():
    index = ROOT / 'examples/examples.json'
    if index.exists():  # Space: images copied by deploy.py
        return {key: {**item, 'path': ROOT / 'examples' / item['file']} for key, item in json.loads(index.read_text(encoding='utf-8')).items()}
    try:  # repository checkout with prepared data
        from deploy import examples
        return {key: {'path': CODE / row['path'], 'name_en': en, 'name_vi': vi, 'mode': mode, 'truth': truth}
                for key, (row, en, vi, mode, truth) in examples().items()}
    except Exception:
        return {}


EXAMPLES = load_examples()
TEXT = {
    'en': {'cell': 'Research prototype, not a diagnostic tool. On patients it has never seen, LoRA states 78% confidence '
                   'on average but is right only 70% of the time, because it relies partly on cell size.',
           'smear': 'Integration demo only. Disease classification on whole smears has not been validated: '
                    'magnification differs from C-NMC and no public smear has a disease label per cell.',
           'loading': 'The model is still loading. Try again in a minute.', 'failed': 'The model could not be loaded.',
           'size': 'Images up to 12 MB are accepted.', 'invalid': 'Invalid image, or no stained cell was found.',
           'internal': 'The image could not be processed.', 'missing': 'Not found.',
           'key': 'This model service needs a valid access key.'},
    'vi': {'loading': 'Mô hình đang được nạp. Hãy thử lại sau một phút.', 'failed': 'Không nạp được mô hình.',
           'size': 'Giới hạn ảnh tải lên là 12 MB.', 'invalid': 'Ảnh không hợp lệ hoặc không tìm thấy tế bào nhuộm màu.',
           'internal': 'Không xử lý được ảnh.', 'missing': 'Không tìm thấy nội dung.',
           'key': 'Dịch vụ mô hình yêu cầu khoá truy cập hợp lệ.'},
}
state = {'engine': None, 'status': 'loading'}
lock = threading.Lock()


def load():
    try:
        import torch
        from huggingface_hub import snapshot_download
        if MODEL_REPO:  # empty: the weights are already in WEIGHTS_DIR
            snapshot_download(MODEL_REPO, allow_patterns=FILES, local_dir=WEIGHTS, token=os.environ.get('HF_TOKEN'))
        torch.set_num_threads(int(os.environ.get('THREADS') or os.cpu_count() or 1))
        from bloodcells.local_demo import LocalEngine
        state['engine'] = LocalEngine(weights=WEIGHTS, device=os.environ.get('DEVICE', 'cpu'), offline=False)
        state['status'] = 'ready'
        print('model ready', flush=True)
    except Exception as error:  # the message may name the private repository: log it, do not return it
        state['status'] = 'error'
        print('load failed:', type(error).__name__, error, flush=True)


def example_png(key, thumbnail=False):
    buffer = io.BytesIO()
    with Image.open(EXAMPLES[key]['path']) as image:
        image = image.convert('RGB')
        if thumbnail:
            image.thumbnail((240, 240))
        image.save(buffer, format='PNG')
    return buffer.getvalue()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, status, body, kind='application/json'):
        if kind == 'application/json':
            body = json.dumps(body, ensure_ascii=False).encode('utf-8')
            kind = 'application/json; charset=utf-8'
        self.send_response(status)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()
        self.wfile.write(body)

    def allowed(self):
        return not KEY or hmac.compare_digest(self.headers.get('X-Demo-Key', '').encode(), KEY.encode())

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type, X-Demo-Key')
        self.end_headers()

    def do_GET(self):
        parsed = urlparse(self.path)
        path, name = parsed.path, parsed.path.rsplit('/', 1)[-1]
        lang = 'vi' if parse_qs(parsed.query).get('lang', ['en'])[0] == 'vi' else 'en'
        if path == '/':
            self.reply(200, (CODE / 'web/index.html').read_bytes(), 'text/html; charset=utf-8')
        elif path == '/api/health':
            self.reply(200, {'status': state['status'], 'host': 'Hugging Face' if os.environ.get('SPACE_ID') else "the owner's server"})
        elif path.startswith('/api/') and not self.allowed():
            self.reply(401, {'error': TEXT[lang]['key']})
        elif path == '/api/examples':
            self.reply(200, [{'id': key, 'name': item['name_' + lang], 'mode': item['mode'], 'truth': item['truth']}
                             for key, item in EXAMPLES.items()])
        elif path.startswith('/api/example/') and name in EXAMPLES:
            self.reply(200, example_png(name), 'image/png')
        elif path.startswith('/api/thumb/') and name in EXAMPLES:
            self.reply(200, example_png(name, thumbnail=True), 'image/png')
        else:
            self.reply(404, {'error': TEXT[lang]['missing']})

    def do_POST(self):
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        lang = 'vi' if query.get('lang', ['en'])[0] == 'vi' else 'en'
        text = TEXT[lang]
        if parsed.path != '/api/analyze':
            return self.reply(404, {'error': text['missing']})
        try:
            size = int(self.headers.get('Content-Length', '0'))
            if not 0 < size <= MAX_UPLOAD:
                return self.reply(413, {'error': text['size']})
            body = self.rfile.read(size)
            if not self.allowed():
                return self.reply(401, {'error': text['key']})
            engine = state['engine']
            if engine is None:
                return self.reply(503, {'error': text['loading' if state['status'] == 'loading' else 'failed']})
            with Image.open(io.BytesIO(body)) as image:
                if image.width*image.height > 16_000_000:
                    raise ValueError('Image too large')
                image.load()
                image = image.copy()
            mode, method = query.get('mode', ['cell'])[0], query.get('method', ['lora'])[0]
            with lock:  # one request at a time on the CPU
                result = engine.analyze(image, mode, method)
                if mode == 'cell':  # the isolated, colour-normalised cell is what the classifier sees
                    from bloodcells.local_demo import png_base64
                    result['cells'][0]['model_input'] = png_base64(engine.prepare(ImageOps.exif_transpose(image).convert('RGB')))
            for cell in result['cells']:
                cell['label_name'] = 'Abnormal' if cell['label'] else 'Normal'
            if lang == 'en':
                result['warning'] = text[mode]
                for cell in result['cells']:
                    cell.pop('label_vi', None)
            self.reply(200, result)
        except (ValueError, OSError, Image.DecompressionBombError):
            self.reply(400, {'error': text['invalid']})
        except Exception as error:
            print(type(error).__name__, error, flush=True)
            self.reply(500, {'error': text['internal']})


if __name__ == '__main__':
    threading.Thread(target=load, daemon=True).start()
    port = int(os.environ.get('PORT', '7860'))
    print(f'listening on {port}', flush=True)
    ThreadingHTTPServer(('0.0.0.0', port), Handler).serve_forever()
