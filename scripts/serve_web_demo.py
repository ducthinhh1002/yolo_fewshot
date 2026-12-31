"""English web demo on the local GPU: python scripts/serve_web_demo.py, then open http://127.0.0.1:7870

Same models as serve_local_demo.py (LoRA, ProtoNet and cosine baseline trained in runs/local_crosssource,
YOLO11n for white-cell detection). Only the page (web/index.html) and the messages differ.
"""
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
from PIL import Image, ImageOps
from bloodcells.data import read_manifest

CELL_WARNING = ('Research prototype, not a diagnostic tool. On patients it has never seen, LoRA states 78% confidence '
                'on average but is right only 70% of the time, because it relies partly on cell size.')
SMEAR_WARNING = ('Integration demo only. Disease classification on whole smears has not been validated: '
                 'magnification differs from C-NMC and no public smear has a disease label per cell.')
MAX_UPLOAD = 12*1024*1024
PAGE = ROOT / 'web/index.html'  # read on every request, so page edits need no restart


def pick_examples():
    def first(manifest, **match):
        return next(r for r in read_manifest(manifest) if all(r[k] == v for k, v in match.items()))
    return {
        'cnmc-normal': (first('data/splits/cnmc_val.csv', label='0'), 'C-NMC · normal B cell', 'cell', 'Normal'),
        'cnmc-all': (first('data/splits/cnmc_val.csv', label='1'), 'C-NMC · B-ALL blast', 'cell', 'Abnormal'),
        'aml-lyt': (first('data/splits/aml_external_test.csv', source_label='LYT'), 'AML set · lymphocyte', 'cell', 'Normal'),
        'aml-myo': (first('data/splits/aml_external_test.csv', source_label='MYO'), 'AML set · myeloblast', 'cell', 'Abnormal'),
        'bccd-smear': (read_manifest('data/splits/bccd_val.csv')[0], 'BCCD · blood smear', 'smear', 'White cells'),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=7870)
    port = parser.parse_args().port
    from bloodcells.demo import png_base64
    from bloodcells.local_demo import LocalEngine
    engine, lock = LocalEngine(), threading.Lock()
    examples = pick_examples()

    def example_png(key, thumbnail=False):
        buffer = io.BytesIO()
        with Image.open(ROOT / examples[key][0]['path']) as image:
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
                body = json.dumps(body).encode('utf-8')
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
                self.reply(200, PAGE.read_bytes(), 'text/html; charset=utf-8')
            elif path == '/api/health':
                self.reply(200, {'status': 'ready', 'device': 'cuda'})
            elif path == '/api/examples':
                self.reply(200, [{'id': key, 'name': name_, 'mode': mode, 'truth': truth}
                                 for key, (_, name_, mode, truth) in examples.items()])
            elif path.startswith('/api/example/') and name in examples:
                self.reply(200, example_png(name), 'image/png')
            elif path.startswith('/api/thumb/') and name in examples:
                self.reply(200, example_png(name, thumbnail=True), 'image/png')
            else:
                self.reply(404, {'error': 'Not found.'})

        def do_POST(self):
            parsed = urlparse(self.path)
            if parsed.path != '/api/analyze':
                return self.reply(404, {'error': 'Unknown endpoint.'})
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= MAX_UPLOAD:
                    return self.reply(413, {'error': 'Images up to 12 MB are accepted.'})
                with Image.open(io.BytesIO(self.rfile.read(size))) as image:
                    if image.width*image.height > 16_000_000:
                        raise ValueError('Image too large')
                    image.load()
                    image = image.copy()
                query = parse_qs(parsed.query)
                mode, method = query.get('mode', ['cell'])[0], query.get('method', ['lora'])[0]
                with lock:
                    result = engine.analyze(image, mode, method)
                    if mode == 'cell':
                        # The isolated, colour-normalised cell is what the classifier actually sees.
                        upright = ImageOps.exif_transpose(image).convert('RGB')
                        result['cells'][0]['model_input'] = png_base64(engine.prepare(upright))
                result['warning'] = CELL_WARNING if mode == 'cell' else SMEAR_WARNING
                for cell in result['cells']:
                    cell.pop('label_vi', None)
                    cell['label_name'] = 'Abnormal' if cell['label'] else 'Normal'
                self.reply(200, result)
            except (ValueError, OSError, Image.DecompressionBombError):
                self.reply(400, {'error': 'Invalid image, or no stained cell was found.'})
            except Exception as error:
                print(type(error).__name__, error, flush=True)
                self.reply(500, {'error': 'The image could not be processed.'})

    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    print(f'Ready: http://127.0.0.1:{port}', flush=True)
    server.serve_forever()


if __name__ == '__main__':
    main()
