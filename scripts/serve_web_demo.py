"""English demo page served on this computer; the model runs on a model service (Hugging Face or the owner's machine).

    python scripts/serve_web_demo.py          then open http://127.0.0.1:7870

No weights and no deep-learning packages are needed here: the page is local and every /api/* request (examples,
health, analysis) is forwarded to the model service, which holds the models. The service is the hosted Space or the
owner's own machine (space/app.py behind a tunnel):

    python scripts/serve_web_demo.py --model-url https://<address given by the owner> --key <access key>

(or the environment variables BLOOD_DEMO_SPACE and BLOOD_DEMO_KEY). Uploaded images are sent to that service.
"""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import urllib.error
import urllib.request
from urllib.parse import urlencode, parse_qsl, urlparse

ROOT = Path(__file__).resolve().parents[1]
SPACE = os.environ.get('BLOOD_DEMO_SPACE', 'https://peterparrker123-fewshot-blood-cell-screening.hf.space').rstrip('/')
KEY = os.environ.get('BLOOD_DEMO_KEY', '')
MAX_UPLOAD = 12*1024*1024
UNREACHABLE = {'en': 'The model on Hugging Face cannot be reached. It may be waking up: try again in a minute.',
               'vi': 'Chưa gọi được mô hình trên Hugging Face. Dịch vụ có thể đang khởi động: hãy thử lại sau một phút.'}


def forward(path, query, lang, data=None, content_type=None, timeout=300):
    """Send one request to the Space; return (status, content type, body)."""
    pairs = [(k, v) for k, v in parse_qsl(query) if k != 'lang'] + [('lang', lang)]
    headers = {'X-Demo-Key': KEY} if KEY else {}
    if data:
        headers['Content-Type'] = content_type or 'application/octet-stream'
    request = urllib.request.Request(f'{SPACE}{path}?{urlencode(pairs)}', data=data, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.headers.get('Content-Type', 'application/octet-stream'), response.read()
    except urllib.error.HTTPError as error:
        body, kind = error.read(), error.headers.get('Content-Type', '')
        if kind.startswith('application/json'):  # an answer of the model service (bad image, still loading, ...)
            return error.code, kind, body
        return 503, 'application/json; charset=utf-8', json.dumps({'error': UNREACHABLE[lang]}, ensure_ascii=False).encode('utf-8')
    except (urllib.error.URLError, TimeoutError, OSError):
        return 503, 'application/json; charset=utf-8', json.dumps({'error': UNREACHABLE[lang]}, ensure_ascii=False).encode('utf-8')


def serve(page, port, lang='en'):
    """Serve `page()` at / and forward /api/* to the Space."""
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, kind, body):
            self.send_response(status)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path == '/':
                self.reply(200, 'text/html; charset=utf-8', page())
            elif parsed.path.startswith('/api/'):
                self.reply(*forward(parsed.path, parsed.query, lang, timeout=60))
            else:
                self.reply(404, 'application/json', b'{"error": "Not found."}')

        def do_POST(self):
            parsed = urlparse(self.path)
            size = int(self.headers.get('Content-Length', '0'))
            if parsed.path != '/api/analyze' or not 0 < size <= MAX_UPLOAD:
                return self.reply(413 if size > MAX_UPLOAD else 404, 'application/json', b'{"error": "Images up to 12 MB are accepted."}')
            self.reply(*forward(parsed.path, parsed.query, lang, data=self.rfile.read(size), content_type=self.headers.get('Content-Type')))

    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    print(f'Ready: http://127.0.0.1:{port}  (model: {SPACE})', flush=True)
    server.serve_forever()


def arguments(port):
    """Shared command line of the two demo pages; sets the model service address and key."""
    global SPACE, KEY
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=port)
    parser.add_argument('--model-url', default=SPACE, help='address of the model service')
    parser.add_argument('--key', default=KEY, help='access key of the model service, if it needs one')
    parsed = parser.parse_args()
    SPACE, KEY = parsed.model_url.rstrip('/'), parsed.key
    return parsed


def main():
    serve(lambda: (ROOT / 'web/index.html').read_bytes(), arguments(7870).port, 'en')


if __name__ == '__main__':
    main()
