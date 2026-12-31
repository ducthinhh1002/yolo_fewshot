"""English demo page served on this computer; the model runs on the project's model service.

    python scripts/serve_web_demo.py          then the page opens at http://127.0.0.1:7870

Only Python 3.8+ is needed: no weights, no GPU and no packages. The page is local and every /api/* request (examples,
health, analysis) is forwarded to the model service (space/app.py), which holds the models; uploaded images are sent
to it. The address and access key of the service are set below; --model-url and --key (or the variables
BLOOD_DEMO_SPACE and BLOOD_DEMO_KEY) select another service.
"""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
import urllib.error
import urllib.request
from urllib.parse import urlencode, parse_qsl, urlparse
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
SPACE = os.environ.get('BLOOD_DEMO_SPACE', 'https://litellmlite-x2-h200.vts.io.vn').rstrip('/')
KEY = os.environ.get('BLOOD_DEMO_KEY', 'rP05-i97quqB8q8-o0-CWOQ3')
OPEN_BROWSER = True
MAX_UPLOAD = 12*1024*1024
UNREACHABLE = {'en': 'The model service cannot be reached. Check the network, or try again in a minute.',
               'vi': 'Chưa gọi được dịch vụ mô hình. Hãy kiểm tra mạng hoặc thử lại sau một phút.'}


def forward(path, query, lang, data=None, content_type=None, timeout=300):
    """Send one request to the model service; return (status, content type, body)."""
    pairs = [(k, v) for k, v in parse_qsl(query) if k != 'lang'] + [('lang', lang)]
    headers = {'User-Agent': 'blood-cell-demo/1.0'}  # Cloudflare rejects the default Python agent (error 1010)
    if KEY:
        headers['X-Demo-Key'] = KEY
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
    """Serve `page()` at / and forward /api/* to the model service."""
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
    print(f'Ready: http://127.0.0.1:{port}  (model: {SPACE})  Press Ctrl+C to stop.', flush=True)
    if OPEN_BROWSER:
        threading.Timer(0.5, webbrowser.open, [f'http://127.0.0.1:{port}']).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('Stopped.')


def arguments(port):
    """Shared command line of the two demo pages; sets the model service address and key."""
    global SPACE, KEY, OPEN_BROWSER
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=port)
    parser.add_argument('--model-url', default=SPACE, help='address of the model service')
    parser.add_argument('--key', default=KEY, help='access key of the model service')
    parser.add_argument('--no-browser', action='store_true', help='do not open the page automatically')
    parsed = parser.parse_args()
    SPACE, KEY, OPEN_BROWSER = parsed.model_url.rstrip('/'), parsed.key, not parsed.no_browser
    return parsed


def main():
    serve(lambda: (ROOT / 'web/index.html').read_bytes(), arguments(7870).port, 'en')


if __name__ == '__main__':
    main()
