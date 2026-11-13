"""Exercise a running loopback demo via HTTP, including invalid uploads."""
import json
import urllib.request
import urllib.error
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]


def request(path,data=None):
    with urllib.request.urlopen('http://127.0.0.1:7860'+path,data=data,timeout=90) as response:
        return response.read()


def main():
    status=json.loads(request('/api/health'))
    if status['status']!='ready':raise ValueError('Demo not ready')
    page=request('/').decode()
    if 'Heatmap' not in page or 'Phân tích ảnh' not in page:raise ValueError('Demo page missing controls')
    examples=json.loads(request('/api/examples'))
    checks=[]
    for item in examples:
        image=request('/api/example/'+item['id'])
        methods=['protonet','baseline','lora'] if item['id']=='cell-0' else ['protonet']
        for method in methods:
            result=json.loads(request(f'/api/analyze?mode={item["mode"]}&method={method}',image))
            if result['mode']!=item['mode'] or not result['cells']:raise ValueError('Missing demo inference output')
            if any(not r['heatmap'].startswith('data:image/png;base64,') for r in result['cells']):raise ValueError('Missing heatmap')
            checks.append({'example':item['id'],'method':method,'detected_cells':len(result['cells'])})
    failures=[]
    for path,body,code in [('/api/analyze',b'not an image',400),('/api/analyze',b'',413),('/api/analyze?mode=bad',request('/api/example/cell-0'),400)]:
        try:request(path,body);raise ValueError('Invalid request accepted')
        except urllib.error.HTTPError as error:
            if error.code!=code:raise
            failures.append(error.code)
    dest=ROOT/'runs/week21/demo_http.json'
    dest.write_text(json.dumps({'status':'passed','inferences':checks,'invalid_request_codes':failures,'bind':'127.0.0.1:7860'},indent=2))
    print('Demo HTTP checks passed')


if __name__=='__main__':main()
