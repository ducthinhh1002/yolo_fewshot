"""Vietnamese demo page served on this computer; the model runs on the model service (Hugging Face or the owner's machine).

    python scripts/serve_local_demo.py        then open http://127.0.0.1:7860

Same service as scripts/serve_web_demo.py (see there): no weights are loaded on this machine.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.serve_web_demo import arguments, serve


def page():
    text = (ROOT / 'demo/index.html').read_text(encoding='utf-8')
    text = text.replace('Mô hình · 20 ảnh mỗi lớp', 'Mô hình · học trên đủ tập train')
    text = text.replace('<option value="lora">', '<option value="lora" selected>')
    text = text.replace("score.textContent='Điểm bất thường: '+(100*c.score_abnormal_uncalibrated).toFixed(1)+'%';",
                        "score.textContent='Xác suất bất thường: '+(100*c.score_abnormal).toFixed(1)+'% · độ tin cậy '"
                        "+(100*c.confidence).toFixed(1)+'%'+(c.cell_size_in_training_range?'':' · kích thước ngoài phạm vi lúc huấn luyện');")
    text = text.replace("'Heatmap Input × Gradient'", "'Integrated Gradients, mốc nền đen'")
    text = text.replace('Điểm mô hình chưa được hiệu chuẩn.',
                        'Độ tin cậy được đo trên dữ liệu C-NMC, không áp dụng cho nguồn ảnh khác. Ảnh được gửi tới dịch vụ mô hình để phân tích.')
    if 'c.score_abnormal)' not in text:
        raise RuntimeError('Demo page changed; update the score text replacement')
    return text.encode('utf-8')


def main():
    port = arguments(7860).port
    page()  # fail early if the page no longer matches
    serve(page, port, 'vi')


if __name__ == '__main__':
    main()
