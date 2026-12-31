"""Prototype inference on the checkpoints trained locally by run_local_crosssource.py."""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
import torch
from torch import nn
from torch.nn import functional as F

from bloodcells.adaptation import EpisodicProjection, proto_logits
from bloodcells.data import read_manifest, classification_tensor
from bloodcells.demo import png_base64
from bloodcells.segment import isolate_cell
from bloodcells.stain import normalize_reinhard
from scripts.run_full_classification import install_lora, class_centers

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/local_crosssource'
CELL_WARNING = ('Nguyên mẫu nghiên cứu, không dùng để chẩn đoán. Trên bệnh nhân mới (C-NMC preliminary test), '
                'LoRA báo độ tin cậy trung bình 78% nhưng chỉ đúng 70%: mô hình phụ thuộc nhiều vào kích thước tế bào.')
SMEAR_WARNING = ('Chỉ minh họa tích hợp. Phân loại bệnh trên ảnh nhiều tế bào chưa được kiểm chứng: '
                 'tỷ lệ phóng đại khác C-NMC và không có nhãn bệnh cho từng tế bào.')
IG_STEPS = 16


class LocalEngine:
    def __init__(self, arm='reinhard_aug', seed=20261115):
        from transformers import AutoModel, AutoImageProcessor
        from ultralytics import YOLO
        config = json.loads((ROOT / 'configs/full_classification.json').read_text(encoding='utf-8'))
        kwargs = {'revision': config['revision'], 'local_files_only': True}
        self.processor = AutoImageProcessor.from_pretrained(config['model'], **kwargs)

        def backbone():
            return AutoModel.from_pretrained(config['model'], attn_implementation='sdpa', **kwargs).cuda().eval().requires_grad_(False)

        self.plain, self.adapted = backbone(), backbone()
        self.reference = json.loads((RUN / 'reference.json').read_text(encoding='utf-8'))
        calibration = json.loads((RUN / 'demo_calibration.json').read_text(encoding='utf-8'))
        # LoRA/ProtoNet: raw scores are better calibrated on held-out patients than any temperature
        # fitted on validation. The cosine baseline needs its temperature (raw scores sit near 0.5).
        self.temperature = {'lora': 1., 'protonet': 1., 'baseline': calibration['models']['baseline']['temperature']}
        self.area_range = calibration['training_cell_area']

        def checkpoint(method):
            return torch.load(RUN / 'models' / arm / str(seed) / method / 'best.pt', map_location='cuda', weights_only=True)

        state = checkpoint('lora')
        blocks, _ = install_lora(self.adapted, config)
        with torch.no_grad():
            for name, parameter in blocks.named_parameters():
                if name in state['adapters']:
                    parameter.copy_(state['adapters'][name])
        first = len(self.adapted.encoder.layer) - len(blocks)
        for offset, block in enumerate(blocks):
            self.adapted.encoder.layer[first + offset] = block
        self.adapted.eval().requires_grad_(False)
        self.head = nn.Linear(384, 2).cuda().requires_grad_(False)
        self.head.load_state_dict(state['head'])

        self.projection = EpisodicProjection(hidden=config['projection_hidden']).cuda().eval().requires_grad_(False)
        self.projection.load_state_dict(checkpoint('protonet')['projection'])
        views = torch.from_numpy(np.load(RUN / 'cache/reinhard/train_features.npy')).cuda()
        self.train = views[:, 0]
        self.labels = torch.tensor([int(r['label']) for r in read_manifest('data/splits/cnmc_train.csv')], device='cuda')
        self.centres = class_centers(F.normalize(views.mean(1), dim=-1), self.labels)
        self.detector = YOLO(str(ROOT / 'models/improve23_full_best.pt'))
        self.black = classification_tensor(Image.new('RGB', (8, 8)), mean=self.processor.image_mean,
                                           std=self.processor.image_std)[None].cuda()

    def logits(self, x, method):
        model = self.adapted if method == 'lora' else self.plain
        feature = F.normalize(model(pixel_values=x).last_hidden_state[:, 0].float(), dim=-1)
        if method == 'lora':
            return self.head(feature)
        if method == 'protonet':
            return proto_logits(self.projection(self.train), self.labels, self.projection(feature), scale=10)
        return 10 * feature @ self.centres.T

    def prepare(self, image):
        pixels = np.asarray(image).max(-1)
        border = np.concatenate([pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]])
        prepared = image
        if np.median(border) > 15:  # bright field: the stain mask needs a black background
            prepared, found = isolate_cell(image)
            if not found:
                raise ValueError('No stained cell found')
        return normalize_reinhard(prepared, self.reference)

    def heatmap(self, x, method, label, image):
        """Integrated Gradients from an all-black image: background pixels get exactly zero."""
        baseline = self.black.expand_as(x)
        alphas = (torch.arange(IG_STEPS, device='cuda') + .5).view(-1, 1, 1, 1) / IG_STEPS
        path = (baseline + alphas * (x - baseline)).requires_grad_(True)
        with torch.enable_grad():
            gradient = torch.autograd.grad(self.logits(path, method)[:, label].sum(), path)[0]
        heat = ((x - baseline) * gradient.mean(0, keepdim=True)).sum(1)[0].abs().detach().cpu().numpy()
        thumb = ImageOps.contain(image, (224, 224), Image.Resampling.BICUBIC)
        left, top = (224-thumb.width)//2, (224-thumb.height)//2
        heat = heat[top:top+thumb.height, left:left+thumb.width]
        heat = np.clip(heat / max(float(np.quantile(heat, .995)), 1e-12), 0, 1)
        heat = np.asarray(Image.fromarray((heat*255).astype('uint8')).resize(image.size, Image.Resampling.BILINEAR))/255
        from matplotlib import colormaps
        alpha = .65*heat[..., None]
        overlay = (1-alpha)*np.asarray(image)/255 + alpha*colormaps['inferno'](heat)[..., :3]
        return png_base64(Image.fromarray((overlay.clip(0, 1)*255).astype('uint8'))), heat

    def classify(self, image, method='lora', explain=True):
        if method not in ['lora', 'protonet', 'baseline']:
            raise ValueError('Unknown method')
        image = image.convert('RGB')
        prepared = self.prepare(image)
        area = float((np.asarray(prepared).max(-1) > 15).mean())
        x = classification_tensor(prepared, mean=self.processor.image_mean, std=self.processor.image_std)[None].cuda()
        with torch.inference_mode():
            logits = self.logits(x, method)[0].float()
        raw = float(logits.softmax(-1)[1])
        probability = float((logits / self.temperature[method]).softmax(-1)[1])
        label = int(logits[1] >= logits[0])  # temperature never changes the decision
        result = {'label': label, 'label_vi': 'Bất thường' if label else 'Bình thường', 'method': method,
                  'score_abnormal': probability, 'confidence': max(probability, 1-probability),
                  'score_abnormal_uncalibrated': raw, 'temperature': self.temperature[method],
                  'cell_area_fraction': area,
                  'cell_size_in_training_range': self.area_range['p01'] <= area <= self.area_range['p99']}
        if explain:
            result['heatmap'], heat = self.heatmap(x, method, label, prepared)
            inside = np.asarray(prepared).max(-1) > 15
            result['explanation'] = {'method': 'integrated_gradients_black_baseline', 'steps': IG_STEPS,
                                     'share_inside_cell': float(heat[inside].sum() / max(heat.sum(), 1e-12))}
        return result

    def analyze(self, image, mode, method):
        if mode not in ['cell', 'smear']:
            raise ValueError('Unknown mode')
        image = ImageOps.exif_transpose(image).convert('RGB')
        if max(image.size) > 1600:
            image.thumbnail((1600, 1600))
        if mode == 'cell':
            return {'mode': mode, 'original': png_base64(image), 'cells': [self.classify(image, method)], 'warning': CELL_WARNING}
        found = self.detector.predict(image, conf=.25, max_det=10, imgsz=640, device=0, verbose=False)[0].boxes
        annotated, cells = image.copy(), []
        draw = ImageDraw.Draw(annotated)
        for number, (box, score) in enumerate(zip(found.xyxy.cpu().tolist(), found.conf.cpu().tolist()), 1):
            x1, y1, x2, y2 = map(round, box)
            if x2 <= x1 or y2 <= y1:
                continue
            # Same 1.9x context window the segmentation was validated with.
            side = int(1.9*max(x2-x1, y2-y1))
            left, top = max(0, (x1+x2-side)//2), max(0, (y1+y2-side)//2)
            result = self.classify(image.crop((left, top, min(image.width, left+side), min(image.height, top+side))), method)
            result.update(box_xyxy=[x1, y1, x2, y2], wbc_confidence=score)
            cells.append(result)
            draw.rectangle((x1, y1, x2, y2), outline='#22d3ee', width=3)
            draw.text((x1+3, y1+3), f'WBC {number}', fill='black')
        return {'mode': mode, 'original': png_base64(annotated), 'cells': cells, 'warning': SMEAR_WARNING}
