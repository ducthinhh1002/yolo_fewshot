"""Foreground-aware Reinhard color transfer in CIELAB and support-only color views."""
import hashlib

import cv2
import numpy as np
from PIL import Image, ImageEnhance


def foreground_statistics(image, threshold=15):
    rgb = np.asarray(image.convert('RGB'), dtype=np.uint8)
    mask = rgb.max(axis=-1) > threshold
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    if not mask.any():
        return rgb, lab, mask, None
    pixels = lab[mask].astype(np.float64)
    return rgb, lab, mask, (pixels.mean(axis=0), pixels.std(axis=0))


def normalize_reinhard(image, reference, threshold=15, epsilon=1e-3):
    rgb, lab, mask, stats = foreground_statistics(image, threshold)
    if stats is None:
        return Image.fromarray(rgb)
    mean, std = stats
    target_mean = np.asarray(reference['mean_lab'], dtype=np.float64)
    target_std = np.asarray(reference['std_lab'], dtype=np.float64)
    lab[mask] = (lab[mask] - mean) * target_std / np.maximum(std, epsilon) + target_mean
    lab[..., 0] = lab[..., 0].clip(0, 100)
    lab[..., 1:] = lab[..., 1:].clip(-127, 127)
    corrected = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).clip(0, 1)
    result = np.rint(corrected * 255).astype(np.uint8)
    result[~mask] = rgb[~mask]
    return Image.fromarray(result)


def color_views(image, sample_id, seed, count=4):
    """Original plus deterministic independent color views of the same image."""
    stable_seed = int.from_bytes(hashlib.sha256(f'{seed}:{sample_id}'.encode()).digest()[:8], 'little')
    rng = np.random.default_rng(stable_seed)
    original = image.convert('RGB')
    background = np.asarray(original).max(axis=-1) <= 15
    result = [original]
    for _ in range(count - 1):
        view = ImageEnhance.Brightness(original).enhance(float(rng.uniform(.85, 1.15)))
        view = ImageEnhance.Contrast(view).enhance(float(rng.uniform(.85, 1.15)))
        view = ImageEnhance.Color(view).enhance(float(rng.uniform(.8, 1.2)))
        hsv = cv2.cvtColor(np.asarray(view), cv2.COLOR_RGB2HSV)
        hsv[..., 0] = ((hsv[..., 0].astype(int) + int(rng.integers(-5, 6))) % 180).astype(np.uint8)
        pixels = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        pixels[background] = np.asarray(original)[background]
        result.append(Image.fromarray(pixels))
    return result
