"""Isolate the central leukocyte of a bright-field smear crop on a black background.

C-NMC ships segmented cells on black. bloodcells/stain.py relies on that: its foreground
mask is max(RGB) > 15, which covers the entire image on a bright smear. Run isolate_cell
before normalize_reinhard for any bright-field source (AML, BCCD, uploaded photos).

Developed on BCCD train and checked on BCCD val (box IoU of the mask). No AML labels or
AML scores were used to choose the method or its constants.
"""
import cv2
import numpy as np
from PIL import Image

CYTOPLASM_REACH = .8  # of the nucleus radius


def _disk(radius):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1, 2*radius+1))


def _otsu(values):
    return cv2.threshold(values.reshape(-1, 1), 0, 255, cv2.THRESH_OTSU)[0]


def cell_mask(image):
    """Boolean mask of the central stained cell, or None when nothing is stained."""
    rgb = np.asarray(image.convert('RGB'))
    # Nuclei are strongly blue-over-green; red cells and plasma are close to zero.
    score = np.clip(rgb[..., 2].astype(int) - rgb[..., 1], 0, 255).astype('uint8')
    score = cv2.GaussianBlur(score, (5, 5), 0)
    threshold = _otsu(score)
    count, components, stats, centres = cv2.connectedComponentsWithStats((score > threshold).astype('uint8'))
    if count < 2:
        return None
    height, width = score.shape
    distance = np.hypot(centres[1:, 0] - width/2, centres[1:, 1] - height/2) / min(height, width)
    main = 1 + np.argmax(stats[1:, 4] * np.exp(-(distance/.22)**2))
    radius = np.sqrt(stats[main, 4] / np.pi)
    nearby = cv2.dilate((components == main).astype('uint8'), _disk(max(2, int(.45*radius)))) > 0
    lobes = [main] + [j for j in np.unique(components[nearby]) if j
                      and stats[j, 4] >= .04*stats[main, 4]
                      and np.hypot(*(centres[j] - centres[main])) < 2.2*radius]
    nucleus = np.isin(components, lobes)
    radius = np.sqrt(nucleus.sum() / np.pi)
    hull = np.zeros(score.shape, 'uint8')
    points = np.column_stack(np.nonzero(nucleus))[:, ::-1].astype('int32')
    cv2.fillConvexPoly(hull, cv2.convexHull(points), 1)

    # Second threshold separates cytoplasm from plasma and red cells.
    secondary = _otsu(score[score <= threshold])
    reach = cv2.dilate(hull, _disk(max(1, int(CYTOPLASM_REACH*radius)))) > 0
    cell = (((score > secondary) & reach) | (hull > 0)).astype('uint8')
    cell = cv2.morphologyEx(cell, cv2.MORPH_OPEN, _disk(max(1, int(.15*radius))))  # trims attached red cells
    regions = cv2.connectedComponents(cell)[1]
    cell = np.isin(regions, [j for j in np.unique(regions[hull > 0]) if j]).astype('uint8')
    contours, _ = cv2.findContours(cell, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros(score.shape, 'uint8')
    cv2.drawContours(filled, contours, -1, 1, -1)
    return filled > 0


def isolate_cell(image):
    """Return (image on black, found). An unstained image is returned unchanged."""
    image = image.convert('RGB')
    mask = cell_mask(image)
    if mask is None:
        return image, False
    pixels = np.array(image)
    pixels[~mask] = 0
    return Image.fromarray(pixels), True


def crop_to_cell(image, margin=.1, threshold=15):
    """Square crop around a cell on black. Removes absolute cell size on purpose."""
    image = image.convert('RGB')
    ys, xs = np.nonzero(np.asarray(image).max(-1) > threshold)
    if not len(xs):
        return image
    side = round(max(np.ptp(xs)+1, np.ptp(ys)+1) * (1+2*margin))
    left = int((xs.min()+xs.max()+1-side)//2)
    top = int((ys.min()+ys.max()+1-side)//2)
    return image.crop((left, top, left+side, top+side))  # PIL pads with black
