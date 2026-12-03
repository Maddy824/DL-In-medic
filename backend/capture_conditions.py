"""Reproducible capture-condition sweep of the built-in fictional pattern."""

import base64
import io
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from augmentation import AugmentationRecipe, DermatologyAugmentor3D

SAMPLE = Path(__file__).resolve().parents[1] / 'frontend/src/utils/samplePattern.json'
YAW_ANGLES = [-40, -20, 0, 20, 40]
LIGHT_ANGLES = [-60, -30, 0, 30, 60]


def synthetic_sample():
    uri = json.loads(SAMPLE.read_text())
    with Image.open(io.BytesIO(base64.b64decode(uri.split(',', 1)[1]))) as img:
        return img.convert('RGB')


def png_uri(image):
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode('ascii')


def measurements(image):
    gray = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY)
    return {'mean_gray': round(float(gray.mean()), 3), 'gray_std': round(float(gray.std()), 3)}


def capture_map(classify=None):
    """Sweep two stages only, at the sample's native size; optionally report real model scores."""
    image = synthetic_sample()
    engine = DermatologyAugmentor3D()
    cells = []
    for light in LIGHT_ANGLES:
        for yaw in YAW_ANGLES:
            recipe = AugmentationRecipe(yaw=yaw, light_angle=light, elastic=False, color=False)
            result = engine.augment(image, recipe=recipe)
            cell = {'recipe': recipe.model_dump(), 'image': png_uri(result),
                    'measurements': measurements(result)}
            if classify is not None:
                cell['classifier'] = classify(result)
            cells.append(cell)
    return {'yaw_angles': YAW_ANGLES, 'light_angles': LIGHT_ANGLES, 'cells': cells,
            'original': png_uri(image), 'original_measurements': measurements(image),
            'model_loaded': classify is not None}
