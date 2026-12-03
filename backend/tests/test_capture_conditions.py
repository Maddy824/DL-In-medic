import base64
import io
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError

import main
from augmentation import AugmentationRecipe, DermatologyAugmentor3D
from capture_conditions import capture_map, measurements, synthetic_sample


def test_recipe_replays_and_does_not_touch_random_state():
    image = synthetic_sample()
    recipe = AugmentationRecipe(yaw=30, light_angle=-40, deformation=100, hue=12)
    engine = DermatologyAugmentor3D()
    state = np.random.get_state()
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(lambda _: engine.augment(image, recipe=recipe), range(3)))
    assert all(np.array_equal(results[0], item) for item in results)
    assert not np.array_equal(results[0], image)
    after = np.random.get_state()
    assert state[0] == after[0] and np.array_equal(state[1], after[1]) and state[2:] == after[2:]


def test_disabled_stages_are_exact_passthrough():
    image = synthetic_sample()
    recipe = AugmentationRecipe(perspective=False, lighting=False, elastic=False, color=False)
    result, steps = DermatologyAugmentor3D().augment(image, return_steps=True, recipe=recipe)
    for stage in ('perspective', 'lighting', 'elastic', 'color'):
        assert np.array_equal(steps[stage], image)
    assert np.array_equal(result, image)


@pytest.mark.parametrize('kwargs', [{'yaw': 90}, {'light_angle': float('nan')}, {'deformation': -1},
                                    {'hue': 181}, {'seed': -1}, {'version': 2}, {'unknown': 3}])
def test_recipe_validation(kwargs):
    with pytest.raises(ValidationError):
        AugmentationRecipe(**kwargs)


def test_measurements_have_clear_units():
    image = Image.fromarray(np.array([[[0, 0, 0], [100, 100, 100]]], dtype=np.uint8))
    assert measurements(image) == {'mean_gray': 50.0, 'gray_std': 50.0}


def test_map_matches_engine():
    atlas = capture_map()
    assert len(atlas['cells']) == len(atlas['yaw_angles']) * len(atlas['light_angles']) == 25
    assert atlas['model_loaded'] is False
    for cell in atlas['cells']:
        recipe = AugmentationRecipe(**cell['recipe'])
        result = DermatologyAugmentor3D().augment(synthetic_sample(), recipe=recipe)
        image = Image.open(io.BytesIO(base64.b64decode(cell['image'].split(',')[1])))
        assert np.array_equal(image, result)
        assert cell['measurements'] == measurements(result)
        assert 'classifier' not in cell


def test_api_recipe_and_map(monkeypatch):
    monkeypatch.delenv('DERMSCREEN_WEIGHTS', raising=False)
    buffer = io.BytesIO()
    synthetic_sample().save(buffer, format='PNG')
    files = {'file': ('sample.png', buffer.getvalue())}
    with TestClient(main.app) as client:
        data = {'recipe': AugmentationRecipe().model_dump_json()}
        first = client.post('/api/augment', files=files, data=data)
        assert first.status_code == 200
        assert first.json() == client.post('/api/augment', files=files, data=data).json()
        for bad in ('{', '{"yaw": 100}', 'null', '{}x'):
            assert client.post('/api/augment', files=files, data={'recipe': bad}).status_code == 422
        assert client.get('/api/capture-map').json() == capture_map()


# OpenCV interpolation and floating-point shading can round differently across
# platforms. Allow two 8-bit levels per channel (rounding across both stages),
# and one grayscale level in the aggregate statistics, plus decimal rounding.
DEMO_PIXEL_ATOL = 2
DEMO_MEASUREMENT_ATOL = 1.001
CAPTURE_DATA_START = '<script type="application/json" id="capture-data">'


def assert_demo_image_matches(actual, expected, label):
    def decode(uri):
        header, encoded = uri.split(',', 1)
        assert header == 'data:image/png;base64'
        with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))) as image:
            assert image.format == 'PNG'
            return image.size, image.mode, np.array(image, dtype=np.int16)

    actual_size, actual_mode, actual_pixels = decode(actual)
    expected_size, expected_mode, expected_pixels = decode(expected)
    assert actual_size == expected_size, label
    assert actual_mode == expected_mode, label
    max_delta = np.abs(actual_pixels - expected_pixels).max()
    assert max_delta <= DEMO_PIXEL_ATOL, f'{label}: pixel difference {max_delta}'


def assert_demo_measurements_match(actual, expected):
    assert actual.keys() == expected.keys()
    for key in expected:
        assert actual[key] == pytest.approx(expected[key], abs=DEMO_MEASUREMENT_ATOL, rel=0)


def assert_demo_matches(committed, generated):
    def extract(html):
        prefix, rest = html.split(CAPTURE_DATA_START)
        data, suffix = rest.split('</script>', 1)
        # Preserve all HTML except the two embedded PNG payloads, which also
        # need decoded-pixel comparisons (not compressed-byte comparisons).
        images = {}
        for image_id in ('original', 'transformed'):
            pattern = rf'(<img src=")([^"]+)(" id="{image_id}")'
            matches = re.findall(pattern, prefix)
            assert len(matches) == 1
            images[image_id] = matches[0][1]
            prefix = re.sub(pattern, r'\1\3', prefix)
        return prefix, json.loads(data), suffix, images

    prefix, actual, suffix, images = extract(committed)
    expected_prefix, expected, expected_suffix, expected_images = extract(generated)
    assert (prefix, suffix) == (expected_prefix, expected_suffix)
    for key in expected_images:
        assert_demo_image_matches(images[key], expected_images[key], f'initial {key}')

    assert_demo_image_matches(actual.pop('original'), expected.pop('original'), 'original')
    assert_demo_measurements_match(actual.pop('original_measurements'),
                                   expected.pop('original_measurements'))
    assert len(actual['cells']) == len(expected['cells'])
    for cell, expected_cell in zip(actual['cells'], expected['cells']):
        assert_demo_image_matches(cell.pop('image'), expected_cell.pop('image'),
                                  str(expected_cell['recipe']))
        assert_demo_measurements_match(cell.pop('measurements'), expected_cell.pop('measurements'))
    # All other fields, including angle lists, ordered recipes and model state,
    # must still match exactly; no numeric tolerance applies to the structure.
    assert actual == expected


def test_demo_stays_in_sync():
    from build_capture_demo import render_demo

    demo = Path(__file__).resolve().parents[2] / 'frontend/demo/capture-map.html'
    assert_demo_matches(demo.read_text(), render_demo())


def test_demo_comparison_rejects_swapped_light_angle():
    from build_capture_demo import render_demo

    generated = render_demo()
    prefix, rest = generated.split(CAPTURE_DATA_START)
    data, suffix = rest.split('</script>', 1)
    altered = json.loads(data)
    # Same yaw, different illumination. Leave the recipe and statistics intact
    # so the image comparison itself has to detect the stale capture.
    altered['cells'][0]['image'] = altered['cells'][10]['image']
    stale = prefix + CAPTURE_DATA_START + json.dumps(altered) + '</script>' + suffix
    with pytest.raises(AssertionError, match='pixel difference'):
        assert_demo_matches(stale, generated)


@pytest.mark.parametrize('stage,controls', [
    ('perspective', {'yaw': 40}), ('lighting', {'light_angle': 60}),
    ('elastic', {'deformation': 160}), ('color', {'hue': 20}),
])
def test_each_stage_can_change_pixels(stage, controls):
    image = synthetic_sample()
    disabled = dict.fromkeys(('perspective', 'lighting', 'elastic', 'color'), False)
    engine = DermatologyAugmentor3D()
    recipe = AugmentationRecipe(**{**disabled, stage: True, **controls})
    result, steps = engine.augment(image, return_steps=True, recipe=recipe)
    assert not np.array_equal(result, image)
    assert np.array_equal(result, steps[stage])


def test_random_pipeline_remains_random():
    engine = DermatologyAugmentor3D()
    image = synthetic_sample()
    assert not np.array_equal(engine.augment(image), engine.augment(image))


def test_map_calls_existing_classifier_only_with_loaded_model(monkeypatch):
    import model

    loaded = object()
    preprocessing = object()
    seen = []
    # Exercise route wiring, not the accuracy of any trained checkpoint.
    def spy_predict(checkpoint, image, transform, device):
        assert checkpoint is loaded and transform is preprocessing and device == 'cpu'
        seen.append(np.array(image))
        return {'all_predictions': []}

    monkeypatch.setattr(model, 'predict', spy_predict)
    with TestClient(main.app) as client:
        assert client.get('/api/capture-map').json()['model_loaded'] is False
        assert not seen
        main.app.state.model = loaded
        main.app.state.transform = preprocessing
        data = client.get('/api/capture-map').json()
        assert data['model_loaded'] is True
        assert len(seen) == len(data['cells']) == 25
        for image, cell in zip(seen, data['cells']):
            decoded = Image.open(io.BytesIO(base64.b64decode(cell['image'].split(',')[1])))
            assert np.array_equal(image, decoded)
            assert 'classifier' in cell
