import base64
import io
import json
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


def test_demo_stays_in_sync():
    from build_capture_demo import render_demo

    demo = Path(__file__).resolve().parents[2] / 'frontend/demo/capture-map.html'
    committed = demo.read_text()
    generated = render_demo()
    # Compare pixels and measurements, independent of PNG compression implementation.
    def extract(html):
        start = '<script type="application/json" id="capture-data">'
        prefix, rest = html.split(start)
        data, suffix = rest.split('</script>', 1)
        parsed = json.loads(data)
        for cell in [parsed, *parsed['cells']]:
            key = 'original' if cell is parsed else 'image'
            im = Image.open(io.BytesIO(base64.b64decode(cell[key].split(',')[1])))
            cell[key] = (im.size, im.mode, im.tobytes())
        return prefix, parsed, suffix
    assert extract(committed) == extract(generated)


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
