"""Generate the standalone, model-free capture map from the real engine."""

import json
from pathlib import Path

from capture_conditions import capture_map

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / 'frontend/demo/capture-map.html'
TEMPLATE = Path(__file__).with_name('capture_demo_template.html')


def render_demo():
    captures = capture_map()
    data = json.dumps(captures, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
    return (TEMPLATE.read_text()
            .replace('/* CAPTURE_DATA */', data)
            .replace('/* ORIGINAL_IMAGE */', captures['original'])
            .replace('/* SELECTED_IMAGE */', captures['cells'][12]['image']))


if __name__ == '__main__':
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    DESTINATION.write_text(render_demo())
    print('Generated frontend/demo/capture-map.html')
