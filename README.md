# DermScreen

DermScreen is an educational computer-vision project built around a 3D-aware image augmentation pipeline, a browser camera and upload interface, and a trainable MobileNetV2 classifier.

**This is not a medical device. It has not been clinically validated, and no trained classifier weights ship with it.** By default, classification is disabled. You can still capture or upload images, explore the augmentation steps, and project an image onto a simulated 3D surface. Do not use this project to assess medical risk, diagnose conditions, or make treatment decisions.

## Try the capture experiments

![Capture map: brightness of a fictional pattern across viewing angles and light directions](frontend/demo/capture-map.png)

- **No installation:** download or open [`frontend/demo/capture-map.html`](frontend/demo/capture-map.html) directly in a browser. Explore 25 precomputed captures of the built-in fictional geometric pattern. No server, classifier, network or personal images are needed.
- **Workbench:** start the local app below, select the sample or capture/upload a non-sensitive image, then open **Workbench**. Adjust yaw, pitch, horizontal light angle, deformation and HSV colour; toggle or reset each stage. Compare the resized original with the transformed image and intermediate stages. Recipe v1 uses a fixed seed; identical recipe and input reproduce pixels within the same implementation and numerical-library environment.
- **Capture Map:** open the tab without uploading anything. Select a yaw/light cell to compare its 128 × 128 image with the original, using mean grayscale intensity and grayscale standard deviation computed from 8-bit pixel values (0–255). The colour legend spans the observed range for the selected measurement. The live map additionally shows and can colour cells by experimental softmax scores only when a configured trained checkpoint loads. Synthetic inputs are out of domain; scores are not diagnoses, medical risk estimates or a robustness validation.

Regenerate the bundled model-free demo from the real engine after installing the demo dependencies:

```bash
.venv/bin/python backend/build_capture_demo.py
```

The backend tests check the bundled template and recipes exactly and compare decoded images and measurements against a fresh sweep with small absolute tolerances for platform-dependent numerical rounding; the frontend tests exercise the standalone map with network access denied.

The pseudo-surface normals normalize the 5×5 Sobel gain and 8-bit grayscale range, using an illustrative black-to-white relief depth of 8 pixels. Gentle gradients remain nearly front-facing, while steep edges retain directional shading. Both recipe and randomized 3D augmentation use the corrected normals, so regenerated images (including any prepared for training) generally retain more brightness on gently varying areas. Random controls and stages are unchanged. The bundled training script uses resize and normalization, not the 3D augmentor. This relief is illustrative, not measured skin geometry.

## What you can explore

- **Augmentation pipeline:** gradient-based pseudo-surface normals, perspective warping with a 3D rotation and projection, Lambertian lighting, elastic deformation, and HSV color shifts. Each intermediate image is displayed separately.
- **Camera interface:** capture images in the browser or choose an existing image file.
- **3D viewer:** rotate and zoom a curved mesh textured with your image. The geometry and estimated normals are illustrative, not a reconstruction of skin anatomy.
- **Classifier:** experiment with a seven-class MobileNetV2 model with channel attention, trained on your own labeled dataset.

![System architecture](docs/architecture.svg)

## Local setup (demo only)

Requirements: Python 3.10–3.13 (tested locally with Python 3.11.16) and Node.js 22.13+ within the 22 series, or Node.js 24+ with npm. CI is configured to test the backend on all four Python versions.

Run the following from the repository root (substitute your supported Python interpreter if needed). The default demo does not need PyTorch, torchvision, a dataset, or trained weights:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r backend/requirements-demo.txt
npm ci --prefix frontend
```

Start the backend and frontend in separate terminals, each from the repository root:

```bash
# Terminal 1
.venv/bin/python -m uvicorn main:app --app-dir backend --host 127.0.0.1 --port 8000
```

```bash
# Terminal 2
npm --prefix frontend run dev
```

Open http://127.0.0.1:5173 and choose **Try a synthetic sample** to explore a geometric pattern without uploading a personal image. Select **View 3D Augmentation** to see the seven intermediate and final images, or **3D Surface** to rotate the simulated surface. The sample is not sent for classification. You can also capture or upload your own non-sensitive image; with no weights configured, the Results panel explains that no trained model is loaded. Visualization remains available independently of classification. No ImageNet download is needed to run the demo.

The development proxy forwards `/api` to `127.0.0.1:8000`. The backend binds to loopback by default. CORS allows the Vite development origins on port 5173 (`localhost` and `127.0.0.1`); both image endpoints also reject requests with any other `Origin` header before reading the upload. Requests without an `Origin` header remain supported for local command-line use. This origin check is not authentication. Both image endpoints enforce a 10 MiB file limit, reject invalid image content, and limit decoded images to 25 megapixels. The multipart request limit also allows up to 64 KiB of overhead. Use non-sensitive images in this educational demo.

## Train your own classifier

Training and inference with a checkpoint require the optional classifier dependencies. On Linux, for CPU-only training or inference, optionally install the CPU builds first:

```bash
.venv/bin/python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
```

Then install the full backend dependencies in the same virtual environment:

```bash
.venv/bin/python -m pip install -r backend/requirements.txt
```

The training script expects a labeled dataset in torchvision ImageFolder format. To use HAM10000, obtain the images and metadata yourself from [Harvard Dataverse](https://doi.org/10.7910/DVN/DBW86T), subject to the dataset's own license and terms. The images and metadata are not included here.

Prepare separate training and validation splits **before** copying images into class directories. For HAM10000, group by `lesion_id` so multiple images of the same lesion never appear in both splits. Keep all seven classes represented in both splits. Map the metadata `dx` codes to the exact model folder names below (the existing model names are shorthand; for example, `akiec` also includes intraepithelial carcinoma):

| HAM10000 code | Directory name |
| --- | --- |
| `akiec` | `Actinic Keratosis` |
| `bcc` | `Basal Cell Carcinoma` |
| `bkl` | `Benign Keratosis` |
| `df` | `Dermatofibroma` |
| `mel` | `Melanoma` |
| `nv` | `Melanocytic Nevi` |
| `vasc` | `Vascular Lesion` |

For example, place your prepared dataset under `data/processed/ham10000/` (ignored by Git):

```text
data/processed/ham10000/
  train/
    Actinic Keratosis/
      image1.jpg
    Basal Cell Carcinoma/
    Benign Keratosis/
    Dermatofibroma/
    Melanoma/
    Melanocytic Nevi/
    Vascular Lesion/
  val/
    (same seven class directories, with different images)
```

Each directory must contain at least one image. The loader maps directory names to the classifier's fixed output order.

Run training from the repository root:

```bash
.venv/bin/python backend/train.py --data-dir data/processed/ham10000 \
  --output weights/dermclassifier.pt --epochs 5 --batch-size 16
```

By default the training script fine-tunes an ImageNet-initialized backbone, which downloads weights if they are not already cached. Use `--no-pretrained` to start from scratch with no download. The script uses cross-entropy, AdamW and 224×224 RGB inputs. It reports validation accuracy (fraction of correctly classified images), balanced accuracy (mean class recall), and recall for each of the seven classes after every epoch. The final state dictionary is saved to the output path.

Restart the backend with your checkpoint explicitly selected:

```bash
DERMSCREEN_WEIGHTS="$PWD/weights/dermclassifier.pt" \
  .venv/bin/python -m uvicorn main:app --app-dir backend --host 127.0.0.1 --port 8000
```

An invalid, non-finite, or missing configured checkpoint fails startup rather than falling back to random predictions. Non-finite inference scores are rejected. `model_trained: true` means a matching checkpoint was loaded; it does not certify how well it was trained. Experimental class scores are uncalibrated softmax outputs; no clinical risk score or auxiliary confidence is reported. No HAM10000 training results or clinical performance claims are provided by this repository.

## API

| Endpoint | Behavior |
| --- | --- |
| `GET /api/health` | Service status and `model_trained` flag |
| `GET /api/model-info` | Architecture, categories and `model_trained` flag |
| `POST /api/analyze` | Validates the uploaded image; returns model status or experimental class scores |
| `POST /api/augment` | Returns seven PNG data URIs and their display order and labels, with or without a model. Optional multipart `recipe` JSON selects deterministic controls; omit it for random augmentation. |
| `GET /api/capture-map` | Returns the synthetic yaw/light grid, recipes, PNG data URIs and grayscale measurements; includes experimental class scores only with a loaded checkpoint. |

Both POST endpoints accept a multipart `file` field. For example, substitute a path to your own image:

```bash
curl -X POST http://127.0.0.1:8000/api/analyze -F 'file=@/path/to/image.png'
```

Default response without weights:

```json
{
  "model_trained": false,
  "message": "No trained model is loaded. Classification is unavailable."
}
```

## Tests and development

From the repository root, after setup (the development requirements include the optional classifier dependencies for training tests):

```bash
.venv/bin/python -m pip install -r backend/requirements-dev.txt
.venv/bin/python -m pytest -q backend/tests
.venv/bin/ruff check backend
npm --prefix frontend run lint
npm --prefix frontend test
npm --prefix frontend run build
```

Backend tests exercise the API without downloading weights, including demo-only startup without classifier imports, origin checks, upload limits, invalid model scores, and one training step on a tiny synthetic ImageFolder dataset before loading the saved checkpoint. The frontend tests cover the synthetic sample, independent visualization actions, the Results panel in both trained and untrained modes, image selection and overlapping requests, augmentation errors, and camera stream cleanup using simulated media streams. The build produces static frontend assets in `frontend/dist/`; use the development setup above to run both services together.

## License and references

Project code is licensed under [MIT](LICENSE). Dataset and pretrained weight licenses are separate.

- Tschandl, P., Rosendahl, C. & Kittler, H. [The HAM10000 dataset](https://doi.org/10.1038/sdata.2018.161). Scientific Data 5, 180161 (2018).
- Sandler, M. et al. [MobileNetV2: Inverted Residuals and Linear Bottlenecks](https://arxiv.org/abs/1801.04381). CVPR 2018.
