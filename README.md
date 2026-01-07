# License Plate Detection and OCR

End-to-end license plate monitoring using TensorFlow Object Detection + EasyOCR,
with a FastAPI backend and a React UI for live viewing and results.

## Features
- Train a custom SSD MobileNet model using the TensorFlow Object Detection API.
- Real-time webcam detection with OCR and cropped plate saving.
- FastAPI service to stream frames, list detections, and download CSV results.
- React dashboard (Vite + Tailwind) for live view and controls.

## Project layout
- `1. Image Collection.ipynb` - collect images for training.
- `2. Training and Detection.ipynb` - training, evaluation, and export steps.
- `Tensorflow/` - TFOD workspace, configs, scripts, and models.
- `lil.py` - local webcam inference + OCR + CSV save.
- `api.py` - FastAPI server for live detection and UI integration.
- `ui/` - React dashboard (Lovable/Vite project).

## Requirements
- Python 3.10 recommended (TensorFlow 2.13 compatibility).
- Node.js 18+ for the UI.
- Webcam for live capture.
- Optional: CUDA + cuDNN for GPU acceleration.

## Setup (backend)
```sh
python -m venv tfod
.\tfod\Scripts\activate  # Windows
pip install -r requirements.txt
```

## Training workflow (summary)
1. Collect images with `1. Image Collection.ipynb`.
2. Split images and annotations into:
   - `Tensorflow/workspace/images/train`
   - `Tensorflow/workspace/images/test`
3. Run `2. Training and Detection.ipynb` to:
   - install TFOD API dependencies,
   - generate TFRecords,
   - train and export the model.

If installation issues appear, see `Error Guide.md`.

## Run local inference
`lil.py` expects a trained model at:
`Tensorflow/workspace/models/my_ssd_mobnet/ckpt-11`

```sh
python lil.py
```

Outputs:
- Cropped plates saved to `Detection_Images/`
- CSV log at `detection_result.csv`

Press `q` to quit the live window.

## Run the API
```sh
python api.py
```

Endpoints (prefix `/api`):
- `GET /status` - running state
- `POST /start` - start capture
- `POST /stop` - stop capture
- `GET /frame` - latest frame (jpg)
- `GET /detections` - recent detections
- `GET /thumbnails/{image_name}` - saved plate image
- `GET /download` - CSV export
- `GET /config` / `POST /config` - thresholds and camera index

## Run the UI
```sh
cd ui
npm install
npm run dev
```

The UI uses stubbed data in `ui/src/hooks/useDetectionAPI.ts`.
To connect the real backend, replace the mock calls with fetches to the
FastAPI endpoints above (base path `/api`).

## Notes
- If you train a new model or checkpoint, update `CHECKPOINT_NAME` in
  `api.py` and the checkpoint restore path in `lil.py`.
- The label map is single-class (`licence`) and is created automatically if missing.

## Credits
Training workflow is adapted from the TFOD course by Nick Nochnack:
https://github.com/nicknochnack/TFODCourse
