# Chimera Inspect

Chimera Inspect is a standalone FastAPI post-descent anomaly analysis engine for agricultural UAV workflows.

It takes raw descent imagery, selects the best usable frame, isolates candidate plant regions, identifies and ranks anomalous zones, optionally reasons over the top flagged regions, retrieves similar prior cases, and saves a structured anomaly report for later decision layers.

## Role in the Stack

This app is not the full Chimera stack and it is not a mission action layer.

It belongs inside Chimera Inspect and answers:
- where the anomalous regions are
- which anomalies matter most
- which regions should be escalated for reasoning
- what structured inspection result should be saved

It does not decide whether to spray, revisit, or alert at the mission level.

## Pipeline

`descent image -> frame selection -> SAM region extraction -> anomaly scoring -> filter/rank anomalies -> LLaVA on top anomaly regions -> similarity retrieval -> save structured anomaly report`

## Run

```bash
pip install fastapi uvicorn pydantic pyyaml opencv-python numpy requests
cd /mnt/d/Chimera-Inspect
uvicorn api.main:app --reload --app-dir /mnt/d/Chimera-Inspect
```

## Sample request

```json
{
  "image_paths": [
    "D:/data/input/descent_frame_001.jpg",
    "D:/data/input/descent_frame_002.jpg"
  ],
  "metadata": {
    "polygon_id": "poly_123",
    "crop_hint": "strawberry",
    "timestamp": "2026-03-18T10:15:00Z",
    "latitude": 49.2827,
    "longitude": -123.1207,
    "altitude_ft": 18.5,
    "camera_mode": "rgb"
  }
}
```

## Train classifier heads

Prepare a CSV with columns `image_path,crop_label,symptom_label`, then run:

```bash
cd /mnt/d
source .venv-level-c/bin/activate
python -m classify.train_heads \
  --manifest /mnt/d/Chimera-Inspect/classify/training_manifest.example.csv \
  --crop-out /mnt/d/models/crop_head.pt \
  --symptom-out /mnt/d/models/symptom_head.pt \
  --dinov2-repo-path /mnt/d/dinov2 \
  --dinov2-model-name dinov2_vitb14 \
  --device cpu
```

Then enable them in `config/settings.yaml`:

```yaml
classifier_backend: torch_heads
classifier_device: cpu
crop_classifier_head_path: /mnt/d/models/crop_head.pt
symptom_classifier_head_path: /mnt/d/models/symptom_head.pt
```

## Similarity memory

Accepted-region embeddings are saved under `/mnt/d/data/embeddings/` as normalized `float32` `.npy` files.
The similarity manifest is stored at `/mnt/d/data/similarity_index/embedding_manifest.jsonl`.
The app rebuilds or loads the similarity index under `/mnt/d/data/similarity_index/` on each request by default.
If Faiss is unavailable, the app falls back automatically to exact NumPy inner-product search.

## API

- `GET /health`
- `POST /analyze_descent`

The app selects the sharpest frame, rejects unusable imagery, performs exhaustive SAM extraction, scores and ranks anomalous regions, computes DINOv2 embeddings, retrieves nearest similar prior regions, calls LLaVA only for the top flagged anomalies, saves artifacts under `data/`, and returns a structured JSON response.
