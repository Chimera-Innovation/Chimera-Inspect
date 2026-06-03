# Chimera Inspect

Chimera Inspect now contains two usable paths:

- a legacy FastAPI descent-analysis app under `/api`
- the active strawberry batch workflow for leaf-first triage under `/strawberry`

The recommended path in this repo is the leaf workflow:

`leaf masks -> leaf ROI export -> DINO/features/anomaly -> local VLM triage -> selective GPT-5.4 escalation -> QC panel + visual review UI`

## Leaf Workflow

The leaf pipeline keeps the existing batch backbone and patches only the reasoning/review seam:

- `strawberry/run_full_batch_pipeline.py` still orchestrates batch stages
- `strawberry/run_batch_leaf_sign.py` builds leaf ROIs, features, and patch candidates
- `strawberry/run_batch_dino_refine.py` provides leaf anomaly outputs
- `strawberry/run_batch_vllm_reasoning.py` now performs leaf-first local triage and optional GPT-5.4 escalation
- `strawberry/export_review_queue.py` builds a leaf-focused review queue
- `strawberry/build_leaf_review_ui.py` turns the outputs into a static visual dashboard
- `launch_leaf_triage.bat` launches the full Windows leaf workflow

## Windows Launcher

From Windows PowerShell or `cmd.exe`:

```bat
D:\Chimera-Inspect\launch_leaf_triage.bat ^
  --manifest-csv D:\Chimera-Inspect\strawberry\batch_smoke_10\batch_manifest.csv ^
  --output-root D:\Chimera-Inspect\strawberry\batch_smoke_10 ^
  --mask-dir D:\path\to\leaf_masks
```

Optional flags:

- `--settings-yaml D:\Chimera-Inspect\config\settings.yaml`
- `--dataset-yaml D:\Chimera-Inspect\strawberry\yolo_fruit_full_dataset\dataset.yaml`
- `--image-id-filter some_image_id`
- `--limit 10`
- `--retry-failed`
- `--skip-complete`
- `--open-ui` or `--no-open-ui`

The launcher calls `strawberry/run_leaf_triage_bundle.py`, which in turn runs:

1. `leaf -> dino -> vllm -> qc`
2. review queue export
3. visual UI build

The UI output lands at:

- `OUTPUT_ROOT/leaf_ui/index.html`

## GPT-5.4 Escalation

GPT-5.4 is selective, not the default path.

The local VLM triage runs first. GPT-5.4 is only requested when one or more of these apply:

- local triage confidence is below the configured threshold
- local triage explicitly asks for escalation
- overall risk is `high` or `review_recommended`
- top leaf anomaly score crosses the configured threshold
- QC flags are present
- ROI-level review is recommended

Configure this in `config/settings.yaml`:

```yaml
local_vlm_endpoint_url: http://127.0.0.1:11434/api/generate
local_vlm_model_name: llava:7b
gpt54_escalation_enabled: false
gpt54_model_name: gpt-5.4
gpt54_api_key_env: OPENAI_API_KEY
gpt54_use_web_search: false
```

If you enable GPT-5.4, the code uses the OpenAI Responses API and can optionally expose the web search tool.

## Legacy API

The older FastAPI descent-analysis path is still in the repo and remains untouched:

```bash
pip install fastapi uvicorn pydantic pyyaml opencv-python numpy requests
cd /mnt/d/Chimera-Inspect
uvicorn api.main:app --reload --app-dir /mnt/d/Chimera-Inspect
```

## Operator Review Console V1

The repo now includes a batch-first local operator console for AI-assisted image review while preserving the earlier single-image workbench.

### Run the backend

```bash
cd /mnt/d/Chimera-Inspect
uvicorn api.main:app --reload --host 0.0.0.0 --port 8001
```

### Run the frontend

```bash
cd /mnt/d/Chimera-Inspect/frontend
npm install
npm run dev -- --host 0.0.0.0
```

### Test the batch review flow

1. Open `http://localhost:5173`
2. Stay on `Batch review V1`
3. Either upload a folder of RGB images or click `Load 300-image demo`
4. Navigate image-by-image with the UI or keyboard shortcuts:
   - `Left Arrow` = back
   - `Right Arrow` = next
   - `R` = reviewed
   - `N` = needs attention
   - `P` = pending
5. Draw a human correction polygon directly on the image, choose a recommended action, add notes, and use `Send to Drone` or `Export Task`

### Mocked areas

- Batch AI reasoning, zone insight, and initial polygons are mock-generated so the review loop is fully testable without a live inference service.
- Prompt responses in the batch console are mock audit entries for `local` and `chatgpt` providers.
- The original single-image pipeline endpoints and UI remain available under the `Single-image flow` tab.
