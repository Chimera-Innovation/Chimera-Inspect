# RGB Row Model Validation

This checklist validates the strawberry RGB inspection hierarchy:

1. row structure
2. crown occupancy
3. row-relative weak/sparse scoring
4. row-constrained brown/dead scoring
5. row-aligned priority-zone aggregation

The goal is to prove the system is reasoning from strawberry planting structure first, not from global texture blobs.

## Compile Checks

From the repo root:

```powershell
& 'C:\Users\Chimera\.local\bin\python3.14.exe' -m py_compile `
  D:\Chimera-Inspect\strawberry\services\rgb_inspection.py `
  D:\Chimera-Inspect\strawberry\services\review_batch_runtime.py `
  D:\Chimera-Inspect\api\review_schemas.py
```

Frontend build:

```powershell
cd D:\Chimera-Inspect\frontend
npm run build
```

## One-Batch Smoke

This uses the current `input/` folder and builds the local review batch evidence.

```powershell
cd D:\Chimera-Inspect
@'
from strawberry.services.batch_review_store import create_input_folder_batch

batch = create_input_folder_batch()
item = batch["items"][0]
rgb = item["rgb_evidence"]

print("counts:", rgb["counts"])
print("first row:", {
    "row_id": rgb["rows"][0].get("row_id"),
    "row_confidence": rgb["rows"][0].get("row_confidence"),
    "row_alignment_score": rgb["rows"][0].get("row_alignment_score"),
    "row_spacing_confidence": rgb["rows"][0].get("row_spacing_confidence"),
    "row_continuity_score": rgb["rows"][0].get("row_continuity_score"),
    "temporal_signature": rgb["rows"][0].get("temporal_signature"),
})
print("first expected slot:", {
    "status": rgb["expected_positions"][0].get("status"),
    "occupancy_class": rgb["expected_positions"][0].get("occupancy_class"),
    "occupancy_score": rgb["expected_positions"][0].get("occupancy_score"),
    "neighbor_comparison": rgb["expected_positions"][0].get("neighbor_comparison"),
})
print("first priority zone:", (rgb.get("concern_zones") or [{}])[0])
print("temporal_ready:", rgb.get("temporal_ready"))
'@ | & 'C:\Users\Chimera\.local\bin\python3.14.exe' -
```

## Expected Evidence

Passing smoke output should show:

- each row has `row_confidence`, `row_alignment_score`, `row_spacing_confidence`, and `row_continuity_score`
- expected slots have `occupancy_class`, `occupancy_score`, `local_vigor_baseline`, and `neighbor_comparison`
- missing gaps only exist at expected crown slots with row-neighbor support
- weak/dead candidates include row-relative confidence and neighbor baseline fields
- priority zones have `zone_shape: row_aligned_operational_region`
- priority-zone `issue_counts` do not include weeds
- `temporal_ready.status` is `ready_for_previous_flight_comparison`

## UI Validation

Start the app:

```powershell
cd D:\Chimera-Inspect
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

```powershell
cd D:\Chimera-Inspect\frontend
npm run dev -- --host 0.0.0.0
```

Then in the browser:

- load the input folder batch
- switch to `Weak plants`, `Brown/dead`, `Sparse`, and `Priority zones`
- confirm the canvas shows row-first evidence layers
- click a polygon and confirm the inspector shows trigger evidence such as row confidence, local vigor baseline, neighbor comparison, and occupancy score
- reject a bad polygon and confirm it remains in audit state but is hidden from final export
