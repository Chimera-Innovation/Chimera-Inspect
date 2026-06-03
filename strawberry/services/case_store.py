"""Case storage helpers for the single-image inspection app."""

from __future__ import annotations

import json
import shutil
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict


REPO_ROOT = Path(__file__).resolve().parents[2]
CASES_ROOT = REPO_ROOT / "cases"


@dataclass
class CasePaths:
    case_id: str
    case_dir: Path
    source_dir: Path
    leaf_dir: Path
    fruit_dir: Path
    vllm_dir: Path
    qc_dir: Path
    review_dir: Path


def ensure_cases_root() -> None:
    CASES_ROOT.mkdir(parents=True, exist_ok=True)


def build_case_paths(case_id: str) -> CasePaths:
    case_dir = CASES_ROOT / case_id
    return CasePaths(
        case_id=case_id,
        case_dir=case_dir,
        source_dir=case_dir / "source",
        leaf_dir=case_dir / "leaf",
        fruit_dir=case_dir / "fruit",
        vllm_dir=case_dir / "vllm",
        qc_dir=case_dir / "qc",
        review_dir=case_dir / "review",
    )


def initialize_case(filename: str) -> CasePaths:
    ensure_cases_root()
    case_id = uuid.uuid4().hex
    paths = build_case_paths(case_id)
    for path in (
        paths.case_dir,
        paths.source_dir,
        paths.leaf_dir,
        paths.fruit_dir,
        paths.vllm_dir,
        paths.qc_dir,
        paths.review_dir,
    ):
        path.mkdir(parents=True, exist_ok=True)

    case_json = {
        "case_id": case_id,
        "created_at": datetime.utcnow().isoformat() + "Z",
        "updated_at": datetime.utcnow().isoformat() + "Z",
        "status": "uploaded",
        "source": {
            "filename": filename,
            "image_path": "",
        },
        "leaf": {},
        "fruit": {},
        "vllm": {},
        "review": {
            "decision": "pending",
            "notes": "",
            "updated_at": "",
        },
    }
    save_case_json(paths.case_dir, case_json)
    return paths


def save_uploaded_image(paths: CasePaths, upload_path: Path, filename: str) -> Path:
    extension = upload_path.suffix or Path(filename).suffix or ".jpg"
    target = paths.source_dir / f"source{extension}"
    shutil.copy2(upload_path, target)
    return target


def save_case_json(case_dir: Path, payload: Dict[str, Any]) -> Path:
    payload = dict(payload)
    payload["updated_at"] = datetime.utcnow().isoformat() + "Z"
    case_path = case_dir / "case.json"
    case_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return case_path


def load_case_json(case_dir: Path) -> Dict[str, Any]:
    case_path = case_dir / "case.json"
    if not case_path.exists():
        raise FileNotFoundError(case_path)
    return json.loads(case_path.read_text(encoding="utf-8"))


def case_dir_for(case_id: str) -> Path:
    return CASES_ROOT / case_id


def to_case_url(path: Path) -> str:
    try:
        relative = path.resolve().relative_to(CASES_ROOT.resolve())
    except ValueError:
        return ""
    return f"/cases/{relative.as_posix()}"
