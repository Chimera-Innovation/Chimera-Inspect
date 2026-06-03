import React from "react";

interface LeafRoi {
  roi_id?: string;
  tight_crop_path?: string;
  overlay_path?: string;
  morphology_features_json?: string;
}

interface LeafEvidencePanelProps {
  rois: LeafRoi[];
}

export default function LeafEvidencePanel({ rois }: LeafEvidencePanelProps) {
  return (
    <div className="panel evidence-panel">
      <h2>Leaf ROI Evidence</h2>
      {rois.length === 0 ? (
        <p className="muted">No leaf ROIs extracted yet.</p>
      ) : (
        <div className="roi-grid">
          {rois.map((roi, index) => (
            <div key={roi.roi_id ?? index} className="roi-card">
              <div className="roi-title">{roi.roi_id ?? "ROI"}</div>
              {roi.tight_crop_path ? <img src={roi.tight_crop_path} alt={roi.roi_id ?? "ROI"} /> : null}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
