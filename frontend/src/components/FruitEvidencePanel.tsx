import React from "react";

interface FruitDetection {
  class_id: number;
  class_name: string;
  bbox_xywh_norm: number[];
  confidence?: number | null;
}

interface FruitEvidencePanelProps {
  detections: FruitDetection[];
  overlayUrl?: string;
}

export default function FruitEvidencePanel({ detections, overlayUrl }: FruitEvidencePanelProps) {
  return (
    <div className="panel evidence-panel">
      <h2>Fruit Detections</h2>
      {overlayUrl ? <img src={overlayUrl} alt="Fruit overlay" /> : null}
      {detections.length === 0 ? (
        <p className="muted">No detections yet.</p>
      ) : (
        <ul>
          {detections.map((det, index) => (
            <li key={`${det.class_name}-${index}`}>
              <strong>{det.class_name}</strong> · conf {det.confidence ?? "n/a"}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
