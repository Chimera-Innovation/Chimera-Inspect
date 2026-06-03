import React from "react";

interface ImageComparePaneProps {
  sourceUrl?: string;
  overlayUrl?: string;
}

export default function ImageComparePane({ sourceUrl, overlayUrl }: ImageComparePaneProps) {
  return (
    <div className="panel compare-panel">
      <h2>Image Compare</h2>
      <div className="compare-grid">
        <div>
          <h3>Source</h3>
          {sourceUrl ? <img src={sourceUrl} alt="Source" /> : <div className="empty">No image</div>}
        </div>
        <div>
          <h3>Mask / Overlay</h3>
          {overlayUrl ? <img src={overlayUrl} alt="Overlay" /> : <div className="empty">No overlay</div>}
        </div>
      </div>
    </div>
  );
}
