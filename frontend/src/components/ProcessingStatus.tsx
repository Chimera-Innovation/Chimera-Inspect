import React from "react";

interface ProcessingStatusProps {
  status: string;
  isProcessing: boolean;
}

export default function ProcessingStatus({ status, isProcessing }: ProcessingStatusProps) {
  return (
    <div className="panel status-panel">
      <h2>Status</h2>
      <div className="status-line">
        <span className={isProcessing ? "dot busy" : "dot"} />
        <span>{isProcessing ? "Processing" : status || "Idle"}</span>
      </div>
      <p>Follow the pipeline steps in order and confirm leaf + fruit evidence.</p>
    </div>
  );
}
