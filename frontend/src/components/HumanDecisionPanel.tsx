import React from "react";

interface HumanDecisionPanelProps {
  onSubmit: (decision: string, notes: string) => void;
  disabled?: boolean;
}

export default function HumanDecisionPanel({ onSubmit, disabled }: HumanDecisionPanelProps) {
  const [decision, setDecision] = React.useState("pending");
  const [notes, setNotes] = React.useState("");

  const handleSubmit = () => {
    onSubmit(decision, notes);
  };

  return (
    <div className="panel decision-panel">
      <h2>Human Decision</h2>
      <label>
        Decision
        <select value={decision} onChange={(event) => setDecision(event.target.value)} disabled={disabled}>
          <option value="pending">Pending</option>
          <option value="approved">Approved</option>
          <option value="needs_review">Needs Review</option>
          <option value="rejected">Rejected</option>
        </select>
      </label>
      <label>
        Notes
        <textarea value={notes} onChange={(event) => setNotes(event.target.value)} />
      </label>
      <button className="primary" onClick={handleSubmit} disabled={disabled}>
        Save Review
      </button>
    </div>
  );
}
