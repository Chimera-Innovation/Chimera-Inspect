import React from "react";

interface PromptAuditPanelProps {
  onRunLocal: (prompt: string) => void;
  onRunChatgpt: (prompt: string) => void;
  disabled?: boolean;
}

const canned = {
  explain: "Explain the most important leaf evidence and why it matters.",
  mask: "Does the mask align with visible leaf issues? Summarize any mismatch.",
  compare: "Compare source vs mask and describe any anomalies you see.",
};

export default function PromptAuditPanel({ onRunLocal, onRunChatgpt, disabled }: PromptAuditPanelProps) {
  const [prompt, setPrompt] = React.useState("");

  return (
    <div className="panel prompt-panel">
      <h2>Prompt + Audit</h2>
      <textarea
        value={prompt}
        onChange={(event) => setPrompt(event.target.value)}
        placeholder="Ask the local model about the evidence..."
      />
      <div className="prompt-actions">
        <button onClick={() => onRunLocal(prompt)} disabled={disabled || !prompt}>
          Run Local Prompt
        </button>
        <button onClick={() => onRunLocal(canned.explain)} disabled={disabled}>
          Explain Mask
        </button>
        <button onClick={() => onRunLocal(canned.compare)} disabled={disabled}>
          Compare Source vs Mask
        </button>
        <button className="primary" onClick={() => onRunChatgpt(prompt || canned.explain)} disabled={disabled}>
          Escalate to ChatGPT
        </button>
      </div>
    </div>
  );
}
