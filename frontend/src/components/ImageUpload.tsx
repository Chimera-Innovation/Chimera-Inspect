import React from "react";

interface ImageUploadProps {
  onUpload: (file: File) => void;
  disabled?: boolean;
}

export default function ImageUpload({ onUpload, disabled }: ImageUploadProps) {
  const fileRef = React.useRef<HTMLInputElement | null>(null);

  const handlePick = () => {
    if (!fileRef.current?.files?.[0]) {
      return;
    }
    onUpload(fileRef.current.files[0]);
  };

  return (
    <div className="panel upload-panel">
      <h2>Upload</h2>
      <p>Drop a single image to create a new inspection case.</p>
      <input ref={fileRef} type="file" accept="image/*" disabled={disabled} />
      <button className="primary" onClick={handlePick} disabled={disabled}>
        Create Case
      </button>
    </div>
  );
}
