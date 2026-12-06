import React from "react";

export default function MicrophoneButton({
  isRecording,
  isProcessing,
  recordingSeconds,
  onToggleRecording,
  labels,
}) {
  const buttonLabel = isRecording ? labels.stopSpeaking : labels.startSpeaking;

  return (
    <div className="mic-button-wrapper my-3">
      <button
        type="button"
        className={`mic-btn ${isRecording ? "is-recording" : ""}`}
        onClick={onToggleRecording}
        disabled={isProcessing}
        aria-pressed={isRecording}
        aria-label={buttonLabel}
      >
        {isRecording ? (
          <svg
            aria-hidden="true"
            width="42"
            height="42"
            viewBox="0 0 24 24"
            fill="currentColor"
          >
            <rect x="6" y="6" width="12" height="12" rx="2" />
          </svg>
        ) : (
          <svg
            aria-hidden="true"
            width="44"
            height="44"
            viewBox="0 0 24 24"
            fill="currentColor"
          >
            <path d="M12 14a3 3 0 0 0 3-3V5a3 3 0 0 0-6 0v6a3 3 0 0 0 3 3zm5-3a1 1 0 1 0-2 0 3 3 0 0 1-6 0 1 1 0 1 0-2 0 5 5 0 0 0 4 4.9V19H9a1 1 0 1 0 0 2h6a1 1 0 1 0 0-2h-2v-3.1A5 5 0 0 0 17 11z" />
          </svg>
        )}
      </button>

      <div className="text-center">
        <div className="fw-bold fs-5">{buttonLabel}</div>
        {isRecording && (
          <div className="text-danger fw-semibold mt-1" aria-live="polite">
            <span className="recording-dot" aria-hidden="true" />
            {labels.recordingNow} ({recordingSeconds}s)
          </div>
        )}
        {isProcessing && (
          <div className="text-primary fw-semibold mt-1" aria-live="polite">
            <span
              className="spinner-border spinner-border-sm me-2"
              role="status"
              aria-hidden="true"
            />
            {labels.processingNow}
          </div>
        )}
      </div>
    </div>
  );
}
