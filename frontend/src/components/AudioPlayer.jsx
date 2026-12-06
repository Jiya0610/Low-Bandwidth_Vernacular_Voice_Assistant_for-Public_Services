import React, { useEffect, useRef } from "react";

export default function AudioPlayer({
  audioUrl,
  autoPlay = true,
  replayLabel = "Play Response",
  ttsError = null,
}) {
  const audioRef = useRef(null);

  useEffect(() => {
    if (audioUrl && autoPlay && audioRef.current) {
      audioRef.current.load();
      audioRef.current.play().catch(() => {
        // Browsers may block autoplay before explicit media interaction;
        // native controls + replay button remain available.
      });
    }
  }, [audioUrl, autoPlay]);

  const handleReplay = () => {
    if (!audioRef.current) return;
    audioRef.current.currentTime = 0;
    audioRef.current.play().catch(() => {});
  };

  if (!audioUrl && !ttsError) {
    return null;
  }

  return (
    <div className="audio-player-box mt-2">
      {audioUrl ? (
        <div className="d-flex flex-column gap-2">
          <audio ref={audioRef} controls src={audioUrl} preload="auto" />
          <div>
            <button
              type="button"
              className="btn btn-outline-primary btn-sm"
              onClick={handleReplay}
            >
              {replayLabel}
            </button>
          </div>
        </div>
      ) : (
        <div className="alert alert-warning py-2 px-3 mb-0 small" role="status">
          {ttsError}
        </div>
      )}
    </div>
  );
}
