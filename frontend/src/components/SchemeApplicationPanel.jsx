import React, { useCallback, useEffect, useRef, useState } from "react";
import AudioPlayer from "./AudioPlayer.jsx";
import MicrophoneButton from "./MicrophoneButton.jsx";

function getSupportedRecorderMimeType() {
  if (typeof MediaRecorder === "undefined") return "";
  const candidates = ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus", "audio/mp4"];
  return candidates.find((type) => MediaRecorder.isTypeSupported(type)) || "";
}

export default function SchemeApplicationPanel({ apiBase, language, labels }) {
  const [schemes, setSchemes] = useState([]);
  const [savedDrafts, setSavedDrafts] = useState([]);
  const [application, setApplication] = useState(null);
  const [assistantPrompt, setAssistantPrompt] = useState("");
  const [promptAudioUrl, setPromptAudioUrl] = useState(null);
  const [recognizedAnswer, setRecognizedAnswer] = useState("");
  const [validationError, setValidationError] = useState(null);
  const [statusMessage, setStatusMessage] = useState(null);

  const [editingField, setEditingField] = useState(null);
  const [editValue, setEditValue] = useState("");
  const [textAnswer, setTextAnswer] = useState("");

  const [isRecording, setIsRecording] = useState(false);
  const [isProcessing, setIsProcessing] = useState(false);
  const [recordingSeconds, setRecordingSeconds] = useState(0);

  const mediaRecorderRef = useRef(null);
  const mediaStreamRef = useRef(null);
  const audioChunksRef = useRef([]);
  const timerRef = useRef(null);

  const loadSchemesAndDrafts = useCallback(async () => {
    try {
      const [sRes, dRes] = await Promise.all([
        fetch(`${apiBase}/schemes?language=${language}`),
        fetch(`${apiBase}/applications?language=${language}`),
      ]);
      if (sRes.ok) {
        const sData = await sRes.json();
        setSchemes(sData.schemes || []);
      }
      if (dRes.ok) {
        const dData = await dRes.json();
        setSavedDrafts(dData.applications || []);
      }
    } catch {
      // Backend offline handled gracefully
    }
  }, [apiBase, language]);

  useEffect(() => {
    loadSchemesAndDrafts();
  }, [loadSchemesAndDrafts]);

  useEffect(() => {
    if (application?.application_id) {
      fetch(`${apiBase}/applications/${application.application_id}?language=${language}`)
        .then((r) => (r.ok ? r.json() : null))
        .then((data) => {
          if (data?.application) {
            setApplication(data.application);
            setAssistantPrompt(data.assistant_prompt || "");
            setPromptAudioUrl(data.audio_url || null);
          }
        })
        .catch(() => {});
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [language]);

  const stopTracks = () => {
    if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
    if (mediaStreamRef.current) {
      mediaStreamRef.current.getTracks().forEach((t) => t.stop());
      mediaStreamRef.current = null;
    }
  };

  const handleStartApplication = async (schemeCode) => {
    setValidationError(null);
    setStatusMessage(null);
    setRecognizedAnswer("");
    try {
      const res = await fetch(`${apiBase}/applications/start`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ scheme_code: schemeCode, language }),
      });
      const data = await res.json();
      if (!res.ok || !data.success) {
        setValidationError(data.error_message || "Could not start application.");
        return;
      }
      setApplication(data.application);
      setAssistantPrompt(data.assistant_prompt || "");
      setPromptAudioUrl(data.audio_url || null);
      loadSchemesAndDrafts();
    } catch {
      setValidationError("Unable to connect to backend server.");
    }
  };

  const handleResumeDraft = async (appId) => {
    setValidationError(null);
    setStatusMessage(null);
    try {
      const res = await fetch(`${apiBase}/applications/${appId}?language=${language}`);
      const data = await res.json();
      if (res.ok && data.success) {
        setApplication(data.application);
        setAssistantPrompt(data.assistant_prompt || "");
        setPromptAudioUrl(data.audio_url || null);
      }
    } catch {
      setValidationError("Could not resume draft.");
    }
  };

  const submitAnswerResponse = async (fetchPromise) => {
    setIsProcessing(true);
    setValidationError(null);
    setStatusMessage(null);
    try {
      const res = await fetchPromise;
      const data = await res.json();
      if (data.recognized_text) setRecognizedAnswer(data.recognized_text);
      if (data.application) setApplication(data.application);
      if (data.assistant_prompt) setAssistantPrompt(data.assistant_prompt);
      if (data.audio_url) setPromptAudioUrl(data.audio_url);

      if (!data.accepted) {
        setValidationError(
          data.validation_error || data.error_message || "Please repeat your answer clearly."
        );
      } else {
        setTextAnswer("");
      }
    } catch {
      setValidationError("Failed to submit answer to backend.");
    } finally {
      setIsProcessing(false);
    }
  };

  const handleToggleRecording = async () => {
    if (isRecording) {
      if (mediaRecorderRef.current && mediaRecorderRef.current.state !== "inactive") {
        mediaRecorderRef.current.stop();
      }
      setIsRecording(false);
      return;
    }

    setValidationError(null);
    if (!navigator.mediaDevices?.getUserMedia) {
      setValidationError("Microphone recording is not supported in this browser.");
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      mediaStreamRef.current = stream;
      const mimeType = getSupportedRecorderMimeType();
      const recorder = mimeType
        ? new MediaRecorder(stream, { mimeType })
        : new MediaRecorder(stream);

      audioChunksRef.current = [];
      recorder.ondataavailable = (e) => {
        if (e.data?.size > 0) audioChunksRef.current.push(e.data);
      };
      recorder.onstop = async () => {
        stopTracks();
        const usedType = recorder.mimeType || mimeType || "audio/webm";
        const ext = usedType.includes("ogg") ? "ogg" : usedType.includes("mp4") ? "mp4" : "webm";
        const blob = new Blob(audioChunksRef.current, { type: usedType });

        const fd = new FormData();
        fd.append("audio", blob, `form_answer.${ext}`);
        fd.append("language", language);

        await submitAnswerResponse(
          fetch(`${apiBase}/applications/${application.application_id}/answer`, {
            method: "POST",
            body: fd,
          })
        );
      };

      mediaRecorderRef.current = recorder;
      recorder.start();
      setIsRecording(true);
      setRecordingSeconds(0);
      timerRef.current = setInterval(() => setRecordingSeconds((s) => s + 1), 1000);
    } catch {
      stopTracks();
      setValidationError("Microphone access denied or unavailable.");
    }
  };

  const handleTextSubmit = async (e) => {
    e.preventDefault();
    if (!textAnswer.trim() || !application) return;
    await submitAnswerResponse(
      fetch(`${apiBase}/applications/${application.application_id}/answer`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: textAnswer.trim(), language }),
      })
    );
  };

  const handleSaveFieldEdit = async (fieldName) => {
    setValidationError(null);
    try {
      const res = await fetch(
        `${apiBase}/applications/${application.application_id}/fields/${fieldName}`,
        {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ value: editValue, language }),
        }
      );
      const data = await res.json();
      if (!res.ok || !data.accepted) {
        setValidationError(data.validation_error || data.error_message || "Invalid field value.");
        return;
      }
      setApplication(data.application);
      setEditingField(null);
      setEditValue("");
      setStatusMessage(`Updated '${fieldName}'. Please review and confirm before generating PDF.`);
    } catch {
      setValidationError("Could not update field.");
    }
  };

  const handleReviewConfirm = async () => {
    setValidationError(null);
    try {
      const res = await fetch(`${apiBase}/applications/${application.application_id}/review`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ confirm: true, language }),
      });
      const data = await res.json();
      if (!res.ok || !data.success) {
        setValidationError(data.error_message || "Cannot confirm incomplete application.");
        return;
      }
      setApplication(data.application);
      setStatusMessage("Application reviewed and confirmed! You can now download the DRAFT PDF.");
    } catch {
      setValidationError("Could not confirm application.");
    }
  };

  const handleSaveDraft = async () => {
    setValidationError(null);
    try {
      const res = await fetch(`${apiBase}/applications/${application.application_id}/save-draft`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ language }),
      });
      const data = await res.json();
      if (res.ok && data.success) {
        setApplication(data.application);
        setStatusMessage("Application draft saved to database.");
        loadSchemesAndDrafts();
      }
    } catch {
      setValidationError("Could not save draft.");
    }
  };

  if (!application) {
    return (
      <section aria-labelledby="scheme-section-heading">
        <div className="d-flex flex-wrap justify-content-between align-items-center gap-2 mb-3">
          <div>
            <h2 id="scheme-section-heading" className="h4 fw-bold mb-1">
              Government Scheme Application
            </h2>
            <p className="text-secondary mb-0">
              Select a scheme below to start voice-guided form filling (Demonstration Draft).
            </p>
          </div>
        </div>

        {validationError && (
          <div className="alert alert-danger" role="alert">
            {validationError}
          </div>
        )}

        <div className="row g-3 mb-4">
          {schemes.map((scheme) => (
            <div key={scheme.id} className="col-12 col-md-4">
              <div className="card h-100 shadow-sm border-0">
                <div className="card-body d-flex flex-column">
                  <div className="d-flex justify-content-between align-items-start gap-2 mb-2">
                    <h3 className="h5 fw-bold mb-0">{scheme.scheme_name}</h3>
                    <span
                      className={`badge ${
                        scheme.has_demo_form ? "text-bg-success" : "text-bg-secondary"
                      }`}
                    >
                      {scheme.has_demo_form ? "Demo Form Ready" : "Info Only"}
                    </span>
                  </div>
                  <p className="small text-secondary flex-grow-1">{scheme.description}</p>
                  <button
                    type="button"
                    className="btn btn-primary w-100 mt-2"
                    disabled={!scheme.has_demo_form}
                    onClick={() => handleStartApplication(scheme.scheme_code)}
                  >
                    {scheme.has_demo_form ? "Start Application" : "Template Coming Soon"}
                  </button>
                </div>
              </div>
            </div>
          ))}
        </div>

        {savedDrafts.length > 0 && (
          <div className="card shadow-sm border-0">
            <div className="card-body">
              <h3 className="h6 fw-bold mb-3">Resume Saved / Incomplete Drafts</h3>
              <div className="list-group">
                {savedDrafts.map((d) => (
                  <button
                    key={d.application_id}
                    type="button"
                    className="list-group-item list-group-item-action d-flex justify-content-between align-items-center"
                    onClick={() => handleResumeDraft(d.application_id)}
                  >
                    <span>
                      <strong>{d.scheme_name}</strong> — Draft #{d.application_id}
                    </span>
                    <span className="badge text-bg-info">{d.application_status}</span>
                  </button>
                ))}
              </div>
            </div>
          </div>
        )}
      </section>
    );
  }

  const progressPct = application.progress?.percent || 0;

  return (
    <section aria-labelledby="active-app-heading">
      <div className="d-flex flex-wrap justify-content-between align-items-center gap-2 mb-3">
        <div>
          <h2 id="active-app-heading" className="h4 fw-bold mb-1">
            {application.scheme_name}
          </h2>
          <span className="badge text-bg-warning me-2">DEMONSTRATION DRAFT</span>
          <span className="badge text-bg-secondary">
            ID: {application.application_id} ({application.application_status})
          </span>
        </div>
        <button
          type="button"
          className="btn btn-outline-secondary btn-sm"
          onClick={() => setApplication(null)}
        >
          Back to Schemes
        </button>
      </div>

      {/* Progress Bar */}
      <div className="mb-3">
        <div className="d-flex justify-content-between small fw-semibold mb-1">
          <span>Application Progress</span>
          <span>
            {application.progress.completed} / {application.progress.total} ({progressPct}%)
          </span>
        </div>
        <div className="progress" role="progressbar" aria-valuenow={progressPct} aria-valuemin={0} aria-valuemax={100}>
          <div className="progress-bar" style={{ width: `${progressPct}%` }} />
        </div>
      </div>

      <div className="row g-4">
        {/* Left: Voice Question & Answer */}
        <div className="col-12 col-lg-5">
          <div className="card shadow-sm border-0">
            <div className="card-body p-4">
              <h3 className="h6 fw-bold text-primary mb-2">Current Question</h3>
              <p className="fs-5 fw-semibold mb-2" lang={language}>
                {assistantPrompt || "All fields collected. Review your summary on the right."}
              </p>

              <AudioPlayer
                audioUrl={promptAudioUrl}
                autoPlay={true}
                replayLabel={labels.replayAudio}
              />

              <hr className="my-3" />

              <MicrophoneButton
                isRecording={isRecording}
                isProcessing={isProcessing}
                recordingSeconds={recordingSeconds}
                onToggleRecording={handleToggleRecording}
                labels={labels}
              />

              {/* Optional keyboard fallback for testing / noisy rooms */}
              <form onSubmit={handleTextSubmit} className="input-group mt-2">
                <input
                  type="text"
                  className="form-control"
                  value={textAnswer}
                  onChange={(e) => setTextAnswer(e.target.value)}
                  placeholder="Or type answer / 'skip' / 'back'..."
                  aria-label="Type form answer"
                />
                <button type="submit" className="btn btn-outline-primary" disabled={isProcessing}>
                  Send
                </button>
              </form>

              {recognizedAnswer && (
                <div className="alert alert-info mt-3 mb-0 py-2" lang={language}>
                  <strong>Recognized Answer:</strong> {recognizedAnswer}
                </div>
              )}

              {validationError && (
                <div className="alert alert-danger mt-3 mb-0" role="alert">
                  {validationError}
                </div>
              )}

              {statusMessage && (
                <div className="alert alert-success mt-3 mb-0" role="status">
                  {statusMessage}
                </div>
              )}
            </div>
          </div>
        </div>

        {/* Right: Collected Fields & Review / PDF */}
        <div className="col-12 col-lg-7">
          <div className="card shadow-sm border-0">
            <div className="card-body p-4">
              <div className="d-flex flex-wrap justify-content-between align-items-center gap-2 mb-3">
                <h3 className="h5 fw-bold mb-0">Collected Form Details</h3>
                {application.is_confirmed && (
                  <span className="badge text-bg-success">Confirmed by User</span>
                )}
              </div>

              <div className="table-responsive">
                <table className="table table-bordered align-middle mb-3">
                  <thead className="table-light">
                    <tr>
                      <th scope="col">Field</th>
                      <th scope="col">Value</th>
                      <th scope="col">Action</th>
                    </tr>
                  </thead>
                  <tbody>
                    {application.fields.map((f) => (
                      <tr key={f.field_name}>
                        <td className="fw-semibold">{f.label}</td>
                        <td lang={language}>
                          {editingField === f.field_name ? (
                            <div className="input-group input-group-sm">
                              <input
                                type="text"
                                className="form-control"
                                value={editValue}
                                onChange={(e) => setEditValue(e.target.value)}
                              />
                              <button
                                type="button"
                                className="btn btn-success"
                                onClick={() => handleSaveFieldEdit(f.field_name)}
                              >
                                Save
                              </button>
                              <button
                                type="button"
                                className="btn btn-secondary"
                                onClick={() => setEditingField(null)}
                              >
                                Cancel
                              </button>
                            </div>
                          ) : (
                            <span>
                              {f.field_value || (
                                <span className="text-muted">
                                  {f.validation_status === "skipped" ? "(Skipped)" : "(Pending)"}
                                </span>
                              )}
                            </span>
                          )}
                        </td>
                        <td>
                          {editingField !== f.field_name && (
                            <button
                              type="button"
                              className="btn btn-outline-secondary btn-sm"
                              onClick={() => {
                                setEditingField(f.field_name);
                                setEditValue(f.field_value || "");
                              }}
                            >
                              Edit Answer
                            </button>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="d-flex flex-wrap gap-2">
                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={!application.is_complete}
                  onClick={handleReviewConfirm}
                >
                  Review &amp; Confirm Application
                </button>
                <button
                  type="button"
                  className="btn btn-outline-primary"
                  onClick={handleSaveDraft}
                >
                  Save Draft
                </button>
                <a
                  href={`${apiBase}/applications/${application.application_id}/pdf?language=${language}`}
                  className={`btn btn-success ${!application.is_confirmed ? "disabled" : ""}`}
                  aria-disabled={!application.is_confirmed}
                  onClick={(e) => {
                    if (!application.is_confirmed) e.preventDefault();
                  }}
                >
                  Download PDF Draft
                </a>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
