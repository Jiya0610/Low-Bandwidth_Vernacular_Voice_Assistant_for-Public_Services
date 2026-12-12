import React, { useCallback, useEffect, useRef, useState } from "react";
import AudioPlayer from "./components/AudioPlayer.jsx";
import ConversationPanel from "./components/ConversationPanel.jsx";
import LanguageSelector from "./components/LanguageSelector.jsx";
import MicrophoneButton from "./components/MicrophoneButton.jsx";
import SchemeApplicationPanel from "./components/SchemeApplicationPanel.jsx";
import { UI_STRINGS } from "./i18n/uiStrings.js";

const API_BASE = import.meta.env.VITE_API_BASE_URL || "/api";

function getSupportedRecorderMimeType() {
  if (typeof MediaRecorder === "undefined") return "";
  const candidates = ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus", "audio/mp4"];
  return candidates.find((type) => MediaRecorder.isTypeSupported(type)) || "";
}

export default function App() {
  const [language, setLanguage] = useState("mr");
  const [activeTab, setActiveTab] = useState("assistant");
  const [sessionId, setSessionId] = useState("");
  const [welcomeText, setWelcomeText] = useState("");
  const [welcomeAudioUrl, setWelcomeAudioUrl] = useState(null);
  const [welcomeTtsError, setWelcomeTtsError] = useState(null);
  const [messages, setMessages] = useState([]);
  const [latestAudioId, setLatestAudioId] = useState(null);

  const [isRecording, setIsRecording] = useState(false);
  const [isProcessing, setIsProcessing] = useState(false);
  const [recordingSeconds, setRecordingSeconds] = useState(0);
  const [errorBanner, setErrorBanner] = useState(null);

  const [browserOnline, setBrowserOnline] = useState(
    typeof navigator !== "undefined" ? navigator.onLine : true
  );
  const [health, setHealth] = useState(null);

  const mediaRecorderRef = useRef(null);
  const mediaStreamRef = useRef(null);
  const audioChunksRef = useRef([]);
  const timerRef = useRef(null);

  const labels = UI_STRINGS[language] || UI_STRINGS.en;

  // Keep <html lang="..."> synchronized with selected language
  useEffect(() => {
    document.documentElement.lang = language;
  }, [language]);

  // Monitor browser online/offline events
  useEffect(() => {
    const onOnline = () => setBrowserOnline(true);
    const onOffline = () => setBrowserOnline(false);
    window.addEventListener("online", onOnline);
    window.addEventListener("offline", onOffline);
    return () => {
      window.removeEventListener("online", onOnline);
      window.removeEventListener("offline", onOffline);
    };
  }, []);

  const fetchHealth = useCallback(async () => {
    try {
      const res = await fetch(`${API_BASE}/health`);
      if (res.ok) {
        const data = await res.json();
        setHealth(data);
      }
    } catch {
      setHealth(null);
    }
  }, []);

  const fetchWelcome = useCallback(
    async (langCode, currentSessionId) => {
      try {
        const res = await fetch(`${API_BASE}/welcome`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            language: langCode,
            session_id: currentSessionId || undefined,
          }),
        });
        const data = await res.json();
        if (res.ok) {
          if (data.session_id) setSessionId(data.session_id);
          setWelcomeText(data.welcome_text || "");
          setWelcomeAudioUrl(data.audio_url || null);
          setWelcomeTtsError(data.tts?.success ? null : data.tts?.error || null);
        }
      } catch {
        setWelcomeText("");
        setWelcomeAudioUrl(null);
      }
    },
    []
  );

  useEffect(() => {
    fetchHealth();
  }, [fetchHealth]);

  useEffect(() => {
    fetchWelcome(language, sessionId);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [language]);

  // Cleanup active media tracks on unmount
  useEffect(() => {
    return () => {
      if (timerRef.current) clearInterval(timerRef.current);
      if (mediaStreamRef.current) {
        mediaStreamRef.current.getTracks().forEach((t) => t.stop());
      }
    };
  }, []);

  const stopRecordingTracks = () => {
    if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
    if (mediaStreamRef.current) {
      mediaStreamRef.current.getTracks().forEach((track) => track.stop());
      mediaStreamRef.current = null;
    }
  };

  const sendAudioToBackend = async (audioBlob, ext) => {
    setIsProcessing(true);
    setErrorBanner(null);
    try {
      const formData = new FormData();
      formData.append("audio", audioBlob, `voice_input.${ext}`);
      formData.append("language", language);
      if (sessionId) {
        formData.append("session_id", sessionId);
      }

      const res = await fetch(`${API_BASE}/voice/interact`, {
        method: "POST",
        body: formData,
      });
      const data = await res.json();

      if (data.session_id) setSessionId(data.session_id);

      if (!data.success) {
        setErrorBanner(
          data.error_message || "Could not understand your speech. Please retry."
        );
        if (data.assistant_text) {
          const retryId = `retry-${Date.now()}`;
          setMessages((prev) => [
            ...prev,
            {
              id: retryId,
              role: "assistant",
              language,
              text: data.assistant_text,
              audioUrl: data.audio_url || null,
              ttsError: null,
            },
          ]);
          if (data.audio_url) setLatestAudioId(retryId);
        }
        return;
      }

      const userMsgId = `user-${Date.now()}`;
      const assistantMsgId = `assistant-${Date.now() + 1}`;
      setMessages((prev) => [
        ...prev,
        {
          id: userMsgId,
          role: "user",
          language,
          text: data.recognized_text,
        },
        {
          id: assistantMsgId,
          role: "assistant",
          language,
          text: data.assistant_text,
          intent: data.intent || null,
          intentConfidence: data.intent_confidence ?? null,
          entities: data.entities?.entities || [],
          needsRetry: Boolean(data.needs_retry),
          audioUrl: data.audio_url || null,
          ttsError: data.tts?.success ? null : data.tts?.error || null,
        },
      ]);
      if (data.audio_url) setLatestAudioId(assistantMsgId);
    } catch {
      setErrorBanner(
        "Unable to reach the voice backend server. Please verify the Flask server is running on port 5000."
      );
    } finally {
      setIsProcessing(false);
    }
  };

  const startRecording = async () => {
    setErrorBanner(null);
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setErrorBanner("Microphone recording is not supported in this browser.");
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
      mediaStreamRef.current = stream;

      const mimeType = getSupportedRecorderMimeType();
      const recorder = mimeType
        ? new MediaRecorder(stream, { mimeType })
        : new MediaRecorder(stream);

      audioChunksRef.current = [];
      recorder.ondataavailable = (event) => {
        if (event.data && event.data.size > 0) {
          audioChunksRef.current.push(event.data);
        }
      };

      recorder.onstop = async () => {
        stopRecordingTracks();
        const usedType = recorder.mimeType || mimeType || "audio/webm";
        const ext = usedType.includes("ogg")
          ? "ogg"
          : usedType.includes("mp4")
          ? "mp4"
          : "webm";
        const blob = new Blob(audioChunksRef.current, { type: usedType });
        await sendAudioToBackend(blob, ext);
      };

      mediaRecorderRef.current = recorder;
      recorder.start();
      setIsRecording(true);
      setRecordingSeconds(0);
      timerRef.current = setInterval(() => {
        setRecordingSeconds((sec) => sec + 1);
      }, 1000);
    } catch {
      stopRecordingTracks();
      setErrorBanner(
        "Microphone access was denied or no microphone was found. Please allow microphone permission and retry."
      );
    }
  };

  const stopRecording = () => {
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== "inactive") {
      mediaRecorderRef.current.stop();
    }
    setIsRecording(false);
  };

  const handleToggleRecording = () => {
    if (isRecording) {
      stopRecording();
    } else {
      startRecording();
    }
  };

  const handleClearConversation = async () => {
    setMessages([]);
    setErrorBanner(null);
    setLatestAudioId(null);
    if (sessionId) {
      try {
        await fetch(`${API_BASE}/conversation/clear`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ session_id: sessionId }),
        });
      } catch {
        // Ignore network errors when clearing local UI state
      }
    }
  };

  const handleRetry = () => {
    setErrorBanner(null);
    if (!isRecording && !isProcessing) {
      startRecording();
    }
  };

  const isInternetConnected = health ? health.internet_online : browserOnline;
  const fullOfflineReady = health?.full_offline_ready === true;
  const sttModeLabel = health?.stt?.mode === "offline_local"
    ? `STT: ${health.stt.active_engine} (Local Offline)`
    : health?.stt?.mode === "online_fallback"
    ? `STT: ${health.stt.active_engine} (Online Fallback)`
    : "STT: Setup Required";

  const currentLangTts = health?.tts?.per_language?.[language];
  const ttsModeLabel = currentLangTts
    ? `TTS (${language.toUpperCase()}): ${currentLangTts.engine} (${
        currentLangTts.offline ? "Local Offline" : currentLangTts.mode === "online_fallback" ? "Online Fallback" : "Unavailable"
      })`
    : "TTS: Checking...";

  return (
    <div className="min-vh-100 d-flex flex-column">
      <a href="#main-content" className="skip-link">
        Skip to main content
      </a>

      <header className="app-header shadow-sm">
        <div className="container">
          <div className="d-flex flex-column flex-md-row justify-content-between align-items-md-center gap-3">
            <div>
              <h1 className="h3 fw-bold mb-1">{labels.projectTitle}</h1>
              <p className="mb-0 opacity-75">{labels.subtitle}</p>
            </div>

            <div className="status-toolbar">
              <span
                className={`badge rounded-pill px-3 py-2 ${
                  isInternetConnected ? "text-bg-success" : "text-bg-warning"
                }`}
              >
                {isInternetConnected ? "Internet: Online" : "Internet: Offline"}
              </span>
              <span
                className={`badge rounded-pill px-3 py-2 ${
                  fullOfflineReady ? "text-bg-info" : "text-bg-light text-dark"
                }`}
              >
                {fullOfflineReady ? "Full Offline Mode Ready" : "Hybrid / Fallback Mode"}
              </span>
            </div>
          </div>
        </div>
      </header>

      <main id="main-content" tabIndex={-1} className="container my-4 flex-grow-1">
        <ul className="nav nav-pills mb-4" role="tablist">
          <li className="nav-item" role="presentation">
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "assistant"}
              className={`nav-link ${activeTab === "assistant" ? "active" : ""}`}
              onClick={() => setActiveTab("assistant")}
            >
              Voice Assistant
            </button>
          </li>
          <li className="nav-item" role="presentation">
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "application"}
              className={`nav-link ${activeTab === "application" ? "active" : ""}`}
              onClick={() => setActiveTab("application")}
            >
              Government Scheme Application
            </button>
          </li>
        </ul>

        {activeTab === "application" ? (
          <SchemeApplicationPanel apiBase={API_BASE} language={language} labels={labels} />
        ) : (
        <div className="row g-4">
          {/* Left Column: Controls & Instructions */}
          <div className="col-12 col-lg-5">
            <div className="card shadow-sm border-0 mb-4">
              <div className="card-body p-4">
                <LanguageSelector
                  selectedLanguage={language}
                  onChange={setLanguage}
                  label={labels.languageLabel}
                  disabled={isRecording || isProcessing}
                />

                {welcomeText && (
                  <div className="alert alert-primary mt-3 mb-0" lang={language}>
                    <p className="mb-2 fw-medium">{welcomeText}</p>
                    <AudioPlayer
                      audioUrl={welcomeAudioUrl}
                      autoPlay={false}
                      replayLabel={labels.playWelcome}
                      ttsError={welcomeTtsError}
                    />
                  </div>
                )}

                <hr className="my-4" />

                <MicrophoneButton
                  isRecording={isRecording}
                  isProcessing={isProcessing}
                  recordingSeconds={recordingSeconds}
                  onToggleRecording={handleToggleRecording}
                  labels={labels}
                />

                {errorBanner && (
                  <div className="alert alert-danger mt-3" role="alert">
                    {errorBanner}
                  </div>
                )}

                <div className="d-flex flex-wrap justify-content-center gap-2 mt-3">
                  <button
                    type="button"
                    className="btn btn-outline-secondary"
                    onClick={handleRetry}
                    disabled={isRecording || isProcessing}
                  >
                    {labels.retryButton}
                  </button>
                  <button
                    type="button"
                    className="btn btn-outline-danger"
                    onClick={handleClearConversation}
                    disabled={isRecording || isProcessing || messages.length === 0}
                  >
                    {labels.clearButton}
                  </button>
                </div>
              </div>
            </div>

            {/* First-Time User Instructions */}
            <div className="card shadow-sm border-0">
              <div className="card-body p-4" lang={language}>
                <h2 className="h5 fw-bold mb-3">{labels.instructionsTitle}</h2>
                <div>
                  {labels.instructions.map((step, idx) => (
                    <div key={idx} className="instruction-step">
                      <span className="step-badge" aria-hidden="true">
                        {idx + 1}
                      </span>
                      <p className="mb-0">{step}</p>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>

          {/* Right Column: Conversation & Engine Status */}
          <div className="col-12 col-lg-7">
            <div className="card shadow-sm border-0 h-100">
              <div className="card-body p-4 d-flex flex-column">
                <div className="d-flex flex-wrap justify-content-between align-items-center gap-2 mb-3">
                  <h2 className="h5 fw-bold mb-0">Conversation</h2>
                  <div className="d-flex flex-wrap gap-2 small">
                    <span className="badge text-bg-secondary">{sttModeLabel}</span>
                    <span className="badge text-bg-secondary">{ttsModeLabel}</span>
                  </div>
                </div>

                <ConversationPanel
                  messages={messages}
                  emptyText={labels.emptyConversation}
                  recognizedLabel={labels.recognizedLabel}
                  assistantLabel={labels.assistantLabel}
                  replayLabel={labels.replayAudio}
                  latestAudioId={latestAudioId}
                />
              </div>
            </div>
          </div>
        </div>
        )}
      </main>

      <footer className="bg-white border-top py-3 mt-auto">
        <div className="container d-flex flex-wrap justify-content-between gap-2 small text-secondary">
          <span>Objective 1: Multilingual Voice Interaction (Marathi, Hindi, English)</span>
          <span>Modular Speech &amp; NLP Pipeline</span>
        </div>
      </footer>
    </div>
  );
}
