import React, { useEffect, useRef } from "react";
import AudioPlayer from "./AudioPlayer.jsx";

export default function ConversationPanel({
  messages,
  emptyText,
  recognizedLabel,
  assistantLabel,
  replayLabel,
  latestAudioId,
}) {
  const bottomRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages.length]);

  if (!messages.length) {
    return (
      <div className="text-center text-secondary py-4 px-3 border rounded bg-light">
        <p className="mb-0">{emptyText}</p>
      </div>
    );
  }

  return (
    <div className="conversation-list border rounded bg-light">
      {messages.map((msg) => {
        const isUser = msg.role === "user";
        return (
          <div
            key={msg.id}
            lang={msg.language}
            className={`chat-bubble ${
              isUser ? "chat-bubble-user" : "chat-bubble-assistant"
            }`}
          >
            <div className="small fw-semibold text-secondary mb-1 d-flex flex-wrap align-items-center gap-2">
              <span>{isUser ? recognizedLabel : assistantLabel}</span>
              {!isUser && msg.intent && (
                <span
                  className={`badge ${
                    msg.intent === "unknown" ? "text-bg-warning" : "text-bg-info"
                  }`}
                >
                  Intent: {msg.intent}
                  {typeof msg.intentConfidence === "number"
                    ? ` (${Math.round(msg.intentConfidence * 100)}%)`
                    : ""}
                </span>
              )}
            </div>
            <p className="mb-1 fs-5">{msg.text}</p>
            {!isUser && Array.isArray(msg.entities) && msg.entities.length > 0 && (
              <div className="d-flex flex-wrap gap-1 mb-2">
                {msg.entities.map((ent, i) => (
                  <span key={i} className="badge text-bg-light border text-dark">
                    {ent.entity_type}: {ent.canonical_value}
                  </span>
                ))}
              </div>
            )}
            {!isUser && (msg.audioUrl || msg.ttsError) && (
              <AudioPlayer
                audioUrl={msg.audioUrl}
                autoPlay={msg.id === latestAudioId}
                replayLabel={replayLabel}
                ttsError={msg.ttsError}
              />
            )}
          </div>
        );
      })}
      <div ref={bottomRef} />
    </div>
  );
}
