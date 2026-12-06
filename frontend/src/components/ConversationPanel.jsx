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
            <div className="small fw-semibold text-secondary mb-1">
              {isUser ? recognizedLabel : assistantLabel}
            </div>
            <p className="mb-1 fs-5">{msg.text}</p>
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
