import React from "react";

const LANGUAGE_OPTIONS = [
  { code: "mr", label: "मराठी (Marathi)" },
  { code: "hi", label: "हिन्दी (Hindi)" },
  { code: "en", label: "English" },
];

export default function LanguageSelector({
  selectedLanguage,
  onChange,
  label,
  disabled = false,
}) {
  return (
    <div className="d-flex flex-column gap-1">
      <label htmlFor="language-select" className="form-label fw-semibold mb-1">
        {label}
      </label>
      <select
        id="language-select"
        className="form-select form-select-lg"
        value={selectedLanguage}
        onChange={(e) => onChange(e.target.value)}
        disabled={disabled}
      >
        {LANGUAGE_OPTIONS.map((lang) => (
          <option key={lang.code} value={lang.code}>
            {lang.label}
          </option>
        ))}
      </select>
    </div>
  );
}
