import React, { useState, useEffect } from "react";

const API_BASE = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

const boxStyle = {
  width: "100%",
  maxWidth: 420,
  background: "white",
  padding: "1.5rem",
  borderRadius: 8,
  boxShadow: "0 2px 6px rgba(0,0,0,0.06)"
};

const inputStyle = {
  width: "100%",
  padding: "0.5rem",
  marginBottom: "0.75rem",
  borderRadius: 4,
  border: "1px solid #ccc",
  fontSize: "1rem",
  boxSizing: "border-box"
};

const btnStyle = (loading) => ({
  padding: "0.5rem 1rem",
  borderRadius: 4,
  border: "none",
  background: "#2563eb",
  color: "white",
  fontSize: "0.95rem",
  cursor: loading ? "default" : "pointer",
  opacity: loading ? 0.7 : 1,
  width: "100%"
});

function AuthScreen({ onAuth }) {
  const [mode, setMode] = useState("register"); // "register" | "login"
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const submit = async (e) => {
    e.preventDefault();
    if (!email.trim() || !password) return;
    setLoading(true);
    setError("");
    try {
      const url = mode === "register" ? `${API_BASE}/auth/register` : `${API_BASE}/auth/login`;
      const res = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ email: email.trim(), password })
      });
      const data = await res.json();
      if (!res.ok) {
        setError(data.detail || data.message || "Request failed");
        return;
      }
      if (data.access_token) {
        onAuth(data.access_token);
      } else {
        setError("No token received");
      }
    } catch (e) {
      setError(`Network error: ${e.message}`);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={boxStyle}>
      <h2 style={{ marginTop: 0, marginBottom: "1rem" }}>
        {mode === "register" ? "Create account" : "Sign in"}
      </h2>
      <form onSubmit={submit}>
        <input
          type="email"
          placeholder="Email"
          value={email}
          onChange={(e) => setEmail(e.target.value)}
          style={inputStyle}
          autoComplete="email"
          required
        />
        <input
          type="password"
          placeholder="Password"
          value={password}
          onChange={(e) => setPassword(e.target.value)}
          style={inputStyle}
          autoComplete={mode === "register" ? "new-password" : "current-password"}
          required
        />
        <button type="submit" disabled={loading} style={btnStyle(loading)}>
          {loading ? "..." : mode === "register" ? "Register" : "Log in"}
        </button>
      </form>
      {error && (
        <div style={{ marginTop: "0.75rem", color: "#b91c1c", fontSize: "0.9rem" }}>
          {error}
        </div>
      )}
      <button
        type="button"
        onClick={() => { setMode(mode === "register" ? "login" : "register"); setError(""); }}
        style={{
          marginTop: "1rem",
          background: "none",
          border: "none",
          color: "#2563eb",
          cursor: "pointer",
          fontSize: "0.9rem",
          padding: 0
        }}
      >
        {mode === "register" ? "Already have an account? Log in" : "Need an account? Register"}
      </button>
    </div>
  );
}

const confidenceColors = {
  high: "#059669",
  medium: "#d97706",
  low: "#dc2626"
};

function App() {
  const [token, setToken] = useState(() => localStorage.getItem("rag_token") || "");
  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState("");
  const [citations, setCitations] = useState([]);
  const [confidence, setConfidence] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    if (token) localStorage.setItem("rag_token", token);
    else localStorage.removeItem("rag_token");
  }, [token]);

  const handleAsk = async () => {
    if (!question.trim() || !token) return;
    setLoading(true);
    setError("");
    setAnswer("");
    setCitations([]);
    setConfidence(null);
    try {
      const res = await fetch(
        `${API_BASE}/ask?question=${encodeURIComponent(question)}`,
        { headers: { Authorization: `Bearer ${token}` } }
      );
      const data = await res.json();
      if (res.status === 401) {
        setToken("");
        setError("Session expired. Please log in again.");
        return;
      }
      if (!res.ok) {
        setError(data.error || data.detail || "Request failed");
      } else {
        setAnswer(data.response || "");
        setCitations(data.citations || []);
        setConfidence(data.confidence || null);
      }
    } catch (e) {
      setError(`Network error: ${e.message}`);
    } finally {
      setLoading(false);
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === "Enter") handleAsk();
  };

  if (!token) {
    return (
      <div
        style={{
          minHeight: "100vh",
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          background: "#f5f5f5",
          fontFamily: 'system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif'
        }}
      >
        <AuthScreen onAuth={setToken} />
      </div>
    );
  }

  return (
    <div
      style={{
        minHeight: "100vh",
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        background: "#f5f5f5",
        fontFamily: 'system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif'
      }}
    >
      <div style={boxStyle}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "1rem" }}>
          <h2 style={{ margin: 0 }}>Ask LLM</h2>
          <button
            onClick={() => setToken("")}
            style={{
              padding: "0.25rem 0.5rem",
              fontSize: "0.85rem",
              background: "#e5e7eb",
              border: "none",
              borderRadius: 4,
              cursor: "pointer"
            }}
          >
            Log out
          </button>
        </div>
        <input
          type="text"
          placeholder="Type your question..."
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={handleKeyDown}
          style={{ ...inputStyle, maxWidth: 600 }}
        />
        <button onClick={handleAsk} disabled={loading} style={btnStyle(loading)}>
          {loading ? "Asking..." : "Ask"}
        </button>
        {error && (
          <div style={{ marginTop: "0.75rem", color: "#b91c1c", fontSize: "0.9rem" }}>{error}</div>
        )}
        {answer && (
          <div
            style={{
              marginTop: "1rem",
              padding: "0.75rem",
              background: "#f9fafb",
              borderRadius: 4,
              border: "1px solid #e5e7eb",
              whiteSpace: "pre-wrap"
            }}
          >
            <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", marginBottom: confidence ? "0.5rem" : 0 }}>
              {confidence && (
                <span
                  style={{
                    fontSize: "0.75rem",
                    fontWeight: 600,
                    textTransform: "uppercase",
                    color: confidenceColors[confidence] || "#6b7280",
                    padding: "0.15rem 0.4rem",
                    borderRadius: 4,
                    background: `${confidenceColors[confidence] || "#6b7280"}20`
                  }}
                >
                  {confidence} confidence
                </span>
              )}
            </div>
            {answer}
            {citations && citations.length > 0 && (
              <div style={{ marginTop: "1rem", paddingTop: "0.75rem", borderTop: "1px solid #e5e7eb" }}>
                <div style={{ fontSize: "0.8rem", fontWeight: 600, color: "#4b5563", marginBottom: "0.5rem" }}>
                  Citations
                </div>
                <ul style={{ margin: 0, paddingLeft: "1.25rem", fontSize: "0.9rem", color: "#374151" }}>
                  {citations.map((cite, i) => (
                    <li key={i} style={{ marginBottom: "0.35rem" }}>
                      <em style={{ color: "#6b7280" }}>{cite}</em>
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

export default App;

