"use client";

import { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

interface ChatMessage {
  role: "user" | "assistant";
  content: string;
  thinking: string;
  thinkingMs: number | null;
  error?: string;
}

type StreamEvent =
  | { type: "thinking"; text: string }
  | { type: "content"; text: string }
  | { type: "done" }
  | { type: "error"; message: string };

const MODEL_LABEL = "gemma4:12b";

// mirrors THINK_EFFORTS in lib/ollama.ts minus "none"; kept local so the
// client bundle doesn't pull in LangChain
const EFFORTS = ["low", "medium", "high", "max"] as const;
type Effort = (typeof EFFORTS)[number];

export default function Home() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [think, setThink] = useState(true);
  const [effort, setEffort] = useState<Effort>("medium");
  const [streaming, setStreaming] = useState(false);
  const [expanded, setExpanded] = useState<Record<number, boolean>>({});
  const abortRef = useRef<AbortController | null>(null);
  const bottomRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ block: "end" });
  }, [messages]);

  function patchLast(patch: (m: ChatMessage) => ChatMessage) {
    setMessages((prev) => {
      const next = [...prev];
      next[next.length - 1] = patch(next[next.length - 1]);
      return next;
    });
  }

  async function send() {
    const question = input.trim();
    if (!question || streaming) return;

    const outgoing = [
      ...messages.map(({ role, content }) => ({ role, content })),
      { role: "user" as const, content: question },
    ];
    setMessages((prev) => [
      ...prev,
      {
        role: "user",
        content: question,
        thinking: "",
        thinkingMs: null,
      },
      { role: "assistant", content: "", thinking: "", thinkingMs: null },
    ]);
    setInput("");
    setStreaming(true);

    const controller = new AbortController();
    abortRef.current = controller;
    let thinkStart: number | null = null;
    let thinkingClosed = false;

    const closeThinking = () => {
      if (thinkStart !== null && !thinkingClosed) {
        thinkingClosed = true;
        const ms = Date.now() - thinkStart;
        patchLast((m) => ({ ...m, thinkingMs: ms }));
      }
    };

    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          messages: outgoing,
          effort: think ? effort : "none",
        }),
        signal: controller.signal,
      });
      if (!res.ok || !res.body) {
        throw new Error(`request failed (${res.status})`);
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() ?? "";
        for (const line of lines) {
          if (!line.trim()) continue;
          const event: StreamEvent = JSON.parse(line);
          if (event.type === "thinking") {
            thinkStart ??= Date.now();
            patchLast((m) => ({ ...m, thinking: m.thinking + event.text }));
          } else if (event.type === "content") {
            closeThinking();
            patchLast((m) => ({ ...m, content: m.content + event.text }));
          } else if (event.type === "error") {
            closeThinking();
            patchLast((m) => ({ ...m, error: event.message }));
          }
        }
      }
      closeThinking();
    } catch (err) {
      closeThinking();
      if (!controller.signal.aborted) {
        patchLast((m) => ({
          ...m,
          error:
            err instanceof Error
              ? err.message
              : "could not reach the local model",
        }));
      }
    } finally {
      abortRef.current = null;
      setStreaming(false);
    }
  }

  function stop() {
    abortRef.current?.abort();
  }

  function onKeyDown(e: React.KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      send();
    }
  }

  function autoGrow() {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 160)}px`;
  }

  const lastIndex = messages.length - 1;

  return (
    <div className="flex flex-col h-dvh">
      <header className="app-header">
        <div className="mx-auto w-full max-w-2xl px-5 py-3 flex items-center justify-between">
          <span className="font-semibold tracking-tight">local chat</span>
          <span className="meta-label">{MODEL_LABEL} · ollama</span>
        </div>
      </header>

      <main className="flex-1 overflow-y-auto">
        <div className="mx-auto w-full max-w-2xl px-5 py-8 flex flex-col gap-8">
          {messages.length === 0 && (
            <p className="text-[15px]" style={{ color: "var(--ink-soft)" }}>
              Ask something. With{" "}
              <span className="mono text-[13px]">think</span> on, the model
              reasons before it answers and the trace streams in amber. Turn it
              off for direct answers.
            </p>
          )}

          {messages.map((msg, i) =>
            msg.role === "user" ? (
              <div key={i} className="entry-user">
                <span className="marker">›</span>
                <span className="entry-answer">{msg.content}</span>
              </div>
            ) : (
              <div key={i} className="flex flex-col gap-3">
                {msg.thinking && (
                  <ThinkingTrace
                    text={msg.thinking}
                    ms={msg.thinkingMs}
                    live={
                      streaming && i === lastIndex && msg.thinkingMs === null
                    }
                    expanded={expanded[i] ?? false}
                    onToggle={() =>
                      setExpanded((prev) => ({
                        ...prev,
                        [i]: !(prev[i] ?? false),
                      }))
                    }
                  />
                )}
                {(msg.content ||
                  (!msg.thinking && streaming && i === lastIndex)) && (
                  <div
                    className={`md ${
                      streaming && i === lastIndex && !msg.error
                        ? "cursor"
                        : ""
                    }`}
                  >
                    <ReactMarkdown remarkPlugins={[remarkGfm]}>
                      {msg.content}
                    </ReactMarkdown>
                  </div>
                )}
                {msg.error && (
                  <div className="error-note">
                    error: {msg.error} — is Ollama running on localhost:11434?
                  </div>
                )}
              </div>
            ),
          )}
          <div ref={bottomRef} />
        </div>
      </main>

      <footer className="pb-5 pt-2">
        <div className="mx-auto w-full max-w-2xl px-5 flex flex-col gap-2">
          <div className="composer px-4 py-3 flex items-end gap-3">
            <textarea
              ref={textareaRef}
              rows={1}
              value={input}
              placeholder={
                think ? "Ask, and watch it think…" : "Ask for a direct answer…"
              }
              onChange={(e) => setInput(e.target.value)}
              onInput={autoGrow}
              onKeyDown={onKeyDown}
              aria-label="Message"
            />
            {streaming ? (
              <button className="send-btn stop" onClick={stop}>
                stop
              </button>
            ) : (
              <button
                className="send-btn"
                onClick={send}
                disabled={!input.trim()}
              >
                send
              </button>
            )}
          </div>
          <div className="flex items-center justify-between px-1">
            <div className="flex items-center gap-4">
              <button
                type="button"
                role="switch"
                aria-checked={think}
                className="think-switch"
                onClick={() => setThink((t) => !t)}
              >
                <span className="track">
                  <span className="knob" />
                </span>
                <span className="switch-label">think</span>
              </button>
              {think && (
                <div
                  className="effort-group"
                  role="radiogroup"
                  aria-label="Thinking effort"
                >
                  {EFFORTS.map((e) => (
                    <button
                      key={e}
                      type="button"
                      role="radio"
                      aria-checked={effort === e}
                      className={`effort-opt ${effort === e ? "active" : ""}`}
                      onClick={() => setEffort(e)}
                    >
                      {e}
                    </button>
                  ))}
                </div>
              )}
            </div>
            <span className="meta-label">enter to send</span>
          </div>
        </div>
      </footer>
    </div>
  );
}

function ThinkingTrace({
  text,
  ms,
  live,
  expanded,
  onToggle,
}: {
  text: string;
  ms: number | null;
  live: boolean;
  expanded: boolean;
  onToggle: () => void;
}) {
  const open = live || expanded;
  return (
    <div className={`trace ${live ? "live" : ""}`}>
      <button className="trace-toggle" onClick={onToggle} disabled={live}>
        <span>
          {live ? "thinking…" : `thought for ${((ms ?? 0) / 1000).toFixed(1)} s`}
        </span>
        {!live && <span>{expanded ? "▾" : "▸"}</span>}
      </button>
      {open && (
        <div className="trace-body md">
          <ReactMarkdown remarkPlugins={[remarkGfm]}>{text}</ReactMarkdown>
        </div>
      )}
    </div>
  );
}
