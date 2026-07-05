# How the think/no-think toggle works

The challenge: toggle thinking for `gemma4:12b` on local Ollama, visualize the
thinking tokens, and do it all through Ollama's **OpenAI-compatible endpoint**
(`/v1/chat/completions`) — not the native `/api/chat` API. This document walks
through the approaches considered, the experiments run against the local
server, and what actually shipped.

## The three candidate approaches

Going in, there were three plausible ways to get a non-thinking variant:

### A. Duplicate the model with a tampered template (rejected without trying)

The idea: `ollama show gemma4:12b --modelfile`, edit the chat template so the
model never opens a thinking block (or gets an empty `<think></think>`
pre-seeded, the way people forced "no-think" on early DeepSeek-R1 and Qwen3
builds), and `ollama create gemma4-nothink` from it. The app would then toggle
by **switching model names**.

This was the fallback plan, and it was never needed. It also has real costs
that made it a last resort:

- Two model entries to maintain; every upstream re-pull needs the template
  hack re-applied.
- Template-level suppression fights the model's training instead of using the
  official switch; Gemma-family thinking control is handled by Ollama's
  renderer, and hand-editing that template is fragile.
- The toggle stops being a request parameter and becomes infrastructure state
  — the worst place for a per-message UI switch to live.

### B. Native Ollama API `think` parameter (verified, but not what we want)

Ollama's native `/api/chat` has first-class thinking control. Both directions
were verified against the local server (Ollama 0.30.11):

```bash
curl http://localhost:11434/api/chat -d '{
  "model": "gemma4:12b",
  "messages": [{"role":"user","content":"What is 17*23? Answer briefly."}],
  "think": true, "stream": false }'
# → message.thinking = "The user wants to know the product of 17 and 23…"
#   message.content  = "391"

# with "think": false
# → no thinking field at all, message.content = "17 * 23 = 391"
#   (12 eval tokens instead of 147 — thinking is genuinely off, not hidden)
```

Clean separation (`message.thinking` vs `message.content`), explicit on/off.
But it's the Ollama-specific API, and the whole point was to stay on the
OpenAI-compatible surface so the app could be pointed at any OpenAI-style
backend later.

### C. OpenAI-compatible endpoint with `reasoning_effort` (what shipped)

This was the open question: older Ollama versions (a GitHub issue from
Ollama 0.20 reported Gemma 4 responses arriving with empty `content` and
everything stuck in a `reasoning` field, with no way to pass `think: false`)
made the OpenAI endpoint look like a dead end. It isn't anymore. Since the
0.30.x line, `/v1/chat/completions` accepts the OpenAI `reasoning_effort`
parameter — including the value `"none"`, which Ollama added specifically for
disabling thinking.

Verified against the local server:

```bash
# Default (no reasoning field): thinking AUTO-ENABLES for capable models.
curl http://localhost:11434/v1/chat/completions -d '{
  "model": "gemma4:12b",
  "messages": [{"role":"user","content":"What is 17*23? Answer briefly."}] }'
# → choices[0].message.content   = "391"
#   choices[0].message.reasoning = "The user wants to know the result…"

# reasoning_effort "none": thinking fully OFF.
curl http://localhost:11434/v1/chat/completions -d '{
  "model": "gemma4:12b", "reasoning_effort": "none",
  "messages": [{"role":"user","content":"What is 17*23? Answer briefly."}] }'
# → content = "17 * 23 = 391", no reasoning field, 12 completion tokens
```

Streaming behaves the same way: thinking tokens arrive as
`choices[0].delta.reasoning` (with `delta.content` empty), then the answer
arrives as `delta.content`. Accepted effort values are `"none"`, `"low"`,
`"medium"`, `"high"`, `"max"`; omitting the parameter means auto-on.

So the toggle needs **no template surgery and no model duplication** — it's
one request parameter on the endpoint we wanted to use anyway:

| think switch | request parameter                                       | result                              |
| ------------ | ------------------------------------------------------- | ----------------------------------- |
| on           | `reasoning_effort: <selected>` (low/medium/high/max)    | `delta.reasoning` + `delta.content` |
| off          | `reasoning_effort: none`                                | `delta.content` only                |

Two caveats worth knowing:

- `reasoning_effort` here is Ollama's extension of OpenAI's parameter (OpenAI
  itself has no `"none"`, and returns reasoning only via the Responses API).
  The `delta.reasoning` response field is likewise non-standard — OpenAI
  never returns raw reasoning text on chat completions.
- The native `think: true/false` parameter is **ignored** on `/v1/...`;
  `reasoning_effort` is the only control that works there.

## The LangChain part: two real gotchas

The server uses LangChain JS v1 (`@langchain/openai` 1.5.3) with the client
pointed at Ollama:

```ts
new ChatOpenAI({
  model: "gemma4:12b",
  apiKey: "ollama", // required by the SDK, ignored by Ollama
  configuration: { baseURL: "http://localhost:11434/v1" },
  modelKwargs: { reasoning_effort: think ? "medium" : "none" },
});
```

(`modelKwargs` instead of the typed `reasoningEffort` field because `"none"`
is outside OpenAI's type union — it must bypass the SDK's typing.)

**Gotcha 1: LangChain silently drops Ollama's thinking tokens.** The first
streaming test produced 41 chunks and *zero* thinking text — the toggle
worked, but the trace was gone. LangChain's chat-completions converter only
maps the DeepSeek-style field:

```js
// @langchain/openai dist/converters/completions.js
if (delta.reasoning_content !== undefined)
  additional_kwargs.reasoning_content = delta.reasoning_content;
```

Ollama names the field `delta.reasoning`, so it falls through and is
discarded. The fix is a small subclass that remaps it (same pattern
`@langchain/deepseek` uses for `reasoning_content`):

```ts
class ChatOllamaOpenAI extends ChatOpenAICompletions {
  protected override _convertCompletionsDeltaToBaseMessageChunk(delta, raw, role) {
    const chunk = super._convertCompletionsDeltaToBaseMessageChunk(delta, raw, role);
    if (typeof delta.reasoning === "string" && delta.reasoning.length > 0) {
      chunk.additional_kwargs.reasoning_content = delta.reasoning;
    }
    return chunk;
  }
}
```

**Gotcha 2: subclass `ChatOpenAICompletions`, not `ChatOpenAI`.** The first
version of that override extended `ChatOpenAI` and never ran. In LangChain v1,
`ChatOpenAI` is a facade that constructs internal `ChatOpenAICompletions` and
`ChatOpenAIResponses` instances and delegates every call to them — a method
override on the facade is invisible to the delegate doing the actual delta
conversion. Extending the exported `ChatOpenAICompletions` (itself a complete
chat model) puts the override in the real code path. After that, thinking
streams through `chunk.additional_kwargs.reasoning_content` and the answer
through `chunk.content`.

## End-to-end flow

```
UI think switch
  → POST /api/chat { messages, think }
    → ChatOllamaOpenAI, modelKwargs.reasoning_effort = think ? "medium" : "none"
      → Ollama /v1/chat/completions (SSE)
        delta.reasoning  → NDJSON {type:"thinking", text}
        delta.content    → NDJSON {type:"content",  text}
  ← client renders thinking into the live amber trace,
    stamps the duration when the first content token arrives,
    then collapses the trace to "thought for X s"
```

Files: `lib/ollama.ts` (subclass + factory), `app/api/chat/route.ts`
(NDJSON streaming route), `app/page.tsx` (UI).

## Summary of results

| Approach                                     | Tried?              | Result                                                                          |
| -------------------------------------------- | ------------------- | ------------------------------------------------------------------------------- |
| Tampered template / duplicate model          | No — fallback only  | Unnecessary; per-request parameter exists. Would cost maintenance and fragility. |
| Native `/api/chat` with `think`              | Yes — verified      | Works perfectly, but not the OpenAI-compatible surface we wanted.                |
| `/v1/chat/completions` + `reasoning_effort`  | Yes — **shipped**   | `"none"` disables, other levels enable; thinking streams in `delta.reasoning`.   |
| Plain `ChatOpenAI` over that endpoint        | Yes — failed        | Toggle worked, but thinking tokens silently dropped by LangChain's converter.    |
| `ChatOpenAI` subclass with delta override    | Yes — failed        | Override never ran: v1 `ChatOpenAI` is a facade delegating to inner instances.   |
| `ChatOpenAICompletions` subclass (shipped)   | Yes — **works**     | `delta.reasoning` remapped to `additional_kwargs.reasoning_content`.             |
