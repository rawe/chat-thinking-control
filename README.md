# local chat — think toggle for gemma4 on Ollama

Minimal Next.js + LangChain chat app for a local Ollama model with a
think/no-think toggle and a live-streaming visualization of the thinking
tokens. Uses Ollama's **OpenAI-compatible endpoint** (`/v1/chat/completions`),
not the native API. How the toggle works under the hood is documented in
[APPROACH.md](./APPROACH.md).

## Prerequisites

- Node.js 18.18+ (tested with 22)
- [Ollama](https://ollama.com) **≥ 0.30** running locally (`reasoning_effort`
  support on the OpenAI endpoint; tested with 0.30.11)
- The model: `ollama pull gemma4:12b`

## Start

```bash
npm install
npm run dev
```

Open http://localhost:3000. Type a question; flip the **think** switch below
the composer to control whether the model reasons before answering. With
think on, an effort selector appears (**low / medium / high / max**, default
medium) that is passed straight through as `reasoning_effort`. While the
model reasons, the thinking tokens stream into the amber trace block, which
collapses to a "thought for X s" line you can re-expand.

## Configuration

Environment variables (optional):

| Variable          | Default                     |
| ----------------- | --------------------------- |
| `OLLAMA_BASE_URL` | `http://localhost:11434/v1` |
| `OLLAMA_MODEL`    | `gemma4:12b`                |

Any Ollama model with the `thinking` capability works (`ollama show <model>`
lists capabilities). For models without it, the toggle has no effect.

## Notes

- Both the thinking trace and answers render as markdown (react-markdown +
  remark-gfm: tables, lists, code blocks).
- Chat history lives in client state only; reloading clears it.
