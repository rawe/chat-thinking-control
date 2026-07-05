import { ChatOpenAICompletions } from "@langchain/openai";

export const OLLAMA_BASE_URL =
  process.env.OLLAMA_BASE_URL ?? "http://localhost:11434/v1";
export const OLLAMA_MODEL = process.env.OLLAMA_MODEL ?? "gemma4:12b";

export const THINK_EFFORTS = ["none", "low", "medium", "high", "max"] as const;
export type ThinkEffort = (typeof THINK_EFFORTS)[number];

/**
 * ChatOpenAICompletions pointed at Ollama's OpenAI-compatible endpoint.
 *
 * Ollama streams thinking tokens in the non-standard `delta.reasoning` field
 * (LangChain only maps the DeepSeek-style `delta.reasoning_content`), so we
 * remap it here into `additional_kwargs.reasoning_content`. Subclassing
 * ChatOpenAICompletions rather than ChatOpenAI is required: ChatOpenAI is a
 * facade that delegates conversion to an internal completions instance, so
 * overrides on it never run.
 */
export class ChatOllamaOpenAI extends ChatOpenAICompletions {
  protected override _convertCompletionsDeltaToBaseMessageChunk(
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    delta: Record<string, any>,
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    rawResponse: any,
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    defaultRole?: any,
  ) {
    const chunk = super._convertCompletionsDeltaToBaseMessageChunk(
      delta,
      rawResponse,
      defaultRole,
    );
    if (typeof delta.reasoning === "string" && delta.reasoning.length > 0) {
      chunk.additional_kwargs.reasoning_content = delta.reasoning;
    }
    return chunk;
  }
}

export function createChatModel(effort: ThinkEffort) {
  return new ChatOllamaOpenAI({
    model: OLLAMA_MODEL,
    apiKey: "ollama", // required by the client, ignored by Ollama
    configuration: { baseURL: OLLAMA_BASE_URL },
    // "none" disables thinking entirely; any other level enables it.
    // Sent via modelKwargs because "none" is outside OpenAI's effort union.
    modelKwargs: { reasoning_effort: effort },
  });
}
