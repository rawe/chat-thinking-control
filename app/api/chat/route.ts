import { AIMessage, HumanMessage } from "@langchain/core/messages";
import { createChatModel, THINK_EFFORTS, type ThinkEffort } from "@/lib/ollama";

export const runtime = "nodejs";

interface ChatRequest {
  messages: { role: "user" | "assistant"; content: string }[];
  effort: ThinkEffort;
}

export async function POST(req: Request) {
  const { messages, effort }: ChatRequest = await req.json();

  if (!Array.isArray(messages) || messages.length === 0) {
    return Response.json({ error: "messages required" }, { status: 400 });
  }
  if (!THINK_EFFORTS.includes(effort)) {
    return Response.json({ error: "invalid effort" }, { status: 400 });
  }

  const history = messages.map((m) =>
    m.role === "user" ? new HumanMessage(m.content) : new AIMessage(m.content),
  );

  const model = createChatModel(effort);
  const encoder = new TextEncoder();

  const stream = new ReadableStream<Uint8Array>({
    async start(controller) {
      const send = (event: Record<string, unknown>) =>
        controller.enqueue(encoder.encode(JSON.stringify(event) + "\n"));
      try {
        const chunks = await model.stream(history, { signal: req.signal });
        for await (const chunk of chunks) {
          const thinking = chunk.additional_kwargs?.reasoning_content;
          if (typeof thinking === "string" && thinking.length > 0) {
            send({ type: "thinking", text: thinking });
          }
          if (typeof chunk.content === "string" && chunk.content.length > 0) {
            send({ type: "content", text: chunk.content });
          }
        }
        send({ type: "done" });
      } catch (err) {
        if (!req.signal.aborted) {
          send({
            type: "error",
            message: err instanceof Error ? err.message : "stream failed",
          });
        }
      } finally {
        controller.close();
      }
    },
  });

  return new Response(stream, {
    headers: {
      "Content-Type": "application/x-ndjson; charset=utf-8",
      "Cache-Control": "no-cache",
    },
  });
}
