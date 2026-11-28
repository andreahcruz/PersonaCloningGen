import { request as httpRequest } from "node:http";
import { NextRequest } from "next/server";

export const runtime = "nodejs";
// Elon Musk "ask" mode: the backend retrieves passages and CPU Ollama writes a cited answer,
// which can take minutes, so this uses the same long-lived relay as /api/generate.
export const maxDuration = 600;

const UPSTREAM = process.env.API_INTERNAL_URL ?? "http://backend:8000";
const GENERATION_TIMEOUT_MS = 600_000;

/**
 * Node's built-in fetch has a five-minute response-header timeout. Generation
 * does not send headers until CPU Ollama has completed the draft, so Model F
 * can legitimately exceed that limit. Use node:http here with our explicit
 * ten-minute socket timeout instead.
 */
function relayAsk(body: string, contentType: string): Promise<Response> {
  const url = new URL(`${UPSTREAM}/ask`);

  return new Promise((resolve, reject) => {
    const upstream = httpRequest({
      protocol: url.protocol,
      hostname: url.hostname,
      port: url.port,
      path: `${url.pathname}${url.search}`,
      method: "POST",
      headers: { "content-type": contentType },
    }, (response) => {
      const chunks: Buffer[] = [];
      response.on("data", (chunk: Buffer) => chunks.push(chunk));
      response.on("end", () => {
        resolve(new Response(Buffer.concat(chunks), {
          status: response.statusCode ?? 502,
          headers: { "content-type": response.headers["content-type"] ?? "application/json" },
        }));
      });
      response.on("error", reject);
    });

    upstream.setTimeout(GENERATION_TIMEOUT_MS, () => {
      upstream.destroy(new Error("Ask relay timed out after 10 minutes."));
    });
    upstream.on("error", reject);
    upstream.end(body);
  });
}

export async function POST(request: NextRequest) {
  try {
    const response = await relayAsk(
      await request.text(),
      request.headers.get("content-type") ?? "application/json",
    );

    return new Response(response.body, {
      status: response.status,
      headers: { "content-type": response.headers.get("content-type") ?? "application/json" },
    });
  } catch (error) {
    return Response.json(
      { detail: `Ask relay failed: ${error instanceof Error ? error.message : "unknown error"}` },
      { status: 502 },
    );
  }
}
