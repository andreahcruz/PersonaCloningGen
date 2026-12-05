export const runtime = "nodejs";

const UPSTREAM = process.env.API_INTERNAL_URL ?? "http://backend:8000";

export async function GET() {
  try {
    const response = await fetch(`${UPSTREAM}/ask/options`, { cache: "no-store", signal: AbortSignal.timeout(10_000) });
    return new Response(response.body, {
      status: response.status,
      headers: { "content-type": response.headers.get("content-type") ?? "application/json" },
    });
  } catch {
    return Response.json({ sft: false, base: false, rag: false, default: "rag" }, { status: 502 });
  }
}
