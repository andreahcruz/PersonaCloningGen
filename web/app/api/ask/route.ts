export const runtime = "nodejs";

const UPSTREAM = process.env.API_INTERNAL_URL ?? "http://backend:8000";

export async function POST(request: Request) {
  try {
    const response = await fetch(`${UPSTREAM}/ask`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: await request.text(),
      signal: AbortSignal.timeout(600_000),
    });
    return new Response(response.body, {
      status: response.status,
      headers: { "content-type": response.headers.get("content-type") ?? "application/json" },
    });
  } catch (error) {
    return Response.json({ detail: `Interview relay failed: ${error instanceof Error ? error.message : "unknown error"}` }, { status: 502 });
  }
}
