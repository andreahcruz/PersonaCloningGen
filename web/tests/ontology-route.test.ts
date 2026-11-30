import { afterEach, expect, it, vi } from "vitest";

afterEach(() => {
  vi.unstubAllGlobals();
  vi.unstubAllEnvs();
});

it("relays ontology readiness to the backend's actual health route", async () => {
  vi.stubEnv("API_INTERNAL_URL", "http://backend.test");
  const fetchMock = vi.fn().mockResolvedValue(new Response(JSON.stringify({ available: true }), {
    status: 200, headers: { "content-type": "application/json" },
  }));
  vi.stubGlobal("fetch", fetchMock);
  vi.resetModules();
  const { GET } = await import("@/app/api/ontology/status/route");
  const response = await GET();
  expect(fetchMock).toHaveBeenCalledWith("http://backend.test/health/ontology", expect.any(Object));
  expect(await response.json()).toEqual({ available: true });
});
