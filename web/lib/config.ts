// "mock" (default) serves clearly labelled sample data so the UI works without a backend.
// "live" calls the FastAPI backend. Set both in web/.env.local, see .env.example.
export const API_MODE: "mock" | "live" =
  process.env.NEXT_PUBLIC_API_MODE === "live" ? "live" : "mock";

// Default "/api": the browser calls this Next.js app, which relays to the backend at API_INTERNAL_URL
// (app/api/* routes and the rewrite in next.config.ts). That also works for local dev, with no CORS setup.
export const API_BASE: string = (process.env.NEXT_PUBLIC_API_BASE ?? "/api").replace(/\/$/, "");

export const IS_MOCK = API_MODE === "mock";
