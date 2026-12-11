import http from "node:http";
import { handleApiRequest } from "./api/routes.ts";
import { resolveAgentConfig } from "./env.ts";
import { TaskStore } from "./storage/tasks.ts";

const PORT = Number.parseInt(process.env.PORT ?? "8787", 10);
const store = new TaskStore();
const config = resolveAgentConfig();

const server = http.createServer(async (nodeReq, nodeRes) => {
  try {
    const origin = `http://${nodeReq.headers.host ?? `localhost:${PORT}`}`;
    const url = new URL(nodeReq.url ?? "/", origin);

    const chunks: Buffer[] = [];
    for await (const chunk of nodeReq) {
      chunks.push(typeof chunk === "string" ? Buffer.from(chunk) : chunk);
    }
    const body =
      nodeReq.method !== "GET" && nodeReq.method !== "HEAD" && chunks.length > 0
        ? Buffer.concat(chunks)
        : undefined;

    const headers = new Headers();
    for (const [key, value] of Object.entries(nodeReq.headers)) {
      if (typeof value === "string") headers.set(key, value);
      else if (Array.isArray(value)) headers.set(key, value.join(", "));
    }

    const webReq = new Request(url, {
      method: nodeReq.method ?? "GET",
      headers,
      body,
    });

    const apiRes = await handleApiRequest(webReq, { store });
    if (!apiRes) {
      nodeRes.writeHead(200, { "Content-Type": "application/json; charset=utf-8" });
      nodeRes.end(
        JSON.stringify({
          service: "errand-agent-local-api",
          status: "ok",
          storageBackend: store.getBackendKind(),
          endpoints: ["GET /api/tasks", "GET /api/tasks/:id", "POST /api/simulate-sms"],
        }),
      );
      return;
    }

    const resHeaders: Record<string, string> = {};
    apiRes.headers.forEach((value, key) => {
      resHeaders[key] = value;
    });
    nodeRes.writeHead(apiRes.status, resHeaders);
    const buf = Buffer.from(await apiRes.arrayBuffer());
    nodeRes.end(buf);
  } catch (err) {
    console.error("[errand-agent-local-api] request error:", err);
    nodeRes.writeHead(500, { "Content-Type": "application/json; charset=utf-8" });
    nodeRes.end(
      JSON.stringify({
        error: "internal_error",
        message: err instanceof Error ? err.message : String(err),
      }),
    );
  }
});

server.listen(PORT, () => {
  console.log(`[errand-agent] Local API server listening on http://localhost:${PORT}`);
  console.log(`[errand-agent] Storage backend: ${store.getBackendKind()}`);
  console.log(`[errand-agent] Portal base URL: ${config.portalBaseUrl}`);
});
