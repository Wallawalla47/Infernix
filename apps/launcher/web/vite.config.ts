import { createHash } from "node:crypto";
import { fileURLToPath, URL } from "node:url";
import { defineConfig, type Plugin } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import { viteSingleFile } from "vite-plugin-singlefile";

// `npm run dev` serves the UI with hot reload and forwards the launcher's API (including the
// /launcher/api/events stream) to a running infernix-launcher.
const launcher = process.env.INFERNIX_LAUNCHER_URL ?? "http://127.0.0.1:1234";

/** The page is one file and loads nothing from elsewhere: its policy says so, naming its own scripts by their hashes, so that a script that a
 * package or a reply smuggled in does not run. Its styles, KaTeX's and those that components set, have none. */
function contentPolicy(): Plugin {
  return {
    name: "infernix-content-policy",
    enforce: "post",
    apply: "build",
    generateBundle(_options, bundle) {
      for (const file of Object.values(bundle)) {
        if (file.type !== "asset" || !file.fileName.endsWith(".html")) continue;
        // A browser hashes a script with its line ends as it parses them: LF, also where the page was checked out with CRLF.
        const html = (typeof file.source === "string" ? file.source : new TextDecoder().decode(file.source)).replace(/\r\n?/g, "\n");
        const hashes = [...html.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/g)].map(
          ([, text]) => `'sha256-${createHash("sha256").update(text, "utf8").digest("base64")}'`,
        );
        const policy = [
          "default-src 'none'",
          `script-src ${hashes.join(" ")}`,
          "style-src 'unsafe-inline'",
          "img-src 'self' data: blob:",
          "font-src data: blob:",
          "connect-src 'self'",
          "base-uri 'none'",
          "form-action 'none'",
        ].join("; ");
        file.source = html.replace(/<meta charset="UTF-8"\s*\/?>/i, (tag) => `${tag}\n    <meta http-equiv="Content-Security-Policy" content="${policy}" />`);
      }
    },
  };
}

export default defineConfig({
  plugins: [react(), tailwindcss(), viteSingleFile(), contentPolicy()],
  resolve: {
    alias: { "@": fileURLToPath(new URL("./src", import.meta.url)) },
  },
  build: {
    target: "es2022",
    reportCompressedSize: false,
    chunkSizeWarningLimit: 4096,
  },
  server: {
    port: 5173,
    proxy: {
      "/launcher": { target: launcher, changeOrigin: true },
      "/v1": { target: launcher, changeOrigin: true },
      "/health": { target: launcher, changeOrigin: true },
    },
  },
});
