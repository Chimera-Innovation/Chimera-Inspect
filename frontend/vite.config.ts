import { defineConfig } from "vite";
import reactRefresh from "@vitejs/plugin-react-refresh";

const apiTarget = process.env.VITE_API_PROXY_TARGET || "http://127.0.0.1:8001";

export default defineConfig({
  plugins: [reactRefresh()],
  server: {
    port: 5173,
    proxy: {
      "/api": apiTarget,
      "/cases": apiTarget,
      "/review_batches": apiTarget,
      "/health": apiTarget,
    },
  },
});
