import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// npm run dev -> http://localhost:5173, API calls go to python server.py on :8501
export default defineConfig({
  plugins: [react()],
  build: { outDir: "dist", emptyOutDir: true, chunkSizeWarningLimit: 900 },
  server: { proxy: { "/api": "http://127.0.0.1:8501" } },
});
