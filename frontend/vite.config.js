import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
// Le proxy évite les soucis CORS : /api -> FastAPI (uvicorn backend.api:app --port 8000)
export default defineConfig({ plugins: [react()], server: { port: 5173, proxy: { "/api": "http://localhost:8000" } } });
