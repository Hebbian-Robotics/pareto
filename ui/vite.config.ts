import { fileURLToPath } from "node:url";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// Dev-time proxy: the Pareto server owns /api and /assets (default port 4800).
export default defineConfig({
	plugins: [react(), tailwindcss()],
	resolve: {
		alias: {
			"@edition": fileURLToPath(
				new URL("./src/editions/community", import.meta.url),
			),
		},
	},
	server: {
		proxy: {
			"/api": "http://localhost:4800",
			"/assets": "http://localhost:4800",
		},
	},
});
