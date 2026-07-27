import { defineConfig } from "@hey-api/openapi-ts";

// Regenerate with `pnpm codegen` after the server's OpenAPI spec changes.
// The spec is produced by `pareto openapi > ../openapi.json`.
export default defineConfig({
	input: "../openapi.json",
	output: "src/client",
	plugins: [
		"@hey-api/typescript",
		"@hey-api/sdk",
		"@hey-api/client-fetch",
		"@tanstack/react-query",
	],
});
