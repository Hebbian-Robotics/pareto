import type { KnipConfig } from "knip";

const knipConfiguration: KnipConfig = {
	// Both editions are roots: the `@edition` alias resolves to only one, so the
	// other would otherwise look orphaned. `datasetPolicy.ts` and
	// `clientIdentity.ts` are per-edition leaf entries (imported as
	// `@edition/datasetPolicy` / `@edition/clientIdentity`). See
	// src/editions/contract.ts.
	entry: [
		"index.html",
		"src/editions/*/index.tsx",
		"src/editions/*/datasetPolicy.ts",
		"src/editions/*/clientIdentity.ts",
	],
	ignore: ["src/client/**"],
	// App.tsx augments this package's HistoryState without a runtime import,
	// which Knip cannot identify as dependency usage.
	ignoreDependencies: ["@tanstack/history"],
};

export default knipConfiguration;
