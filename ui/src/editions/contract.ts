import type { ActiveScope } from "../state/activeScopeContext";

/**
 * The edition boundary.
 *
 * Core UI code imports the edition-specific pieces exclusively through the
 * `@edition` alias (see `vite.config.ts`). Each distribution implements the
 * same slots, allowing core UI code to remain independent of distribution
 * policy and optional integrations.
 *
 * The per-edition dataset allowlist lives in a separate leaf module
 * (`<edition>/datasetPolicy.ts`, imported by core code as `@edition/datasetPolicy`)
 * rather than here, so importing it does NOT pull in this barrel's components
 * (which would create an import cycle with `api/queries`).
 */

/** Props for the top-right data-agent slot in the app header. */
export type AgentChatSlotProps = {
	/** The scope the agent should describe as its working context. */
	activeScope: ActiveScope;
	/** The currently filtered task instruction, if any. */
	selectedTask: string | null;
};

/** Props for an edition-owned dataset suggestion or acquisition prompt. */
export type DatasetBountySlotProps = {
	/** Whether the edition's dataset prompt is currently open. */
	isOpen: boolean;
	/** Updates the prompt's controlled open state. */
	onOpenChange: (isOpen: boolean) => void;
	/** Trigger restored when the prompt closes. */
	returnFocusRef: { current: HTMLButtonElement | null };
};

/** Props for the episode "smart recommendations" slot. */
export type RecommendationsSlotProps = {
	/** Dataset containing the episode these recommendations describe. */
	datasetId: string;
	/** Zero-based episode index within the dataset. */
	episodeIndex: number;
	/** The episode instruction shown as context. */
	episodeTask: string | null;
	/** Whether the recommendations tab is currently visible. */
	isRecommendationsTabVisible: boolean;
};

/** Props for the edition-specific Rerun recording download. */
export type RerunDownloadSlotProps = {
	/** Server URL of the recording in editions where the export is available. */
	href: string;
	/** Suggested filename for the downloaded recording. */
	downloadName: string;
	/** Dataset context available to edition-specific integrations. */
	datasetId: string;
	/** Episode context available to edition-specific integrations. */
	episodeIndex: number;
};
