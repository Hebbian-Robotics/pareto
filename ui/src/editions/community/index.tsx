import type {
	AgentChatSlotProps,
	DatasetBountySlotProps,
	RecommendationsSlotProps,
	RerunDownloadSlotProps,
} from "../contract";
import { RerunDownloadLink } from "../RerunDownloadControl";

/** The community UI leaves the optional data-agent slot empty. */
export function AgentChatSlot(_props: AgentChatSlotProps) {
	return null;
}

/** Operational agent activity is not part of the self-hosted UI. */
export const activityFeedAvailable = false;

export const datasetBountyAvailable = false;
export const datasetBountyActionLabel = "Data Bounty";

/** The self-hosted UI has no Hebbian-operated dataset intake integration. */
export function DatasetBountySlot(_props: DatasetBountySlotProps) {
	return null;
}

/** The community UI leaves the optional recommendations slot empty. */
export function RecommendationsSlot(_props: RecommendationsSlotProps) {
	return null;
}

export function RerunDownloadSlot({
	href,
	downloadName,
}: RerunDownloadSlotProps) {
	return <RerunDownloadLink href={href} downloadName={downloadName} />;
}
