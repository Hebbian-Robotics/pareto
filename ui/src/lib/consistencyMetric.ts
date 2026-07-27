/**
 * Human-readable labels for the trajectory-consistency metrics the server can
 * flag. The wire values are a known finite set, but an older/newer server may
 * send a metric we do not recognize; rather than dropping it we surface the raw
 * key so the flag still reads (forward-compatible per the style guide).
 */
const KNOWN_CONSISTENCY_METRIC_LABELS = {
	duration: "duration",
	jerk: "jerk",
	peak_velocity: "peak velocity",
	motionless_fraction: "motionless",
	final_pose: "final pose",
	// Endpoint-consistency signals: start/end agreement across episodes, on the
	// joint-state and visual channels.
	start_pose: "start pose",
	end_pose: "end pose",
	visual_start: "start view",
	visual_end: "end view",
} as const;

type KnownConsistencyMetric = keyof typeof KNOWN_CONSISTENCY_METRIC_LABELS;

function isKnownConsistencyMetric(
	metric: string,
): metric is KnownConsistencyMetric {
	return metric in KNOWN_CONSISTENCY_METRIC_LABELS;
}

/** Display label for a consistency metric, falling back to the raw wire key. */
export function consistencyMetricLabel(metric: string): string {
	return isKnownConsistencyMetric(metric)
		? KNOWN_CONSISTENCY_METRIC_LABELS[metric]
		: metric;
}
