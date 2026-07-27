import type { AnnotationDto } from "../client/types.gen";

/** Scalar annotation payload as the server actually stores it on the wire. */
export type AnnotationScalarValue = string | number | boolean;

/** A key that passed the `namespace/key` shape check at the form boundary. */
type AnnotationKey = string & { readonly __brand: "AnnotationKey" };

// Mirrors the server-side rule: `namespace/key`, both parts [a-z0-9_.-]+.
const ANNOTATION_KEY_PATTERN = /^[a-z0-9_.-]+\/[a-z0-9_.-]+$/;

export type AnnotationKeyParseOutcome =
	| { kind: "valid"; key: AnnotationKey }
	| { kind: "invalid"; reason: string };

/** Parse a raw key input into a proven `AnnotationKey`, or say why not. */
export function parseAnnotationKeyInput(
	rawKeyText: string,
): AnnotationKeyParseOutcome {
	const trimmedKeyText = rawKeyText.trim();
	if (trimmedKeyText === "") {
		return { kind: "invalid", reason: "Key is required." };
	}
	if (!ANNOTATION_KEY_PATTERN.test(trimmedKeyText)) {
		return {
			kind: "invalid",
			reason:
				"Key must look like namespace/key with lowercase [a-z0-9_.-] parts, e.g. quality/gripper-occluded.",
		};
	}
	return { kind: "valid", key: trimmedKeyText as AnnotationKey };
}

/**
 * Values are JSON scalars: `true`, `0.8`, or `"quoted"` parse as JSON;
 * anything else — including JSON arrays/objects/null, which the server
 * rejects — falls back to the plain (trimmed) string.
 */
export function parseAnnotationValueInput(
	rawValueText: string,
): AnnotationScalarValue {
	const trimmedValueText = rawValueText.trim();
	try {
		const parsedValue: unknown = JSON.parse(trimmedValueText);
		if (
			typeof parsedValue === "string" ||
			typeof parsedValue === "number" ||
			typeof parsedValue === "boolean"
		) {
			return parsedValue;
		}
	} catch {
		// Not JSON — treat as a plain string below.
	}
	return trimmedValueText;
}

/**
 * The generated DTO types `value` as an object because `serde_json::Value`
 * has no tighter OpenAPI schema, but the server only ever stores scalars —
 * read it back defensively and render anything unexpected as JSON.
 */
export function formatAnnotationValueForDisplay(
	value: AnnotationDto["value"],
): string {
	const scalarCandidate: unknown = value;
	if (typeof scalarCandidate === "string") {
		return scalarCandidate;
	}
	if (
		typeof scalarCandidate === "number" ||
		typeof scalarCandidate === "boolean"
	) {
		return String(scalarCandidate);
	}
	return JSON.stringify(scalarCandidate);
}

/** Unique annotation keys per episode, in first-annotated order. */
export function groupAnnotationKeysByEpisode(
	annotations: readonly AnnotationDto[],
): Map<number, readonly string[]> {
	const keysByEpisode = new Map<number, string[]>();
	for (const annotation of annotations) {
		const episodeKeys = keysByEpisode.get(annotation.episode_index);
		if (episodeKeys === undefined) {
			keysByEpisode.set(annotation.episode_index, [annotation.key]);
		} else if (!episodeKeys.includes(annotation.key)) {
			episodeKeys.push(annotation.key);
		}
	}
	return keysByEpisode;
}
