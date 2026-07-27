import { describe, expect, it } from "vitest";
import { formatDistanceForDisplay } from "./formatters";

describe("formatDistanceForDisplay", () => {
	it("retains useful precision for small raw cosine distances", () => {
		expect(formatDistanceForDisplay(0.0008651018)).toBe("0.000865");
		expect(formatDistanceForDisplay(0.004)).toBe("0.00400");
		expect(formatDistanceForDisplay(0.086)).toBe("0.0860");
		expect(formatDistanceForDisplay(0)).toBe("0.000");
	});
});
