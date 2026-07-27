import { describe, expect, it } from "vitest";
import { userFacingDatasetTags } from "./DatasetTags";

describe("userFacingDatasetTags", () => {
	it("hides internal ingestion-state tags while preserving catalog tags", () => {
		expect(userFacingDatasetTags(["robotics", "partial", "bimanual"])).toEqual([
			"robotics",
			"bimanual",
		]);
	});
});
