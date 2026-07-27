import { describe, expect, it } from "vitest";
import {
	moveCameraByOffset,
	moveCameraToTargetPosition,
	orderCamerasByPreference,
} from "./episodeCameraLayout";

describe("episode camera layout", () => {
	it("places preferred cameras first and preserves source order for new cameras", () => {
		const cameras = [
			{ camera: "wrist" },
			{ camera: "overhead" },
			{ camera: "side" },
		];

		expect(
			orderCamerasByPreference(cameras, ["side", "missing", "wrist"]),
		).toEqual([
			{ camera: "side" },
			{ camera: "wrist" },
			{ camera: "overhead" },
		]);
	});

	it("moves a dragged camera to the dropped camera's position", () => {
		expect(
			moveCameraToTargetPosition(
				["wrist", "overhead", "side"],
				"wrist",
				"side",
			),
		).toEqual(["overhead", "side", "wrist"]);
		expect(
			moveCameraToTargetPosition(
				["wrist", "overhead", "side"],
				"side",
				"wrist",
			),
		).toEqual(["side", "wrist", "overhead"]);
	});

	it("moves a camera one position for keyboard reordering", () => {
		expect(
			moveCameraByOffset(["wrist", "overhead", "side"], "overhead", 1),
		).toEqual(["wrist", "side", "overhead"]);
		expect(moveCameraByOffset(["wrist", "overhead"], "wrist", -1)).toEqual([
			"wrist",
			"overhead",
		]);
	});
});
