import { describe, expect, it, vi } from "vitest";
import {
	hasCapability,
	parseAccessResponse,
	removeLegacyAdminToken,
} from "./accessModel";

describe("parseAccessResponse", () => {
	it("parses the finite capability set", () => {
		const parsed = parseAccessResponse({
			scope: { kind: "public" },
			capabilities: ["view_data", "curate_data"],
		});
		expect(parsed.kind).toBe("parsed");
		if (parsed.kind !== "parsed") {
			throw new Error("expected parsed access");
		}
		expect([...parsed.capabilities]).toEqual(["view_data", "curate_data"]);
		expect(parsed.scope).toEqual({ kind: "public" });
		expect(parsed.unknownCapabilities).toEqual([]);
		expect(
			hasCapability(
				{
					kind: "ready",
					scope: parsed.scope,
					capabilities: parsed.capabilities,
					unknownCapabilities: parsed.unknownCapabilities,
				},
				"curate_data",
			),
		).toBe(true);
	});

	it("preserves unknown values without granting from them", () => {
		const warning = vi.spyOn(console, "warn").mockImplementation(() => {});
		const parsed = parseAccessResponse({
			scope: {
				kind: "organization",
				organization_id: "org_01JABC",
			},
			capabilities: ["view_data", "super_operator"],
		});
		expect(parsed.kind).toBe("parsed");
		if (parsed.kind !== "parsed") {
			throw new Error("expected parsed access");
		}
		expect([...parsed.capabilities]).toEqual(["view_data"]);
		expect(parsed.scope).toEqual({
			kind: "organization",
			organizationId: "org_01JABC",
		});
		expect(parsed.unknownCapabilities).toEqual(["super_operator"]);
		expect(warning).toHaveBeenCalled();
		warning.mockRestore();
	});

	it("fails closed for malformed responses", () => {
		const warning = vi.spyOn(console, "warn").mockImplementation(() => {});
		expect(
			parseAccessResponse({
				scope: { kind: "public" },
				capabilities: "view_data",
			}).kind,
		).toBe("invalid");
		expect(
			parseAccessResponse({
				scope: { kind: "workspace", workspace_id: "work_123" },
				capabilities: ["view_data"],
			}).kind,
		).toBe("invalid");
		for (const malformedScope of [
			{ kind: "public", organization_id: "org_contradiction" },
			{ kind: "organization", organization_id: "" },
			{ kind: "organization", organization_id: "org/private" },
			{
				kind: "organization",
				organization_id: "a".repeat(129),
			},
			{
				kind: "organization",
				organization_id: "org_private",
				unknown_field: true,
			},
		]) {
			expect(
				parseAccessResponse({
					scope: malformedScope,
					capabilities: ["view_data"],
				}).kind,
			).toBe("invalid");
		}
		expect(hasCapability({ kind: "unavailable" }, "curate_data")).toBe(false);
		warning.mockRestore();
	});

	it("removes the legacy browser admin credential", () => {
		const removeItem = vi.fn();
		removeLegacyAdminToken({ removeItem });
		expect(removeItem).toHaveBeenCalledWith("pareto.adminToken");
	});
});
