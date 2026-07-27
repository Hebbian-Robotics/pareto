import type { Capability } from "../client/types.gen";

const knownCapabilities = [
	"view_data",
	"curate_data",
	"export_data",
	"manage_datasets",
	"manage_jobs",
] as const satisfies readonly Capability[];

type OrganizationId = string & {
	readonly organizationIdBrand: unique symbol;
};

type AccessScope =
	| { kind: "public" }
	| { kind: "organization"; organizationId: OrganizationId };

export type AccessState =
	| { kind: "loading" }
	| { kind: "unavailable" }
	| {
			kind: "ready";
			scope: AccessScope;
			capabilities: ReadonlySet<Capability>;
			unknownCapabilities: readonly string[];
	  };

export type ParsedAccessResponse =
	| {
			kind: "parsed";
			scope: AccessScope;
			capabilities: ReadonlySet<Capability>;
			unknownCapabilities: readonly string[];
	  }
	| { kind: "invalid"; rawResponse: unknown };

function isKnownCapability(
	unvalidatedCapability: string,
): unvalidatedCapability is Capability {
	return (knownCapabilities as readonly string[]).includes(
		unvalidatedCapability,
	);
}

export function parseAccessResponse(body: unknown): ParsedAccessResponse {
	if (
		typeof body !== "object" ||
		body === null ||
		!("scope" in body) ||
		!("capabilities" in body) ||
		!Array.isArray(body.capabilities) ||
		!body.capabilities.every((capability) => typeof capability === "string")
	) {
		console.warn("pareto: unrecognized /api/access payload", body);
		return { kind: "invalid", rawResponse: body };
	}

	const scope = parseAccessScope(body.scope);
	if (scope === null) {
		console.warn("pareto: unrecognized /api/access scope", body.scope);
		return { kind: "invalid", rawResponse: body };
	}

	const capabilities = new Set<Capability>();
	const unknownCapabilities: string[] = [];
	for (const unvalidatedCapability of body.capabilities) {
		if (isKnownCapability(unvalidatedCapability)) {
			capabilities.add(unvalidatedCapability);
		} else {
			unknownCapabilities.push(unvalidatedCapability);
		}
	}
	if (unknownCapabilities.length > 0) {
		console.warn(
			"pareto: ignoring unknown access capabilities",
			unknownCapabilities,
		);
	}
	return {
		kind: "parsed",
		scope,
		capabilities,
		unknownCapabilities,
	};
}

type AccessScopeRecord = Record<string, unknown> & {
	kind?: unknown;
	organization_id?: unknown;
};

function isRecord(value: unknown): value is AccessScopeRecord {
	return typeof value === "object" && value !== null && !Array.isArray(value);
}

function hasExactlyOwnKeys(
	record: Record<string, unknown>,
	expectedKeys: readonly string[],
): boolean {
	const actualKeys = Object.keys(record);
	return (
		actualKeys.length === expectedKeys.length &&
		expectedKeys.every((expectedKey) => Object.hasOwn(record, expectedKey))
	);
}

function parseOrganizationId(
	unvalidatedOrganizationId: unknown,
): OrganizationId | null {
	return typeof unvalidatedOrganizationId === "string" &&
		/^[A-Za-z0-9_-]{1,128}$/.test(unvalidatedOrganizationId)
		? (unvalidatedOrganizationId as OrganizationId)
		: null;
}

function parseAccessScope(unvalidatedScope: unknown): AccessScope | null {
	if (
		!isRecord(unvalidatedScope) ||
		typeof unvalidatedScope.kind !== "string"
	) {
		return null;
	}
	switch (unvalidatedScope.kind) {
		case "public":
			return hasExactlyOwnKeys(unvalidatedScope, ["kind"])
				? { kind: "public" }
				: null;
		case "organization": {
			if (!hasExactlyOwnKeys(unvalidatedScope, ["kind", "organization_id"])) {
				return null;
			}
			const organizationId = parseOrganizationId(
				unvalidatedScope.organization_id,
			);
			return organizationId === null
				? null
				: { kind: "organization", organizationId };
		}
		default:
			return null;
	}
}

export function hasCapability(
	accessState: AccessState,
	capability: Capability,
): boolean {
	return (
		accessState.kind === "ready" && accessState.capabilities.has(capability)
	);
}

export function removeLegacyAdminToken(
	storage: Pick<Storage, "removeItem">,
): void {
	try {
		storage.removeItem("pareto.adminToken");
	} catch {
		// A blocked localStorage must never prevent the read-only UI starting.
	}
}
