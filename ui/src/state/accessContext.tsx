import { useQuery } from "@tanstack/react-query";
import {
	createContext,
	type ReactNode,
	useCallback,
	useContext,
	useEffect,
	useMemo,
} from "react";
import { fetchAccess } from "../api/accessApi";
import {
	type AccessState,
	hasCapability,
	removeLegacyAdminToken,
} from "./accessModel";

type AccessContextValue = {
	access: AccessState;
	canCurate: boolean;
	retryAccessCheck: () => void;
};

const AccessContext = createContext<AccessContextValue | null>(null);

export function AccessProvider({ children }: { children: ReactNode }) {
	useEffect(() => {
		removeLegacyAdminToken(window.localStorage);
	}, []);

	const accessQuery = useQuery({
		queryKey: ["access"],
		queryFn: fetchAccess,
		staleTime: Number.POSITIVE_INFINITY,
	});
	const loadedAccess = accessQuery.data;
	const access: AccessState = accessQuery.isPending
		? { kind: "loading" }
		: accessQuery.isError ||
				loadedAccess === undefined ||
				loadedAccess.kind === "invalid"
			? { kind: "unavailable" }
			: {
					kind: "ready",
					scope: loadedAccess.scope,
					capabilities: loadedAccess.capabilities,
					unknownCapabilities: loadedAccess.unknownCapabilities,
				};
	const refetchAccess = accessQuery.refetch;
	const retryAccessCheck = useCallback(() => {
		void refetchAccess();
	}, [refetchAccess]);
	const canCurate = hasCapability(access, "curate_data");
	const contextValue = useMemo<AccessContextValue>(
		() => ({ access, canCurate, retryAccessCheck }),
		[access, canCurate, retryAccessCheck],
	);

	return (
		<AccessContext.Provider value={contextValue}>
			{children}
		</AccessContext.Provider>
	);
}

export function useAccess(): AccessContextValue {
	const contextValue = useContext(AccessContext);
	if (contextValue === null) {
		throw new Error("useAccess requires an AccessProvider");
	}
	return contextValue;
}
