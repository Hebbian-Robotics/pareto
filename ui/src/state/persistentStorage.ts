/** localStorage access that never throws (private mode, quota, etc.). */

export function readStringFromLocalStorage(storageKey: string): string | null {
	try {
		return window.localStorage.getItem(storageKey);
	} catch {
		return null;
	}
}

export function writeStringToLocalStorage(
	storageKey: string,
	value: string | null,
): void {
	try {
		if (value === null) {
			window.localStorage.removeItem(storageKey);
		} else {
			window.localStorage.setItem(storageKey, value);
		}
	} catch {
		// Persistence is best-effort; the in-memory state stays authoritative.
	}
}

export function readNumberArrayFromLocalStorage(
	storageKey: string,
): number[] | null {
	try {
		const rawValue = window.localStorage.getItem(storageKey);
		if (rawValue === null) {
			return null;
		}
		const parsed: unknown = JSON.parse(rawValue);
		if (
			Array.isArray(parsed) &&
			parsed.every((entry) => typeof entry === "number")
		) {
			return parsed;
		}
		return null;
	} catch {
		return null;
	}
}

export function writeNumberArrayToLocalStorage(
	storageKey: string,
	values: readonly number[],
): void {
	writeStringToLocalStorage(storageKey, JSON.stringify(values));
}
