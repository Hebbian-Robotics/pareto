const configuredApiBaseUrl = import.meta.env.VITE_API_BASE_URL?.trim() ?? "";

/**
 * Origin used for API requests and server-hosted media. An empty value keeps
 * local development on the UI's current origin.
 */
export const API_BASE_URL = configuredApiBaseUrl.replace(/\/+$/, "");

const ABSOLUTE_URL_PATTERN = /^[a-z][a-z\d+.-]*:/i;

/** Resolve an API or server-hosted asset path against the configured origin. */
export function apiUrl(apiPath: string): string {
	if (ABSOLUTE_URL_PATTERN.test(apiPath) || apiPath.startsWith("//")) {
		return apiPath;
	}

	const normalizedApiPath = apiPath.startsWith("/") ? apiPath : `/${apiPath}`;
	return `${API_BASE_URL}${normalizedApiPath}`;
}
