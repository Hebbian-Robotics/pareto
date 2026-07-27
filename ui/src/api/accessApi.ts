import { getAccess } from "../client";
import {
	type ParsedAccessResponse,
	parseAccessResponse,
} from "../state/accessModel";

export async function fetchAccess(): Promise<ParsedAccessResponse> {
	const result = await getAccess();
	if (result.data !== undefined) {
		return parseAccessResponse(result.data);
	}
	const statusSuffix =
		result.response === undefined ? "" : ` (${result.response.status})`;
	throw new Error(`Couldn't load server access${statusSuffix}.`);
}
