import { EDITION_REQUEST_ACTOR } from "@edition/clientIdentity";
import { client } from "../client/client.gen";
import { API_BASE_URL } from "./apiUrl";

/**
 * Actor name the UI reports to the server. Every event the server emits for
 * a request carries this in its envelope, which is how the activity feed
 * (and follow mode) tells the UI's own actions apart from agents'.
 *
 * The activity feed compares against the same value to distinguish the UI's
 * own actions from actions initiated by other clients.
 */
export const UI_ACTOR = EDITION_REQUEST_ACTOR;

// One-time configuration of the generated client: every API request
// identifies itself as the UI. EventSource cannot send headers, but the
// event stream is read-only so it never attributes actions anyway.
client.setConfig({
	baseUrl: API_BASE_URL,
	headers: { "X-Pareto-Actor": UI_ACTOR },
});
