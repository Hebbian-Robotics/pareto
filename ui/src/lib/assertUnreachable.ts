/**
 * Exhaustiveness guard for discriminated unions: the compiler only accepts a
 * call site when every variant has been handled, and the runtime throw covers
 * values that slip past the type system (e.g. a newer server).
 */
export function assertUnreachableVariant(unhandledVariant: never): never {
	throw new Error(
		`Unhandled variant: ${JSON.stringify(unhandledVariant satisfies never)}`,
	);
}
