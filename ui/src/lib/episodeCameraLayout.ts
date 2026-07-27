import {
	readStringFromLocalStorage,
	writeStringToLocalStorage,
} from "../state/persistentStorage";

const EPISODE_CAMERA_LAYOUT_STORAGE_KEY_PREFIX =
	"pareto.episode-camera-layout.v1";

const DEFAULT_CAMERA_MINIMUM_WIDTH_PX = 420;
export const MINIMUM_CAMERA_WIDTH_PX = 240;
export const MAXIMUM_CAMERA_WIDTH_PX = 720;
export const CAMERA_WIDTH_STEP_PX = 20;

export type EpisodeCameraLayout = {
	cameraMinimumWidthPx: number;
	cameraOrder: readonly string[];
};

function cameraLayoutStorageKey(datasetId: string): string {
	return `${EPISODE_CAMERA_LAYOUT_STORAGE_KEY_PREFIX}:${datasetId}`;
}

function isValidCameraMinimumWidth(value: unknown): value is number {
	return (
		typeof value === "number" &&
		Number.isInteger(value) &&
		value >= MINIMUM_CAMERA_WIDTH_PX &&
		value <= MAXIMUM_CAMERA_WIDTH_PX
	);
}

function isStringArray(value: unknown): value is string[] {
	return (
		Array.isArray(value) &&
		value.every((cameraName) => typeof cameraName === "string")
	);
}

export function loadEpisodeCameraLayout(
	datasetId: string,
): EpisodeCameraLayout {
	const storedLayout = readStringFromLocalStorage(
		cameraLayoutStorageKey(datasetId),
	);
	if (storedLayout === null) {
		return {
			cameraMinimumWidthPx: DEFAULT_CAMERA_MINIMUM_WIDTH_PX,
			cameraOrder: [],
		};
	}

	try {
		const parsedLayout: unknown = JSON.parse(storedLayout);
		if (
			typeof parsedLayout !== "object" ||
			parsedLayout === null ||
			!("cameraMinimumWidthPx" in parsedLayout) ||
			!("cameraOrder" in parsedLayout) ||
			!isValidCameraMinimumWidth(parsedLayout.cameraMinimumWidthPx) ||
			!isStringArray(parsedLayout.cameraOrder)
		) {
			throw new Error("Invalid episode camera layout");
		}
		return {
			cameraMinimumWidthPx: parsedLayout.cameraMinimumWidthPx,
			cameraOrder: [...new Set(parsedLayout.cameraOrder)],
		};
	} catch {
		return {
			cameraMinimumWidthPx: DEFAULT_CAMERA_MINIMUM_WIDTH_PX,
			cameraOrder: [],
		};
	}
}

export function saveEpisodeCameraLayout(
	datasetId: string,
	layout: EpisodeCameraLayout,
): void {
	writeStringToLocalStorage(
		cameraLayoutStorageKey(datasetId),
		JSON.stringify(layout),
	);
}

export function orderCamerasByPreference<Camera extends { camera: string }>(
	cameras: readonly Camera[],
	preferredCameraOrder: readonly string[],
): readonly Camera[] {
	const preferenceIndexByCamera = new Map(
		preferredCameraOrder.map((cameraName, preferenceIndex) => [
			cameraName,
			preferenceIndex,
		]),
	);
	return cameras
		.map((camera, originalIndex) => ({ camera, originalIndex }))
		.sort((leftCamera, rightCamera) => {
			const leftPreferenceIndex = preferenceIndexByCamera.get(
				leftCamera.camera.camera,
			);
			const rightPreferenceIndex = preferenceIndexByCamera.get(
				rightCamera.camera.camera,
			);
			if (leftPreferenceIndex === undefined) {
				return rightPreferenceIndex === undefined
					? leftCamera.originalIndex - rightCamera.originalIndex
					: 1;
			}
			if (rightPreferenceIndex === undefined) {
				return -1;
			}
			return leftPreferenceIndex - rightPreferenceIndex;
		})
		.map(({ camera }) => camera);
}

export function moveCameraToTargetPosition(
	currentCameraOrder: readonly string[],
	movingCameraName: string,
	targetCameraName: string,
): readonly string[] {
	if (movingCameraName === targetCameraName) {
		return currentCameraOrder;
	}
	const targetIndex = currentCameraOrder.indexOf(targetCameraName);
	if (targetIndex === -1) {
		return currentCameraOrder;
	}
	const nextCameraOrder = currentCameraOrder.filter(
		(cameraName) => cameraName !== movingCameraName,
	);
	if (nextCameraOrder.length === currentCameraOrder.length) {
		return currentCameraOrder;
	}
	nextCameraOrder.splice(targetIndex, 0, movingCameraName);
	return nextCameraOrder;
}

export function moveCameraByOffset(
	currentCameraOrder: readonly string[],
	cameraName: string,
	offset: -1 | 1,
): readonly string[] {
	const currentIndex = currentCameraOrder.indexOf(cameraName);
	const targetIndex = currentIndex + offset;
	if (
		currentIndex === -1 ||
		targetIndex < 0 ||
		targetIndex >= currentCameraOrder.length
	) {
		return currentCameraOrder;
	}
	const nextCameraOrder = [...currentCameraOrder];
	const [removedCameraName] = nextCameraOrder.splice(currentIndex, 1);
	if (removedCameraName === undefined) {
		return currentCameraOrder;
	}
	nextCameraOrder.splice(targetIndex, 0, removedCameraName);
	return nextCameraOrder;
}
