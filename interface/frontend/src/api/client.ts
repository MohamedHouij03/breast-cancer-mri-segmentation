/**
 * Integration layer with the local segmentation service (FastAPI + PyTorch, app/backend).
 * Every model call goes through this file. The service address defaults to the same origin
 * (/api); set VITE_API_URL to point elsewhere.
 */

export type ModelStatus =
  | { state: 'checking' }
  | { state: 'ready'; name: string }
  | { state: 'unavailable'; message: string }   // service running, no model installed
  | { state: 'offline' };                       // service not reachable

export interface SegmentationResponse {
  maskBlob: Blob;
  width: number;
  height: number;
  areaPx: number;
  areaFraction: number;
  modelName: string;
}

export type ApiErrorKind = 'offline' | 'model' | 'input' | 'server';

export class ApiError extends Error {
  readonly kind: ApiErrorKind;

  constructor(message: string, kind: ApiErrorKind) {
    super(message);
    this.name = 'ApiError';
    this.kind = kind;
  }
}

const API_BASE = ((import.meta.env.VITE_API_URL as string | undefined) ?? '').replace(/\/$/, '');

export async function getModelStatus(): Promise<ModelStatus> {
  try {
    const response = await fetch(`${API_BASE}/api/model`, { cache: 'no-store' });
    if (!response.ok) return { state: 'offline' };
    const data = (await response.json()) as { ready: boolean; name: string | null; message: string | null };
    return data.ready
      ? { state: 'ready', name: data.name ?? 'Segmentation model' }
      : { state: 'unavailable', message: data.message ?? 'No trained model is installed yet.' };
  } catch {
    return { state: 'offline' };
  }
}

function base64ToBlob(base64: string, type: string): Blob {
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return new Blob([bytes], { type });
}

export async function segmentImage(file: File): Promise<SegmentationResponse> {
  const form = new FormData();
  form.append('file', file, file.name);

  let response: Response;
  try {
    response = await fetch(`${API_BASE}/api/segment`, { method: 'POST', body: form });
  } catch {
    throw new ApiError('The segmentation service is not reachable. Make sure it is running, then try again.', 'offline');
  }

  if (!response.ok) {
    const detail = await response
      .json()
      .then((body: { detail?: unknown }) => (typeof body.detail === 'string' ? body.detail : null))
      .catch(() => null);
    if (response.status === 503) throw new ApiError(detail ?? 'The segmentation model is not available.', 'model');
    if ([400, 413, 415, 422].includes(response.status)) {
      throw new ApiError(detail ?? 'This image cannot be segmented.', 'input');
    }
    if (response.status === 502 || response.status === 504) {
      throw new ApiError('The segmentation service is not reachable. Make sure it is running, then try again.', 'offline');
    }
    throw new ApiError(detail ?? 'The segmentation service returned an unexpected error.', 'server');
  }

  const data = (await response.json()) as {
    mask_png: string;
    width: number;
    height: number;
    area_px: number;
    area_fraction: number;
    model_name: string;
  };
  return {
    maskBlob: base64ToBlob(data.mask_png, 'image/png'),
    width: data.width,
    height: data.height,
    areaPx: data.area_px,
    areaFraction: data.area_fraction,
    modelName: data.model_name,
  };
}
