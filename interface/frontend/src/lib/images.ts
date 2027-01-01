import type { ImageItem, RejectedFile, SegmentationOutput } from '../types';

export const MAX_FILE_BYTES = 20 * 1024 * 1024;
export const MAX_IMAGES = 200;
const MIN_SIDE = 16;
const MAX_SIDE = 4096;
const EXTENSIONS = ['png', 'jpg', 'jpeg'];

// Overlay colours: awareness pink, readable on grayscale MRI.
const FILL_RGB = [236, 72, 153] as const;     // #EC4899
const OUTLINE_RGB = [249, 168, 212] as const; // #F9A8D4

let nextId = 0;

const extensionOf = (name: string) => (name.includes('.') ? name.split('.').pop()!.toLowerCase() : '');
export const baseName = (name: string) => name.replace(/\.[^.]+$/, '');
export const fileKey = (file: File) => `${file.name}|${file.size}|${file.lastModified}`;

async function sniffFormat(file: File): Promise<'png' | 'jpeg' | null> {
  const b = new Uint8Array(await file.slice(0, 8).arrayBuffer());
  if (b[0] === 0x89 && b[1] === 0x50 && b[2] === 0x4e && b[3] === 0x47) return 'png';
  if (b[0] === 0xff && b[1] === 0xd8 && b[2] === 0xff) return 'jpeg';
  return null;
}

export function loadImage(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error('The image could not be decoded.'));
    image.src = url;
  });
}

/** Validates dropped or selected files and turns the valid ones into image items. */
export async function prepareFiles(
  files: File[],
  existingKeys: Set<string>,
  existingCount: number,
): Promise<{ added: ImageItem[]; rejected: RejectedFile[] }> {
  const added: ImageItem[] = [];
  const rejected: RejectedFile[] = [];
  const keys = new Set(existingKeys);

  for (const file of files) {
    const name = file.name || 'unnamed file';
    const reject = (reason: string) => rejected.push({ name, reason });
    const ext = extensionOf(name);

    if (ext === 'dcm' || ext === 'dicom') { reject('DICOM is not supported yet. Export the slice as PNG or JPG.'); continue; }
    if (!EXTENSIONS.includes(ext)) { reject('Unsupported format. Use PNG, JPG or JPEG.'); continue; }
    if (file.size === 0) { reject('The file is empty.'); continue; }
    if (file.size > MAX_FILE_BYTES) { reject('The file is larger than 20 MB.'); continue; }
    const key = fileKey(file);
    if (keys.has(key)) { reject('Already added.'); continue; }
    if (existingCount + added.length >= MAX_IMAGES) { reject(`Limit of ${MAX_IMAGES} images reached.`); continue; }
    if (!(await sniffFormat(file))) { reject('The file content is not a PNG or JPEG image.'); continue; }

    const url = URL.createObjectURL(file);
    try {
      const image = await loadImage(url);
      const { naturalWidth: width, naturalHeight: height } = image;
      if (Math.min(width, height) < MIN_SIDE || Math.max(width, height) > MAX_SIDE) {
        URL.revokeObjectURL(url);
        reject(`Image size ${width} × ${height} is outside the supported range (${MIN_SIDE} to ${MAX_SIDE} pixels).`);
        continue;
      }
      keys.add(key);
      added.push({ id: `img-${++nextId}`, key, file, name, url, width, height, status: 'idle' });
    } catch {
      URL.revokeObjectURL(url);
      reject('The image could not be read. The file may be damaged.');
    }
  }
  return { added, rejected };
}

function canvasToBlob(canvas: HTMLCanvasElement): Promise<Blob> {
  return new Promise((resolve, reject) =>
    canvas.toBlob((blob) => (blob ? resolve(blob) : reject(new Error('The image could not be encoded.'))), 'image/png'),
  );
}

function makeCanvas(width: number, height: number) {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext('2d', { willReadFrequently: true });
  if (!context) throw new Error('Canvas is not available in this browser.');
  return { canvas, context };
}

/** Builds the overlay layers (fill and contour) from the binary mask returned by the model. */
export async function buildMaskLayers(
  maskBlob: Blob,
  width: number,
  height: number,
): Promise<Pick<SegmentationOutput, 'maskUrl' | 'fillUrl' | 'outlineUrl'> & { areaPx: number }> {
  const bitmap = await createImageBitmap(maskBlob, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
  if (bitmap.width !== width || bitmap.height !== height) {
    bitmap.close();
    throw new Error('The returned mask does not match the image size.');
  }
  const { canvas, context } = makeCanvas(width, height);
  context.drawImage(bitmap, 0, 0);
  bitmap.close();
  const source = context.getImageData(0, 0, width, height).data;

  const inside = new Uint8Array(width * height);
  let areaPx = 0;
  for (let i = 0; i < inside.length; i++) {
    if (source[i * 4] > 127) {
      inside[i] = 1;
      areaPx++;
    }
  }

  const fill = context.createImageData(width, height);
  const outline = context.createImageData(width, height);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = y * width + x;
      if (!inside[i]) continue;
      const p = i * 4;
      fill.data.set([FILL_RGB[0], FILL_RGB[1], FILL_RGB[2], 255], p);
      const edge =
        x === 0 || y === 0 || x === width - 1 || y === height - 1 ||
        !inside[i - 1] || !inside[i + 1] || !inside[i - width] || !inside[i + width];
      if (edge) outline.data.set([OUTLINE_RGB[0], OUTLINE_RGB[1], OUTLINE_RGB[2], 255], p);
    }
  }

  context.putImageData(fill, 0, 0);
  const fillBlob = await canvasToBlob(canvas);
  context.clearRect(0, 0, width, height);
  context.putImageData(outline, 0, 0);
  const outlineBlob = await canvasToBlob(canvas);

  return {
    maskUrl: URL.createObjectURL(maskBlob),
    fillUrl: URL.createObjectURL(fillBlob),
    outlineUrl: URL.createObjectURL(outlineBlob),
    areaPx,
  };
}

/** Original image + mask fill at the chosen opacity + contour, at the original resolution. */
export async function composeOverlay(item: ImageItem, opacity: number): Promise<Blob> {
  if (!item.result) throw new Error('No segmentation result for this image.');
  const [base, fill, outline] = await Promise.all([
    loadImage(item.url),
    loadImage(item.result.fillUrl),
    loadImage(item.result.outlineUrl),
  ]);
  const { canvas, context } = makeCanvas(item.width, item.height);
  context.drawImage(base, 0, 0, item.width, item.height);
  context.globalAlpha = opacity;
  context.drawImage(fill, 0, 0);
  context.globalAlpha = 1;
  context.drawImage(outline, 0, 0);
  return canvasToBlob(canvas);
}

export function downloadBlob(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}

export function revokeResult(result?: SegmentationOutput) {
  if (!result) return;
  URL.revokeObjectURL(result.maskUrl);
  URL.revokeObjectURL(result.fillUrl);
  URL.revokeObjectURL(result.outlineUrl);
}

export function revokeItem(item: ImageItem) {
  URL.revokeObjectURL(item.url);
  revokeResult(item.result);
}
