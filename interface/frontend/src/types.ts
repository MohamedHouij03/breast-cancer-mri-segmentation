export type ViewMode = 'compare' | 'original' | 'mask' | 'overlay';
export type PaneKind = Exclude<ViewMode, 'compare'>;
export type ImageStatus = 'idle' | 'running' | 'done' | 'error';

/** Output of a real model inference, turned into displayable layers. */
export interface SegmentationOutput {
  maskBlob: Blob;        // binary mask PNG (0 / 255) at the original image size, as returned by the API
  maskUrl: string;       // object URL of maskBlob
  fillUrl: string;       // pink RGBA fill layer for the overlay
  outlineUrl: string;    // pink RGBA contour layer for the overlay
  areaPx: number;
  areaFraction: number;
  modelName: string;
}

export interface ImageItem {
  id: string;
  key: string;           // name + size + date, to skip duplicates
  file: File;
  name: string;
  url: string;           // object URL of the original file
  width: number;
  height: number;
  status: ImageStatus;
  result?: SegmentationOutput;
  error?: string;
}

export interface RejectedFile {
  name: string;
  reason: string;
}
