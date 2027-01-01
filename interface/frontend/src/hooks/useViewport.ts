import { useCallback, useState } from 'react';

/**
 * Shared zoom and pan for all panes. x and y are the translation as a fraction of the pane size,
 * so panes of different sizes show the same region (CSS: translate(x*100%, y*100%) scale(s), origin 0 0).
 */
export interface ViewState {
  scale: number;
  x: number;
  y: number;
}

export const MIN_SCALE = 1;
export const MAX_SCALE = 12;
const ZOOM_STEP = 1.25;
const INITIAL: ViewState = { scale: 1, x: 0, y: 0 };

const clamp = (value: number, min: number, max: number) => Math.min(max, Math.max(min, value));

function constrain(view: ViewState): ViewState {
  const scale = clamp(view.scale, MIN_SCALE, MAX_SCALE);
  // keep the zoomed content covering the pane: x in [1 - scale, 0]
  return { scale, x: clamp(view.x, 1 - scale, 0), y: clamp(view.y, 1 - scale, 0) };
}

export function useViewport() {
  const [view, setView] = useState<ViewState>(INITIAL);

  /** Zoom by `factor`, keeping the point (px, py), in pane fractions, fixed on screen. */
  const zoomAt = useCallback((px: number, py: number, factor: number) => {
    setView((v) => {
      const scale = clamp(v.scale * factor, MIN_SCALE, MAX_SCALE);
      const k = scale / v.scale;
      return constrain({ scale, x: px - (px - v.x) * k, y: py - (py - v.y) * k });
    });
  }, []);

  const zoomIn = useCallback(() => zoomAt(0.5, 0.5, ZOOM_STEP), [zoomAt]);
  const zoomOut = useCallback(() => zoomAt(0.5, 0.5, 1 / ZOOM_STEP), [zoomAt]);
  const panBy = useCallback((dx: number, dy: number) => setView((v) => constrain({ ...v, x: v.x + dx, y: v.y + dy })), []);
  const reset = useCallback(() => setView(INITIAL), []);

  return { view, zoomAt, zoomIn, zoomOut, panBy, reset };
}

export type Viewport = ReturnType<typeof useViewport>;
