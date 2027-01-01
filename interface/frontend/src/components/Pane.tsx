import { useEffect, useRef, useState } from 'react';
import type { PointerEvent as ReactPointerEvent, ReactNode } from 'react';
import { CircleExclamationPoint, RotateCcw, ScanLine } from 'lucide-react';
import type { ModelStatus } from '../api/client';
import type { Viewport } from '../hooks/useViewport';
import type { ImageItem, PaneKind } from '../types';
import { Button, Spinner } from './ui';

const LABELS: Record<PaneKind, string> = {
  original: 'Original MRI',
  mask: 'Predicted mask',
  overlay: 'Overlay',
};

interface PaneProps {
  kind: PaneKind;
  item: ImageItem;
  viewport: Viewport;
  showMask: boolean;
  opacity: number;
  model: ModelStatus;
  onRetry: () => void;
}

interface Layer {
  src: string;
  opacity?: number;
}

function Placeholder({ children }: { children: ReactNode }) {
  return (
    <div className="absolute inset-0 flex flex-col items-center justify-center gap-2 px-6 text-center text-sm text-white/70">
      {children}
    </div>
  );
}

function idleMessage(model: ModelStatus) {
  if (model.state === 'ready' || model.state === 'checking') return 'Run segmentation to generate the predicted mask.';
  if (model.state === 'unavailable') return 'Segmentation is unavailable until a trained model is connected.';
  return 'The segmentation service is not running.';
}

export function Pane({ kind, item, viewport, showMask, opacity, model, onRetry }: PaneProps) {
  const ref = useRef<HTMLDivElement>(null);
  const drag = useRef<{ x: number; y: number } | null>(null);
  const [dragging, setDragging] = useState(false);
  const { view, zoomAt, panBy, reset } = viewport;
  const result = item.result;

  // Wheel zoom needs a non-passive listener to stop the page from scrolling.
  useEffect(() => {
    const element = ref.current;
    if (!element) return;
    const onWheel = (event: WheelEvent) => {
      event.preventDefault();
      const rect = element.getBoundingClientRect();
      const unit = event.deltaMode === 1 ? 0.05 : 0.0015;
      zoomAt((event.clientX - rect.left) / rect.width, (event.clientY - rect.top) / rect.height, Math.exp(-event.deltaY * unit));
    };
    element.addEventListener('wheel', onWheel, { passive: false });
    return () => element.removeEventListener('wheel', onWheel);
  }, [zoomAt]);

  const onPointerDown = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (event.button !== 0 || view.scale <= 1) return;
    event.currentTarget.setPointerCapture(event.pointerId);
    drag.current = { x: event.clientX, y: event.clientY };
    setDragging(true);
  };
  const onPointerMove = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (!drag.current || !ref.current) return;
    const rect = ref.current.getBoundingClientRect();
    panBy((event.clientX - drag.current.x) / rect.width, (event.clientY - drag.current.y) / rect.height);
    drag.current = { x: event.clientX, y: event.clientY };
  };
  const endDrag = () => {
    drag.current = null;
    setDragging(false);
  };

  let layers: Layer[] = [];
  let placeholder: ReactNode = null;
  let note: string | null = null;

  if (kind === 'original') {
    layers = [{ src: item.url }];
  } else if (result) {
    layers =
      kind === 'mask'
        ? [{ src: result.maskUrl }]
        : [{ src: item.url }, ...(showMask ? [{ src: result.fillUrl, opacity }, { src: result.outlineUrl }] : [])];
    if (kind === 'overlay' && !showMask) note = 'Segmentation hidden';
  } else if (item.status === 'running') {
    if (kind === 'overlay') layers = [{ src: item.url, opacity: 0.35 }];
    placeholder = (
      <Placeholder>
        <Spinner className="size-6 text-white/80" />
        <span>Running segmentation…</span>
      </Placeholder>
    );
  } else if (item.status === 'error' && kind === 'overlay') {
    layers = [{ src: item.url }];
    note = 'No prediction';
  } else if (item.status === 'error') {
    placeholder = (
      <Placeholder>
        <CircleExclamationPoint aria-hidden className="size-6 text-red-300" />
        <span className="font-medium text-white/85">Segmentation failed</span>
        <span className="max-w-xs text-xs text-white/60">{item.error}</span>
        <Button size="sm" variant="secondary" className="mt-2" onClick={onRetry} disabled={model.state !== 'ready'}>
          <RotateCcw aria-hidden className="size-3.5" /> Try again
        </Button>
      </Placeholder>
    );
  } else if (kind === 'overlay') {
    layers = [{ src: item.url }];
    note = 'No prediction yet';
  } else {
    placeholder = (
      <Placeholder>
        <ScanLine aria-hidden className="size-6 text-white/50" />
        <span className="font-medium text-white/85">No prediction yet</span>
        <span className="max-w-xs text-xs text-white/60">{idleMessage(model)}</span>
      </Placeholder>
    );
  }

  const zoomed = view.scale > 1;
  const cursor = zoomed ? (dragging ? 'cursor-grabbing' : 'cursor-grab') : 'cursor-default';

  return (
    <div
      ref={ref}
      role="img"
      aria-label={`${LABELS[kind]} of ${item.name}`}
      data-pane={kind}
      className={`relative min-h-0 touch-none overflow-hidden rounded-lg bg-viewer select-none ${cursor}`}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={endDrag}
      onPointerCancel={endDrag}
      onDoubleClick={reset}
    >
      <div
        className="absolute inset-0 origin-top-left"
        style={{ transform: `translate(${view.x * 100}%, ${view.y * 100}%) scale(${view.scale})` }}
      >
        {layers.map((layer, i) => (
          <img
            key={`${layer.src}-${i}`}
            src={layer.src}
            alt=""
            draggable={false}
            className="pointer-events-none absolute inset-0 size-full object-contain"
            style={{ opacity: layer.opacity ?? 1, imageRendering: view.scale >= 3 ? 'pixelated' : 'auto' }}
          />
        ))}
      </div>

      {placeholder}

      <span className="pointer-events-none absolute top-2.5 left-2.5 rounded-md bg-black/55 px-2 py-1 text-[11px] font-medium tracking-wide text-white/85">
        {LABELS[kind]}
      </span>
      {note && (
        <span className="pointer-events-none absolute bottom-2.5 left-1/2 -translate-x-1/2 rounded-md bg-black/60 px-2.5 py-1 text-xs whitespace-nowrap text-white/80">
          {note}
        </span>
      )}
    </div>
  );
}
