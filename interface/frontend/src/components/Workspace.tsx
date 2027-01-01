import { useEffect, useRef, useState } from 'react';
import type { ComponentType, SVGProps } from 'react';
import {
  ChevronLeft, ChevronRight, CircleCheck, CircleExclamationPoint, Columns3, Download, Eye, EyeOff, Image as ImageIcon,
  Info, Layers, Maximize2, Minimize2, Play, RotateCcw, ScanLine, ServerOff, ZoomIn, ZoomOut,
} from 'lucide-react';
import type { ModelStatus } from '../api/client';
import { MAX_SCALE, MIN_SCALE } from '../hooks/useViewport';
import type { Viewport } from '../hooks/useViewport';
import type { ImageItem, PaneKind, ViewMode } from '../types';
import { Pane } from './Pane';
import { Button, Divider, IconButton, Spinner, focusRing } from './ui';

type Icon = ComponentType<SVGProps<SVGSVGElement>>;

const MODES: { id: ViewMode; label: string; icon: Icon }[] = [
  { id: 'compare', label: 'Compare', icon: Columns3 },
  { id: 'original', label: 'Original', icon: ImageIcon },
  { id: 'mask', label: 'Mask', icon: ScanLine },
  { id: 'overlay', label: 'Overlay', icon: Layers },
];

const percent = new Intl.NumberFormat('en', { style: 'percent', maximumFractionDigits: 1 });
const integer = new Intl.NumberFormat('en');

interface WorkspaceProps {
  item: ImageItem;
  index: number;
  count: number;
  model: ModelStatus;
  viewport: Viewport;
  viewMode: ViewMode;
  showMask: boolean;
  opacity: number;
  busy: boolean;
  onViewMode: (mode: ViewMode) => void;
  onToggleMask: () => void;
  onOpacity: (value: number) => void;
  onPrev: () => void;
  onNext: () => void;
  onRun: () => void;
  onDownloadMask: () => void;
  onDownloadOverlay: () => void;
  onRetryService: () => void;
  onOpenAbout: () => void;
  fullscreenRequest: number;
}

function ServiceBanner({ model, onRetry, onDetails }: { model: ModelStatus; onRetry: () => void; onDetails: () => void }) {
  if (model.state === 'offline') {
    return (
      <div role="status" className="mx-5 mt-3 flex flex-wrap items-center gap-3 rounded-lg border border-line bg-subtle px-4 py-2.5 text-[13px]">
        <ServerOff aria-hidden className="size-4 shrink-0 text-ink-3" />
        <p className="min-w-0 flex-1 text-ink-2">
          <span className="font-medium text-ink">Segmentation service not running.</span> Images can still be viewed. Start the
          local service, then retry.
        </p>
        <Button size="sm" onClick={onRetry}>Retry</Button>
      </div>
    );
  }
  if (model.state === 'unavailable') {
    return (
      <div role="status" className="mx-5 mt-3 flex flex-wrap items-center gap-3 rounded-lg border border-blue-100 bg-brand-soft px-4 py-2.5 text-[13px]">
        <Info aria-hidden className="size-4 shrink-0 text-brand" />
        <p className="min-w-0 flex-1 text-ink-2">
          <span className="font-medium text-ink">No trained model connected.</span> Images can be viewed; segmentation becomes
          available once the model is installed.
        </p>
        <Button size="sm" onClick={onDetails}>Details</Button>
      </div>
    );
  }
  return null;
}

function ResultStatus({ item, model }: { item: ImageItem; model: ModelStatus }) {
  if (item.status === 'running') {
    return (
      <span className="flex items-center gap-2 text-brand">
        <Spinner /> Running segmentation…
      </span>
    );
  }
  if (item.status === 'error') {
    return (
      <span className="flex items-center gap-2 text-red-700">
        <CircleExclamationPoint aria-hidden className="size-4" /> Segmentation failed: {item.error}
      </span>
    );
  }
  if (item.result) {
    const { areaPx, areaFraction, modelName } = item.result;
    return (
      <span className="flex flex-wrap items-center gap-x-2 gap-y-1">
        <CircleCheck aria-hidden className="size-4 text-emerald-600" />
        <span className="font-medium text-ink">Segmentation complete</span>
        <span className="text-ink-3">·</span>
        <span className="text-ink-2">
          {areaPx > 0
            ? `Segmented area ${integer.format(areaPx)} px (${percent.format(areaFraction)} of the image)`
            : 'No region was segmented in this image'}
        </span>
        <span className="text-ink-3">·</span>
        <span className="text-ink-3">Predicted by {modelName}</span>
      </span>
    );
  }
  return (
    <span className="text-ink-3">
      {model.state === 'ready' ? 'Not segmented yet. Run segmentation to see the predicted mask.' : 'Not segmented.'}
    </span>
  );
}

export function Workspace(props: WorkspaceProps) {
  const { item, index, count, model, viewport, viewMode, showMask, opacity, busy } = props;
  const viewerRef = useRef<HTMLDivElement>(null);
  const [fullscreen, setFullscreen] = useState(false);
  const hasResult = Boolean(item.result);
  const canRun = model.state === 'ready' && item.status !== 'running' && !busy;
  const panes: PaneKind[] = viewMode === 'compare' ? ['original', 'mask', 'overlay'] : [viewMode];

  useEffect(() => {
    const onChange = () => setFullscreen(document.fullscreenElement === viewerRef.current);
    document.addEventListener('fullscreenchange', onChange);
    return () => document.removeEventListener('fullscreenchange', onChange);
  }, []);

  const toggleFullscreen = () => {
    if (document.fullscreenElement) void document.exitFullscreen();
    else void viewerRef.current?.requestFullscreen().catch(() => undefined);
  };

  // The keyboard shortcut (F) is handled in App and forwarded as a counter.
  const lastRequest = useRef(props.fullscreenRequest);
  useEffect(() => {
    if (props.fullscreenRequest !== lastRequest.current) {
      lastRequest.current = props.fullscreenRequest;
      toggleFullscreen();
    }
  }, [props.fullscreenRequest]);

  const runTitle =
    model.state === 'ready' ? 'Segment this image' : model.state === 'unavailable' ? 'No trained model is connected' : 'The segmentation service is not running';

  const gridClass =
    viewMode === 'compare'
      ? 'grid-cols-1 auto-rows-[55vh] md:grid-cols-3 md:auto-rows-auto md:h-[60vh]'
      : 'grid-cols-1 h-[65vh] min-h-80';

  return (
    <section aria-label="Segmentation workspace" className="flex min-w-0 flex-1 flex-col lg:min-h-0">
      {/* Image bar: navigation, export, run */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-line px-5 py-3">
        <div className="flex min-w-0 items-center gap-3">
          <div className="flex items-center rounded-lg border border-line">
            <IconButton label="Previous image (←)" onClick={props.onPrev} disabled={index === 0}>
              <ChevronLeft className="size-4" />
            </IconButton>
            <Divider className="h-5" />
            <IconButton label="Next image (→)" onClick={props.onNext} disabled={index >= count - 1}>
              <ChevronRight className="size-4" />
            </IconButton>
          </div>
          <div className="min-w-0">
            <p className="truncate text-sm font-semibold" title={item.name}>{item.name}</p>
            <p className="text-xs text-ink-3">
              Image {index + 1} of {count} · {item.width} × {item.height} px
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <span className="mr-0.5 hidden text-xs font-medium text-ink-3 xl:inline">Export</span>
          <Button onClick={props.onDownloadMask} disabled={!hasResult} title="Download the binary mask (PNG)">
            <Download aria-hidden className="size-4" /> Mask
          </Button>
          <Button onClick={props.onDownloadOverlay} disabled={!hasResult} title="Download the image with the overlay (PNG)">
            <Download aria-hidden className="size-4" /> Overlay
          </Button>
          <Divider className="mx-1 max-sm:hidden" />
          <Button variant="primary" size="lg" onClick={props.onRun} disabled={!canRun} title={runTitle}>
            {item.status === 'running' ? (
              <>
                <Spinner /> Segmenting…
              </>
            ) : (
              <>
                <Play aria-hidden className="size-4 fill-current" /> {hasResult ? 'Run again' : 'Run segmentation'}
              </>
            )}
          </Button>
        </div>
      </div>

      <ServiceBanner model={model} onRetry={props.onRetryService} onDetails={props.onOpenAbout} />

      {/* Viewer block (this is what goes full screen) */}
      <div ref={viewerRef} className="flex min-h-0 flex-1 flex-col bg-white">
        <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2 px-5 py-2.5">
          <div role="group" aria-label="View" className="inline-flex rounded-lg border border-line bg-subtle p-0.5">
            {MODES.map(({ id, label, icon: ModeIcon }) => (
              <button
                key={id}
                type="button"
                aria-pressed={viewMode === id}
                onClick={() => props.onViewMode(id)}
                className={`inline-flex h-7 items-center gap-1.5 rounded-md px-2.5 text-[13px] text-ink-2 transition-colors hover:text-ink aria-pressed:bg-white aria-pressed:font-medium aria-pressed:text-ink aria-pressed:shadow-sm aria-pressed:ring-1 aria-pressed:ring-line ${focusRing}`}
              >
                <ModeIcon aria-hidden className="size-3.5" />
                {label}
              </button>
            ))}
          </div>

          <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
            <button
              type="button"
              aria-pressed={showMask}
              onClick={props.onToggleMask}
              disabled={!hasResult}
              title="Show or hide the segmentation (S)"
              className={`inline-flex h-8 items-center gap-1.5 rounded-md px-2 text-[13px] text-ink-2 transition-colors hover:bg-subtle hover:text-ink disabled:cursor-not-allowed disabled:opacity-40 disabled:hover:bg-transparent ${focusRing}`}
            >
              {showMask ? <Eye aria-hidden className="size-4" /> : <EyeOff aria-hidden className="size-4" />}
              Segmentation
            </button>
            <label className={`flex items-center gap-2 text-[13px] text-ink-2 ${!hasResult || !showMask ? 'opacity-40' : ''}`}>
              Opacity
              <input
                type="range"
                min={0}
                max={100}
                step={5}
                value={Math.round(opacity * 100)}
                onChange={(event) => props.onOpacity(Number(event.target.value) / 100)}
                disabled={!hasResult || !showMask}
                aria-valuetext={`${Math.round(opacity * 100)} percent`}
                className="h-1.5 w-28 cursor-pointer accent-brand disabled:cursor-not-allowed"
              />
              <span className="w-9 text-right text-ink-3 tabular-nums">{Math.round(opacity * 100)}%</span>
            </label>

            <Divider className="max-sm:hidden" />

            <div className="flex items-center gap-0.5">
              <IconButton label="Zoom out (−)" onClick={viewport.zoomOut} disabled={viewport.view.scale <= MIN_SCALE}>
                <ZoomOut className="size-4" />
              </IconButton>
              <button
                type="button"
                onClick={viewport.reset}
                title="Fit to panel (0)"
                aria-label={`Zoom ${Math.round(viewport.view.scale * 100)} percent. Fit to panel.`}
                className={`h-8 min-w-14 rounded-md px-1.5 text-[13px] text-ink-2 tabular-nums hover:bg-subtle hover:text-ink ${focusRing}`}
              >
                {Math.round(viewport.view.scale * 100)}%
              </button>
              <IconButton label="Zoom in (+)" onClick={viewport.zoomIn} disabled={viewport.view.scale >= MAX_SCALE}>
                <ZoomIn className="size-4" />
              </IconButton>
              <IconButton label="Reset view (0)" onClick={viewport.reset}>
                <RotateCcw className="size-4" />
              </IconButton>
              <IconButton label={fullscreen ? 'Exit full screen (F)' : 'Full screen (F)'} onClick={toggleFullscreen}>
                {fullscreen ? <Minimize2 className="size-4" /> : <Maximize2 className="size-4" />}
              </IconButton>
            </div>
          </div>
        </div>

        <div className={`grid gap-3 px-5 lg:h-auto lg:min-h-0 lg:flex-1 ${gridClass}`}>
          {panes.map((kind) => (
            <Pane
              key={kind}
              kind={kind}
              item={item}
              viewport={viewport}
              showMask={showMask}
              opacity={opacity}
              model={model}
              onRetry={props.onRun}
            />
          ))}
        </div>

        <div className="mt-3 flex flex-wrap items-center justify-between gap-x-6 gap-y-1 border-t border-line px-5 py-2 text-[13px]">
          <div aria-live="polite" className="min-w-0">
            <ResultStatus item={item} model={model} />
          </div>
          <p className="hidden text-xs text-ink-3 lg:block">Scroll to zoom · Drag to pan · Double-click to reset</p>
        </div>
      </div>
    </section>
  );
}
