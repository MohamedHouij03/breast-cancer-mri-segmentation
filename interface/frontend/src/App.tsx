import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { CircleExclamationPoint, CloudUpload, X } from 'lucide-react';
import { ApiError, getModelStatus, segmentImage } from './api/client';
import type { ModelStatus } from './api/client';
import { AboutDialog } from './components/AboutDialog';
import { EmptyState } from './components/EmptyState';
import { Footer } from './components/Footer';
import { Header } from './components/Header';
import { Sidebar } from './components/Sidebar';
import { Workspace } from './components/Workspace';
import { IconButton } from './components/ui';
import { useViewport } from './hooks/useViewport';
import { baseName, buildMaskLayers, composeOverlay, downloadBlob, prepareFiles, revokeItem, revokeResult } from './lib/images';
import type { ImageItem, RejectedFile, ViewMode } from './types';

const ACCEPT = '.png,.jpg,.jpeg,image/png,image/jpeg';
const MODEL_POLL_MS = 10_000;

export default function App() {
  const [images, setImages] = useState<ImageItem[]>([]);
  const [currentId, setCurrentId] = useState<string | null>(null);
  const [rejected, setRejected] = useState<RejectedFile[]>([]);
  const [model, setModel] = useState<ModelStatus>({ state: 'checking' });
  const [viewMode, setViewMode] = useState<ViewMode>('compare');
  const [showMask, setShowMask] = useState(true);
  const [opacity, setOpacity] = useState(0.45);
  const [batch, setBatch] = useState<{ done: number; total: number } | null>(null);
  const [aboutOpen, setAboutOpen] = useState(false);
  const [dragActive, setDragActive] = useState(false);
  const [toast, setToast] = useState<string | null>(null);
  const [fullscreenRequest, setFullscreenRequest] = useState(0);
  const viewport = useViewport();
  const inputRef = useRef<HTMLInputElement>(null);

  const imagesRef = useRef(images);
  imagesRef.current = images;

  const index = images.findIndex((item) => item.id === currentId);
  const current = index >= 0 ? images[index] : undefined;
  const pendingCount = useMemo(() => images.filter((i) => i.status === 'idle' || i.status === 'error').length, [images]);

  // ---------- model service status ----------
  const refreshModel = useCallback(async () => setModel(await getModelStatus()), []);
  useEffect(() => {
    void refreshModel();
  }, [refreshModel]);
  useEffect(() => {
    if (model.state === 'ready') return;
    const timer = window.setInterval(() => void refreshModel(), MODEL_POLL_MS);
    return () => window.clearInterval(timer);
  }, [model.state, refreshModel]);

  // Release object URLs when the page closes.
  useEffect(() => () => imagesRef.current.forEach(revokeItem), []);

  useEffect(() => {
    if (!toast) return;
    const timer = window.setTimeout(() => setToast(null), 5000);
    return () => window.clearTimeout(timer);
  }, [toast]);

  // ---------- adding and removing images ----------
  const addFiles = useCallback(async (files: File[]) => {
    if (files.length === 0) return;
    const existing = imagesRef.current;
    const { added, rejected: refused } = await prepareFiles(files, new Set(existing.map((i) => i.key)), existing.length);
    setRejected(refused);
    if (added.length > 0) {
      setImages((prev) => [...prev, ...added]);
      setCurrentId((id) => (id && imagesRef.current.some((i) => i.id === id) ? id : added[0].id));
    }
  }, []);

  const openPicker = () => inputRef.current?.click();

  const removeImage = (id: string) => {
    const list = imagesRef.current;
    const position = list.findIndex((i) => i.id === id);
    if (position < 0 || list[position].status === 'running') return;
    revokeItem(list[position]);
    const rest = list.filter((i) => i.id !== id);
    setImages(rest);
    if (id === currentId) setCurrentId(rest[Math.min(position, rest.length - 1)]?.id ?? null);
  };

  const clearAll = () => {
    if (imagesRef.current.some((i) => i.status === 'running')) return;
    imagesRef.current.forEach(revokeItem);
    setImages([]);
    setCurrentId(null);
    setRejected([]);
    viewport.reset();
  };

  // ---------- segmentation ----------
  const patch = (id: string, changes: Partial<ImageItem>) =>
    setImages((prev) => prev.map((item) => (item.id === id ? { ...item, ...changes } : item)));

  const runOne = useCallback(async (id: string) => {
    const item = imagesRef.current.find((i) => i.id === id);
    if (!item || item.status === 'running') return;
    // A new run replaces the previous result, so a failure is never shown next to an outdated mask.
    revokeResult(item.result);
    patch(id, { status: 'running', error: undefined, result: undefined });
    try {
      const response = await segmentImage(item.file);
      if (response.width !== item.width || response.height !== item.height) {
        throw new Error('The returned mask does not match the image size.');
      }
      const layers = await buildMaskLayers(response.maskBlob, response.width, response.height);
      const result = {
        maskBlob: response.maskBlob,
        maskUrl: layers.maskUrl,
        fillUrl: layers.fillUrl,
        outlineUrl: layers.outlineUrl,
        areaPx: layers.areaPx,
        areaFraction: response.areaFraction,
        modelName: response.modelName,
      };
      const latest = imagesRef.current.find((i) => i.id === id);
      if (!latest) {
        revokeResult(result); // the image was removed meanwhile
        return;
      }
      revokeResult(latest.result);
      patch(id, { status: 'done', result, error: undefined });
    } catch (error) {
      const message = error instanceof Error ? error.message : 'Unexpected error.';
      patch(id, { status: 'error', error: message });
      if (error instanceof ApiError && (error.kind === 'offline' || error.kind === 'model')) void refreshModel();
    }
  }, [refreshModel]);

  const runAll = async () => {
    const ids = imagesRef.current.filter((i) => i.status === 'idle' || i.status === 'error').map((i) => i.id);
    if (ids.length === 0) return;
    setBatch({ done: 0, total: ids.length });
    for (let k = 0; k < ids.length; k++) {
      await runOne(ids[k]);
      setBatch({ done: k + 1, total: ids.length });
    }
    setBatch(null);
  };

  // ---------- export ----------
  const downloadMask = () => {
    if (!current?.result) return;
    downloadBlob(current.result.maskBlob, `${baseName(current.name)}_mask.png`);
  };
  const downloadOverlay = async () => {
    if (!current?.result) return;
    try {
      downloadBlob(await composeOverlay(current, opacity), `${baseName(current.name)}_overlay.png`);
    } catch {
      setToast('The overlay could not be exported. Please try again.');
    }
  };

  // ---------- navigation and shortcuts ----------
  const go = useCallback((step: number) => {
    const list = imagesRef.current;
    const position = list.findIndex((i) => i.id === currentId);
    const target = list[position + step];
    if (target) setCurrentId(target.id);
  }, [currentId]);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.defaultPrevented || event.ctrlKey || event.metaKey || event.altKey || aboutOpen || !current) return;
      const target = event.target as HTMLElement | null;
      if (target?.closest('input, textarea, select, [contenteditable="true"]')) return;
      switch (event.key) {
        case 'ArrowLeft': go(-1); break;
        case 'ArrowRight': go(1); break;
        case '+': case '=': viewport.zoomIn(); break;
        case '-': case '_': viewport.zoomOut(); break;
        case '0': viewport.reset(); break;
        case 's': case 'S': if (current.result) setShowMask((v) => !v); break;
        case 'f': case 'F': setFullscreenRequest((n) => n + 1); break;
        default: return;
      }
      event.preventDefault();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [aboutOpen, current, go, viewport]);

  // ---------- drop files anywhere on the page ----------
  useEffect(() => {
    let depth = 0;
    const hasFiles = (event: DragEvent) => Array.from(event.dataTransfer?.types ?? []).includes('Files');
    const onEnter = (event: DragEvent) => {
      if (!hasFiles(event)) return;
      event.preventDefault();
      depth++;
      setDragActive(true);
    };
    const onOver = (event: DragEvent) => {
      if (!hasFiles(event)) return;
      event.preventDefault();
      if (event.dataTransfer) event.dataTransfer.dropEffect = 'copy';
    };
    const onLeave = (event: DragEvent) => {
      if (!hasFiles(event)) return;
      depth = Math.max(0, depth - 1);
      if (depth === 0) setDragActive(false);
    };
    const onDrop = (event: DragEvent) => {
      if (!hasFiles(event)) return;
      event.preventDefault();
      depth = 0;
      setDragActive(false);
      void addFiles(Array.from(event.dataTransfer?.files ?? []));
    };
    window.addEventListener('dragenter', onEnter);
    window.addEventListener('dragover', onOver);
    window.addEventListener('dragleave', onLeave);
    window.addEventListener('drop', onDrop);
    return () => {
      window.removeEventListener('dragenter', onEnter);
      window.removeEventListener('dragover', onOver);
      window.removeEventListener('dragleave', onLeave);
      window.removeEventListener('drop', onDrop);
    };
  }, [addFiles]);

  return (
    <div className="flex min-h-full flex-col lg:h-full">
      <Header model={model} onOpenAbout={() => setAboutOpen(true)} />

      <main className="flex flex-1 flex-col lg:min-h-0 lg:flex-row">
        {current ? (
          <>
            <Sidebar
              images={images}
              currentId={currentId}
              rejected={rejected}
              pendingCount={pendingCount}
              canRunAll={model.state === 'ready' && batch === null && pendingCount > 0 && !images.some((i) => i.status === 'running')}
              batchProgress={batch}
              onSelect={setCurrentId}
              onRemove={removeImage}
              onClear={clearAll}
              onBrowse={openPicker}
              onRunAll={() => void runAll()}
              onDismissRejected={() => setRejected([])}
            />
            <Workspace
              item={current}
              index={index}
              count={images.length}
              model={model}
              viewport={viewport}
              viewMode={viewMode}
              showMask={showMask}
              opacity={opacity}
              busy={batch !== null}
              onViewMode={setViewMode}
              onToggleMask={() => setShowMask((v) => !v)}
              onOpacity={setOpacity}
              onPrev={() => go(-1)}
              onNext={() => go(1)}
              onRun={() => void runOne(current.id)}
              onDownloadMask={downloadMask}
              onDownloadOverlay={() => void downloadOverlay()}
              onRetryService={() => void refreshModel()}
              onOpenAbout={() => setAboutOpen(true)}
              fullscreenRequest={fullscreenRequest}
            />
          </>
        ) : (
          <EmptyState onBrowse={openPicker} rejected={rejected} onDismissRejected={() => setRejected([])} />
        )}
      </main>

      <Footer />

      <input
        ref={inputRef}
        type="file"
        accept={ACCEPT}
        multiple
        hidden
        aria-label="Upload MRI images"
        data-testid="file-input"
        onChange={(event) => {
          void addFiles(Array.from(event.target.files ?? []));
          event.target.value = '';
        }}
      />

      {dragActive && (
        <div className="pointer-events-none fixed inset-0 z-50 flex items-center justify-center bg-white/85 p-4">
          <div className="flex size-full flex-col items-center justify-center rounded-2xl border-2 border-dashed border-brand bg-brand-soft/60 text-center">
            <CloudUpload aria-hidden className="size-8 text-brand" />
            <p className="mt-3 text-lg font-semibold">Drop to add images</p>
            <p className="mt-1 text-sm text-ink-2">PNG, JPG or JPEG</p>
          </div>
        </div>
      )}

      {toast && (
        <div role="alert" className="fixed right-5 bottom-14 z-40 flex max-w-sm items-start gap-3 rounded-lg border border-red-200 bg-white px-4 py-3 text-sm shadow-lg">
          <CircleExclamationPoint aria-hidden className="mt-0.5 size-4 shrink-0 text-red-600" />
          <p className="flex-1 text-ink">{toast}</p>
          <IconButton label="Dismiss" onClick={() => setToast(null)} className="-m-1 size-6">
            <X className="size-3.5" />
          </IconButton>
        </div>
      )}

      <AboutDialog open={aboutOpen} model={model} onClose={() => setAboutOpen(false)} />
    </div>
  );
}
