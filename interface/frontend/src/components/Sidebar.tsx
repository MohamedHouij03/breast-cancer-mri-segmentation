import { CircleCheck, CircleExclamationPoint, CloudUpload, Play, X } from 'lucide-react';
import type { ImageItem, RejectedFile } from '../types';
import { RejectedNotice } from './RejectedNotice';
import { Button, Spinner, focusRing } from './ui';

function StatusLine({ item }: { item: ImageItem }) {
  switch (item.status) {
    case 'running':
      return (
        <span className="flex items-center gap-1.5 text-brand">
          <Spinner className="size-3.5" /> Segmenting…
        </span>
      );
    case 'done':
      return (
        <span className="flex items-center gap-1.5 text-emerald-700">
          <CircleCheck aria-hidden className="size-3.5" /> Segmented
        </span>
      );
    case 'error':
      return (
        <span className="flex items-center gap-1.5 text-red-700">
          <CircleExclamationPoint aria-hidden className="size-3.5" /> Failed
        </span>
      );
    default:
      return <span className="text-ink-3">Not segmented</span>;
  }
}

interface SidebarProps {
  images: ImageItem[];
  currentId: string | null;
  rejected: RejectedFile[];
  pendingCount: number;
  canRunAll: boolean;
  batchProgress: { done: number; total: number } | null;
  onSelect: (id: string) => void;
  onRemove: (id: string) => void;
  onClear: () => void;
  onBrowse: () => void;
  onRunAll: () => void;
  onDismissRejected: () => void;
}

export function Sidebar(props: SidebarProps) {
  const { images, currentId, rejected, pendingCount, canRunAll, batchProgress } = props;

  return (
    <aside className="flex w-full shrink-0 flex-col border-b border-line lg:w-72 lg:border-r lg:border-b-0">
      <div className="flex items-center justify-between px-4 pt-4 pb-3">
        <h2 className="flex items-center gap-2 text-[13px] font-semibold">
          Images
          <span className="rounded-full bg-subtle px-2 py-0.5 text-xs font-medium text-ink-3 ring-1 ring-line">{images.length}</span>
        </h2>
        <button
          type="button"
          onClick={props.onClear}
          disabled={batchProgress !== null}
          className={`rounded text-xs text-ink-3 hover:text-ink disabled:opacity-40 ${focusRing}`}
        >
          Clear all
        </button>
      </div>

      <div className="px-4">
        <button
          type="button"
          onClick={props.onBrowse}
          className={`flex w-full flex-col items-center rounded-xl border border-dashed border-line-strong px-4 py-4 text-center transition-colors hover:border-brand hover:bg-brand-soft/50 ${focusRing}`}
        >
          <CloudUpload aria-hidden className="size-5 text-brand" />
          <span className="mt-1.5 text-sm font-medium">Add images</span>
          <span className="text-xs text-ink-3">Drop files here or click to browse</span>
        </button>
      </div>

      <RejectedNotice files={rejected} onDismiss={props.onDismissRejected} className="mx-4 mt-3" />

      <ul aria-label="Uploaded images" className="mt-3 flex-1 space-y-0.5 overflow-y-auto px-2 pb-2 max-lg:max-h-64">
        {images.map((item, index) => {
          const selected = item.id === currentId;
          return (
            <li key={item.id} className="group relative">
              <button
                type="button"
                onClick={() => props.onSelect(item.id)}
                aria-current={selected ? 'true' : undefined}
                className={`flex w-full items-center gap-3 rounded-lg p-2 pr-9 text-left transition-colors ${focusRing} ${
                  selected ? 'bg-brand-soft ring-1 ring-blue-200' : 'hover:bg-subtle'
                }`}
              >
                <span className="relative size-12 shrink-0 overflow-hidden rounded-md bg-viewer">
                  <img src={item.url} alt="" className="absolute inset-0 size-full object-contain" draggable={false} />
                  {item.result && (
                    <img src={item.result.fillUrl} alt="" className="absolute inset-0 size-full object-contain opacity-60" draggable={false} />
                  )}
                </span>
                <span className="min-w-0 flex-1 text-[13px]">
                  <span className="block truncate font-medium" title={item.name}>
                    <span className="sr-only">Image {index + 1}: </span>
                    {item.name}
                  </span>
                  <span className="mt-0.5 block text-xs">
                    <StatusLine item={item} />
                  </span>
                </span>
              </button>
              <button
                type="button"
                onClick={() => props.onRemove(item.id)}
                disabled={item.status === 'running'}
                aria-label={`Remove ${item.name}`}
                title="Remove"
                className={`absolute top-1/2 right-2 flex size-6 -translate-y-1/2 items-center justify-center rounded-md text-ink-3 opacity-0 transition-opacity hover:bg-white hover:text-ink group-hover:opacity-100 focus-visible:opacity-100 disabled:hidden ${focusRing}`}
              >
                <X className="size-3.5" />
              </button>
            </li>
          );
        })}
      </ul>

      {images.length > 1 && (
        <div className="border-t border-line p-3">
          <Button variant="secondary" className="w-full" onClick={props.onRunAll} disabled={!canRunAll}>
            {batchProgress ? (
              <>
                <Spinner /> Segmenting {Math.min(batchProgress.done + 1, batchProgress.total)} of {batchProgress.total}…
              </>
            ) : (
              <>
                <Play aria-hidden className="size-4" />
                {pendingCount > 0 ? `Run on all images (${pendingCount})` : 'All images segmented'}
              </>
            )}
          </Button>
        </div>
      )}
    </aside>
  );
}
