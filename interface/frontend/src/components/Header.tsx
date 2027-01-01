import { Ribbon } from 'lucide-react';
import type { ModelStatus } from '../api/client';
import { focusRing } from './ui';

const STATUS: Record<ModelStatus['state'], { dot: string; label: string }> = {
  checking: { dot: 'bg-line-strong', label: 'Checking model…' },
  ready: { dot: 'bg-emerald-600', label: 'Model ready' },
  unavailable: { dot: 'bg-amber-500', label: 'No model connected' },
  offline: { dot: 'bg-red-600', label: 'Service offline' },
};

interface HeaderProps {
  model: ModelStatus;
  onOpenAbout: () => void;
}

export function Header({ model, onOpenAbout }: HeaderProps) {
  const status = STATUS[model.state];
  const navItem =
    'relative flex h-14 items-center rounded-lg px-3 text-sm focus-visible:outline-2 focus-visible:-outline-offset-[12px] focus-visible:outline-brand';

  return (
    <header className="flex h-14 shrink-0 items-center justify-between gap-4 border-b border-line px-5">
      <div className="flex min-w-0 items-center gap-6">
        <div className="flex items-center gap-3">
          <span className="flex size-8 items-center justify-center rounded-lg bg-accent-soft ring-1 ring-pink-100">
            <Ribbon aria-hidden className="size-[18px] text-accent" strokeWidth={2} />
          </span>
          <span className="flex items-baseline gap-2.5">
            <span className="text-[15px] font-semibold tracking-tight">BreastSeg</span>
            <span className="hidden text-[13px] text-ink-3 sm:inline">MRI lesion segmentation</span>
          </span>
        </div>

        <nav aria-label="Main" className="hidden items-center md:flex">
          <span aria-current="page" className={`${navItem} font-medium text-ink`}>
            Workspace
            <span aria-hidden className="absolute inset-x-3 bottom-0 h-0.5 rounded-full bg-brand" />
          </span>
          <button type="button" onClick={onOpenAbout} className={`${navItem} text-ink-2 hover:text-ink`}>
            About
          </button>
        </nav>
      </div>

      <button
        type="button"
        onClick={onOpenAbout}
        aria-label={`Model status: ${status.label}. Show details.`}
        className={`inline-flex h-8 shrink-0 items-center gap-2 rounded-full border border-line px-3 text-[13px] text-ink-2 transition-colors hover:bg-subtle ${focusRing}`}
      >
        <span aria-hidden className={`size-2 rounded-full ${status.dot}`} />
        {status.label}
      </button>
    </header>
  );
}
