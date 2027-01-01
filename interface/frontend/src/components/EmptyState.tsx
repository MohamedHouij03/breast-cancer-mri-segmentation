import { ChevronRight, CloudUpload, ImagePlus } from 'lucide-react';
import type { RejectedFile } from '../types';
import { RejectedNotice } from './RejectedNotice';
import { Button } from './ui';

const STEPS = ['Upload MRI', 'Run segmentation', 'Review results', 'Export mask'];

interface EmptyStateProps {
  onBrowse: () => void;
  rejected: RejectedFile[];
  onDismissRejected: () => void;
}

export function EmptyState({ onBrowse, rejected, onDismissRejected }: EmptyStateProps) {
  return (
    <section className="flex flex-1 items-center justify-center px-6 py-12">
      <div className="w-full max-w-2xl">
        <div className="flex flex-col items-center rounded-2xl border-2 border-dashed border-line-strong px-8 py-14 text-center">
          <span className="mb-5 flex size-14 items-center justify-center rounded-full bg-brand-soft">
            <CloudUpload aria-hidden className="size-6 text-brand" />
          </span>
          <h1 className="text-xl font-semibold tracking-tight">Upload breast MRI images</h1>
          <p className="mt-2 max-w-md text-sm leading-relaxed text-ink-2">
            Drag and drop one or more MRI slices anywhere on this page, or browse your files.
          </p>
          <Button variant="primary" size="lg" className="mt-6" onClick={onBrowse}>
            <ImagePlus aria-hidden className="size-4" />
            Browse files
          </Button>
          <p className="mt-4 text-xs text-ink-3">PNG, JPG or JPEG · up to 20 MB per image · several images at once</p>
        </div>

        <RejectedNotice files={rejected} onDismiss={onDismissRejected} className="mt-4" />

        <ol aria-label="Workflow" className="mt-8 flex flex-wrap items-center justify-center gap-x-3 gap-y-2 text-[13px] text-ink-3">
          {STEPS.map((step, i) => (
            <li key={step} className="flex items-center gap-3">
              <span className="flex items-center gap-2">
                <span className="flex size-5 items-center justify-center rounded-full border border-line-strong text-[11px] font-semibold text-ink-2">
                  {i + 1}
                </span>
                {step}
              </span>
              {i < STEPS.length - 1 && <ChevronRight aria-hidden className="size-4 text-line-strong" />}
            </li>
          ))}
        </ol>
      </div>
    </section>
  );
}
