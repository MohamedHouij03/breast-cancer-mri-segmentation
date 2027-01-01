import { Info, Lock } from 'lucide-react';

export function Footer() {
  return (
    <footer className="flex min-h-9 shrink-0 flex-wrap items-center justify-between gap-x-6 gap-y-1 border-t border-line px-5 py-2 text-xs text-ink-3">
      <p className="flex items-center gap-1.5">
        <Info aria-hidden className="size-3.5" />
        Academic research prototype — not intended for medical diagnosis.
      </p>
      <p className="flex items-center gap-1.5">
        <Lock aria-hidden className="size-3.5" />
        Images are processed on this computer and are never stored.
      </p>
    </footer>
  );
}
