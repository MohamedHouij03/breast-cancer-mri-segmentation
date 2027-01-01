import { TriangleExclamationPoint, X } from 'lucide-react';
import type { RejectedFile } from '../types';
import { IconButton } from './ui';

const SHOWN = 4;

export function RejectedNotice({ files, onDismiss, className = '' }: { files: RejectedFile[]; onDismiss: () => void; className?: string }) {
  if (files.length === 0) return null;
  return (
    <div role="alert" className={`rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs text-amber-950 ${className}`}>
      <div className="flex items-start gap-2">
        <TriangleExclamationPoint aria-hidden className="mt-px size-4 shrink-0 text-amber-600" />
        <div className="min-w-0 flex-1">
          <p className="font-medium">
            {files.length === 1 ? '1 file was not added' : `${files.length} files were not added`}
          </p>
          <ul className="mt-1 space-y-0.5 text-amber-900">
            {files.slice(0, SHOWN).map((file, i) => (
              <li key={`${file.name}-${i}`} className="break-words">
                <span className="font-medium">{file.name}</span>: {file.reason}
              </li>
            ))}
            {files.length > SHOWN && <li>and {files.length - SHOWN} more.</li>}
          </ul>
        </div>
        <IconButton label="Dismiss" onClick={onDismiss} className="-m-1 size-6 text-amber-800 hover:bg-amber-100 hover:text-amber-950">
          <X className="size-3.5" />
        </IconButton>
      </div>
    </div>
  );
}
