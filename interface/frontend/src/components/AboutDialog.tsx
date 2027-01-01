import { useEffect, useRef } from 'react';
import { Info, X } from 'lucide-react';
import type { ModelStatus } from '../api/client';
import { IconButton, Kbd } from './ui';

const SHORTCUTS: [string[], string][] = [
  [['←', '→'], 'Previous or next image'],
  [['+', '−'], 'Zoom in or out'],
  [['0'], 'Fit to panel'],
  [['S'], 'Show or hide the segmentation'],
  [['F'], 'Full screen'],
];

function modelText(model: ModelStatus) {
  switch (model.state) {
    case 'ready':
      return `Connected: ${model.name}.`;
    case 'unavailable':
      return 'No trained model is connected yet. Segmentation is disabled until one is installed.';
    case 'offline':
      return 'The local segmentation service is not running.';
    default:
      return 'Checking…';
  }
}

export function AboutDialog({ open, model, onClose }: { open: boolean; model: ModelStatus; onClose: () => void }) {
  const ref = useRef<HTMLDialogElement>(null);

  useEffect(() => {
    const dialog = ref.current;
    if (!dialog) return;
    if (open && !dialog.open) dialog.showModal();
    if (!open && dialog.open) dialog.close();
  }, [open]);

  return (
    <dialog
      ref={ref}
      onClose={onClose}
      onClick={(event) => event.target === ref.current && onClose()}
      aria-labelledby="about-title"
      className="m-auto w-[min(40rem,calc(100vw-2rem))] rounded-2xl border border-line bg-white p-0 text-ink shadow-xl backdrop:bg-ink/30"
    >
      <div className="flex items-start justify-between gap-4 border-b border-line px-6 py-4">
        <div>
          <h2 id="about-title" className="text-base font-semibold">About BreastSeg</h2>
          <p className="text-[13px] text-ink-3">Breast MRI lesion segmentation · academic project</p>
        </div>
        <IconButton label="Close" onClick={onClose}>
          <X className="size-4" />
        </IconButton>
      </div>

      <div className="max-h-[70vh] space-y-5 overflow-y-auto px-6 py-5 text-sm leading-relaxed text-ink-2">
        <section>
          <h3 className="mb-1 font-semibold text-ink">What it does</h3>
          <p>
            BreastSeg outlines lesions on single breast DCE-MRI slices. A deep-learning model trained for this project predicts a
            binary mask, which you can review next to the original image and export as PNG.
          </p>
        </section>

        <section>
          <h3 className="mb-1 font-semibold text-ink">Model</h3>
          <p>{modelText(model)}</p>
          <p className="mt-1">
            The model was trained on a small research dataset (9 patients) whose reference masks were generated automatically,
            not drawn by experts. Its predictions have not been validated by radiologists. It expects axial slices similar to
            the training images; other images give meaningless results.
          </p>
        </section>

        <section>
          <h3 className="mb-1 font-semibold text-ink">Privacy</h3>
          <p>
            Images are sent only to the segmentation service running on this computer. Nothing is stored or sent anywhere else;
            closing the page discards the images and results.
          </p>
        </section>

        <section>
          <h3 className="mb-2 font-semibold text-ink">Keyboard shortcuts</h3>
          <dl className="grid grid-cols-[auto_1fr] items-center gap-x-4 gap-y-2">
            {SHORTCUTS.map(([keys, action]) => (
              <div key={action} className="contents">
                <dt className="flex gap-1">{keys.map((key) => <Kbd key={key}>{key}</Kbd>)}</dt>
                <dd>{action}</dd>
              </div>
            ))}
          </dl>
        </section>

        <details className="rounded-lg border border-line px-4 py-3">
          <summary className="cursor-pointer text-[13px] font-medium text-ink">Technical setup</summary>
          <p className="mt-2 text-[13px]">
            The service loads the model from <code className="rounded bg-subtle px-1">training/results/final_model/best.pt</code>, or from
            the path in the <code className="rounded bg-subtle px-1">BREASTSEG_MODEL_PATH</code> environment variable. Restart the
            service after changing the model.
          </p>
        </details>

        <p className="flex items-start gap-2 rounded-lg bg-subtle px-4 py-3 text-[13px] text-ink">
          <Info aria-hidden className="mt-0.5 size-4 shrink-0 text-ink-3" />
          Academic research prototype — not intended for medical diagnosis.
        </p>
      </div>
    </dialog>
  );
}
