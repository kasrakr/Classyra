/** An open square "C" with one notch in the signal color. */
export function BrandMark({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 24 24" fill="none" strokeWidth={4} className={className} aria-hidden>
      <path d="M20 4H4v16h16" stroke="currentColor" />
      <path d="M14 4h6" stroke="var(--signal)" />
    </svg>
  );
}

export function Brand() {
  return (
    <span className="inline-flex items-center gap-2 font-display text-lg font-bold tracking-tight">
      <BrandMark className="size-5" />
      Classyra
    </span>
  );
}
