import { useEffect, useRef, useState } from "react";
import type { ReactNode } from "react";

interface CollapsibleDetailsProps {
  className?: string;
  autoOpen: boolean;
  onOpenChange?: (open: boolean) => void;
  summary: ReactNode;
  children: ReactNode;
}

/**
 * Native `<details>` panel that auto-expands when `autoOpen` transitions from
 * `false` to `true` (e.g. switching to a photo/preset with active edits),
 * while respecting manual open/close toggles and never slamming shut when a
 * user drags a slider across 0 or clicks Reset.
 */
export function CollapsibleDetails({
  className,
  autoOpen,
  onOpenChange,
  summary,
  children,
}: CollapsibleDetailsProps) {
  const [open, setOpen] = useState(autoOpen);
  const prevAutoOpenRef = useRef(autoOpen);
  const onOpenChangeRef = useRef(onOpenChange);
  onOpenChangeRef.current = onOpenChange;

  useEffect(() => {
    if (autoOpen && !prevAutoOpenRef.current) {
      setOpen(true);
      onOpenChangeRef.current?.(true);
    }
    prevAutoOpenRef.current = autoOpen;
  }, [autoOpen]);

  return (
    <details
      className={className}
      open={open}
      onToggle={(event) => {
        const nextOpen = event.currentTarget.open;
        setOpen(nextOpen);
        onOpenChangeRef.current?.(nextOpen);
      }}
    >
      <summary>{summary}</summary>
      {children}
    </details>
  );
}
