import { tr } from "../i18n";
import { useEffect, useRef } from "react";
import { Keyboard, X } from "lucide-react";
import { SHORTCUT_GROUPS } from "../services/shortcuts";

interface ShortcutsDialogProps {
  onClose: () => void;
}

export function ShortcutsDialog({ onClose }: ShortcutsDialogProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const backdropPointerDownRef = useRef(false);

  useEffect(() => {
    const node = dialogRef.current;
    if (!node) return;
    if (!node.open) {
      try {
        node.showModal?.();
      } catch {
        node.setAttribute("open", "true");
      }
    }
  }, []);

  const isPointerOutside = (event: React.PointerEvent<HTMLDialogElement>): boolean => {
    const node = dialogRef.current;
    if (!node) return false;
    const rect = node.getBoundingClientRect();
    return (
      event.clientX < rect.left ||
      event.clientX > rect.right ||
      event.clientY < rect.top ||
      event.clientY > rect.bottom
    );
  };

  return (
    <dialog
      ref={dialogRef}
      className="shortcuts-dialog pc-glass-dialog"
      aria-labelledby="shortcuts-title"
      {...({ closedby: "any" } as Record<string, unknown>)}
      onCancel={(event) => {
        event.preventDefault();
        onClose();
      }}
      onClose={(event) => {
        if (event.currentTarget.open) return;
        onClose();
      }}
      onPointerDown={(event) => {
        backdropPointerDownRef.current = isPointerOutside(event);
      }}
      onPointerUp={(event) => {
        if (backdropPointerDownRef.current && isPointerOutside(event)) {
          onClose();
        }
        backdropPointerDownRef.current = false;
      }}
      onPointerCancel={() => {
        backdropPointerDownRef.current = false;
      }}
    >
      <div className="shortcuts-shell">
        <header className="shortcuts-header">
          <div className="shortcuts-title-wrap">
            <Keyboard size={18} className="accent-icon" aria-hidden="true" />
            <h1 id="shortcuts-title">{tr("appSettingsDialog.keyboardShortcuts")}</h1>
          </div>
          <button
            type="button"
            className="btn btn-glass btn-icon"
            aria-label={tr("shortcutsDialog.closeShortcuts")}
            autoFocus
            onClick={onClose}
          >
            <X size={15} aria-hidden="true" />
          </button>
        </header>

        <div className="shortcuts-grid">
          {SHORTCUT_GROUPS.map((group) => (
            <section key={group.title} className="shortcuts-group">
              <h2>{group.title}</h2>
              <dl className="shortcuts-list">
                {group.items.map((item) => (
                  <div key={item.desc} className="shortcut-row">
                    <dt>
                      {item.keys.map((key, idx) => (
                        <span key={key} className="shortcut-key-seq">
                          {idx > 0 && <span className="shortcut-plus">+</span>}
                          <kbd>{key}</kbd>
                        </span>
                      ))}
                    </dt>
                    <dd>{item.desc}</dd>
                  </div>
                ))}
              </dl>
            </section>
          ))}
        </div>

        <footer className="shortcuts-footer">
          <span>{tr("shortcutsDialog.press")} <kbd>?</kbd> {tr("shortcutsDialog.toToggleThisPanel")}</span>
          <button type="button" className="btn btn-glass-accent" onClick={onClose}>
            {tr("shortcutsDialog.gotIt")}
          </button>
        </footer>
      </div>
    </dialog>
  );
}
