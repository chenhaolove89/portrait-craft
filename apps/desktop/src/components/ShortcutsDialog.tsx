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
      node.showModal?.();
    }
    return () => {
      if (node.open) node.close?.();
    };
  }, []);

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
      onClose={onClose}
      onPointerDown={(event) => {
        backdropPointerDownRef.current = event.target === event.currentTarget;
      }}
      onPointerUp={(event) => {
        if (backdropPointerDownRef.current && event.target === event.currentTarget) {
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
            <h1 id="shortcuts-title">快捷键</h1>
          </div>
          <button
            type="button"
            className="btn btn-glass btn-icon"
            aria-label="关闭快捷键面板"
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
          <span>提示：随时按 <kbd>?</kbd> 打开或关闭本速查面板</span>
          <button type="button" className="btn btn-glass-accent" onClick={onClose}>
            知道了
          </button>
        </footer>
      </div>
    </dialog>
  );
}
