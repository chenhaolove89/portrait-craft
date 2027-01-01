import { useRef, useState, type FormEvent } from "react";
import { CheckCircle2, ExternalLink, Loader2, Send, X } from "lucide-react";
import { COPY, format, type Lang } from "../i18n";
import { CATEGORIES, PLATFORMS, feedbackPageUrl, type CategoryKey, type PlatformKey } from "../../shared/feedback";
import { publicIssueUrl, feedbackError } from "../data/feedback";
import { useModalDialog } from "../hooks/useModalDialog";

interface FeedbackWidgetProps {
  lang: Lang;
  latestTag: string;
  open: boolean;
  onClose: () => void;
  onToast: (msg: string) => void;
}

const DEFAULT_FEEDBACK_API_URL = "https://portrait-craft-feedback.chenhaolove89.workers.dev/api/feedback";
const FEEDBACK_API_URL = (import.meta.env.VITE_FEEDBACK_API_URL ?? DEFAULT_FEEDBACK_API_URL).trim();

export function FeedbackWidget({ lang, latestTag, open, onClose, onToast }: FeedbackWidgetProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const t = COPY[lang].feedback;

  const [category, setCategory] = useState<CategoryKey>("feature");
  const [platform, setPlatform] = useState<PlatformKey>("windows");
  const [message, setMessage] = useState("");
  const [contact, setContact] = useState("");
  const [honeypot, setHoneypot] = useState("");

  const [submitting, setSubmitting] = useState(false);
  const [errorMsg, setErrorMsg] = useState("");
  const [submittedId, setSubmittedId] = useState<number | null>(null);

  const handleCloseDone = () => {
    setErrorMsg("");
    onClose();
  };

  const { requestClose } = useModalDialog(dialogRef, open, handleCloseDone);

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setErrorMsg("");

    const trimmed = message.trim();
    if (trimmed.length < 5) {
      setErrorMsg(t.errors.MESSAGE_TOO_SHORT);
      return;
    }

    if (!FEEDBACK_API_URL) {
      setErrorMsg(t.errors.UNAVAILABLE);
      return;
    }

    setSubmitting(true);
    try {
      const res = await fetch(FEEDBACK_API_URL, {
        method: "POST",
        referrerPolicy: "no-referrer",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          category,
          platform,
          message: trimmed,
          contact: contact.trim(),
          version: latestTag,
          pageUrl: feedbackPageUrl(window.location.href),
          website: honeypot,
        }),
      });
      const data = (await res.json().catch(() => ({}))) as { ok?: boolean; id?: number; code?: string };
      if (!res.ok || !data.ok) {
        setErrorMsg(feedbackError(t, data.code));
        return;
      }
      setSubmittedId(typeof data.id === "number" ? data.id : 0);
      setMessage("");
      setContact("");
      onToast(t.received);
    } catch {
      setErrorMsg(t.network);
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <dialog
      ref={dialogRef}
      className="site-dialog feedback-dialog"
      aria-labelledby="feedback-dialog-title"
      {...({ closedby: "any" } as Record<string, string>)}
    >
      <div className="dialog-sheet">
        <div className="dialog-head">
          <div>
            <h1 id="feedback-dialog-title" className="dialog-title">
              {t.title}
            </h1>
            <p className="dialog-sub">{t.private}</p>
          </div>
          <button
            type="button"
            className="dialog-close"
            onClick={requestClose}
            aria-label={t.close}
          >
            <X size={18} aria-hidden="true" />
          </button>
        </div>

        {submittedId !== null ? (
          <div className="feedback-success">
            <CheckCircle2 size={32} className="feedback-success-icon" aria-hidden="true" />
            <h2>{t.received}</h2>
            <p>{submittedId > 0 ? format(t.ticket, { id: submittedId }) : t.thanks}</p>
            <div className="feedback-success-actions">
              <button
                type="button"
                className="btn btn--surface btn--sm"
                onClick={() => setSubmittedId(null)}
              >
                {t.again}
              </button>
              <button type="button" className="btn btn--primary btn--sm" onClick={requestClose}>
                {t.done}
              </button>
            </div>
          </div>
        ) : (
          <form className="feedback-form" onSubmit={handleSubmit} noValidate>
            <input
              type="text"
              name="website"
              tabIndex={-1}
              autoComplete="off"
              value={honeypot}
              onChange={(e) => setHoneypot(e.target.value)}
              className="visually-hidden"
              aria-hidden="true"
            />

            <div className="field-group">
              <span className="field-label">{t.category}</span>
              <div className="fb-pill-row" role="group" aria-label={t.category}>
                {CATEGORIES.map((c) => (
                  <button
                    key={c}
                    aria-pressed={category === c}
                    type="button"
                    className={`fb-pill${category === c ? " is-active" : ""}`}
                    onClick={() => setCategory(c)}
                  >
                    {t.categories[c]}
                  </button>
                ))}
              </div>
            </div>

            <div className="field-group">
              <span className="field-label">{t.platform}</span>
              <div className="fb-pill-row" role="group" aria-label={t.platform}>
                {PLATFORMS.map((p) => (
                  <button
                    key={p}
                    aria-pressed={platform === p}
                    type="button"
                    className={`fb-pill${platform === p ? " is-active" : ""}`}
                    onClick={() => setPlatform(p)}
                  >
                    {t.platforms[p]}
                  </button>
                ))}
              </div>
            </div>

            <div className="field-group">
              <div className="field-label-bar">
                <label className="field-label" htmlFor="fb-message">
                  {t.details}
                </label>
                <span className="fb-char-count">{message.length} / 2000</span>
              </div>
              <textarea
                id="fb-message"
                name="message"
                required
                maxLength={2000}
                value={message}
                onChange={(e) => setMessage(e.target.value)}
                className="dark-textarea"
                placeholder={t.placeholder}
              />
            </div>

            <div className="field-group">
              <label className="field-label" htmlFor="fb-contact">
                {t.contact}
              </label>
              <input
                id="fb-contact"
                name="contact"
                type="text"
                autoComplete="off"
                maxLength={120}
                value={contact}
                onChange={(e) => setContact(e.target.value)}
                className="dark-input"
                placeholder={t.contactHint}
              />
            </div>

            {errorMsg && (
              <p className="field-error" role="alert">
                {errorMsg}
              </p>
            )}

            <div className="feedback-footer">
              <a
                href={publicIssueUrl(t, category, platform, latestTag)}
                target="_blank"
                rel="noopener noreferrer"
                className="fb-gh-fallback"
              >
                <ExternalLink size={13} aria-hidden="true" />
                <span>{t.public}</span>
              </a>

              <button type="submit" className="btn btn--primary btn--sm" disabled={submitting}>
                {submitting ? (
                  <Loader2 size={14} className="fb-spin" aria-hidden="true" />
                ) : (
                  <Send size={13} aria-hidden="true" />
                )}
                <span>{submitting ? t.sending : t.submit}</span>
              </button>
            </div>
          </form>
        )}
      </div>
    </dialog>
  );
}
