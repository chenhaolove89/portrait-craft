import { useEffect, useRef, useState, type FormEvent } from "react";
import { CheckCircle2, ExternalLink, Loader2, MessageSquarePlus, Send, X } from "lucide-react";
import type { Lang } from "../data/i18n";
import { REPO_URL } from "../hooks/useGitHubSync";

type CategoryKey = "bug" | "feature" | "raw" | "tether" | "other";
type PlatformKey = "windows" | "android" | "website";

interface FeedbackWidgetProps {
  lang: Lang;
  latestTag: string;
  onToast: (msg: string) => void;
}

const DEFAULT_FEEDBACK_API_URL = "https://portrait-craft-feedback.chenhaolove89.workers.dev/api/feedback";
const FEEDBACK_API_URL = (import.meta.env.VITE_FEEDBACK_API_URL || DEFAULT_FEEDBACK_API_URL).trim();

const CATEGORIES: { key: CategoryKey; zh: string; en: string }[] = [
  { key: "bug", zh: "Bug 报错", en: "Bug Report" },
  { key: "feature", zh: "功能建议", en: "Feature Idea" },
  { key: "raw", zh: "相机 RAW 适配", en: "Camera RAW" },
  { key: "tether", zh: "手机联机", en: "Tethering" },
  { key: "other", zh: "其他咨询", en: "Other" },
];

const PLATFORMS: { key: PlatformKey; zh: string; en: string }[] = [
  { key: "windows", zh: "Windows 桌面端", en: "Windows App" },
  { key: "android", zh: "Android 移动端", en: "Android App" },
  { key: "website", zh: "官网 / 其他", en: "Website / Other" },
];

export function FeedbackWidget({ lang, latestTag, onToast }: FeedbackWidgetProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const [open, setOpen] = useState(false);

  const [category, setCategory] = useState<CategoryKey>("feature");
  const [platform, setPlatform] = useState<PlatformKey>("windows");
  const [message, setMessage] = useState("");
  const [contact, setContact] = useState("");
  const [honeypot, setHoneypot] = useState("");

  const [submitting, setSubmitting] = useState(false);
  const [errorMsg, setErrorMsg] = useState("");
  const [submittedId, setSubmittedId] = useState<number | null>(null);

  const isEn = lang === "en";

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (open) {
      if (!dialog.open) dialog.showModal();
    } else if (dialog.open) {
      dialog.close();
    }
  }, [open]);

  const handleClose = () => {
    setOpen(false);
    setErrorMsg("");
  };

  const buildFallbackGithubUrl = () => {
    const cat = CATEGORIES.find((c) => c.key === category);
    const params = new URLSearchParams({
      title: `[${cat ? (isEn ? cat.en : cat.zh) : "Feedback"}] ${message.trim().slice(0, 40)}`,
      body: `${message.trim()}\n\nPlatform: ${platform} | Version: ${latestTag}`,
    });
    return `${REPO_URL}/issues/new?${params.toString()}`;
  };

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setErrorMsg("");

    const trimmed = message.trim();
    if (trimmed.length < 5) {
      setErrorMsg(isEn ? "Please enter at least 5 characters." : "请至少填写 5 个字的反馈描述。");
      return;
    }

    if (!FEEDBACK_API_URL) {
      window.open(buildFallbackGithubUrl(), "_blank", "noopener,noreferrer");
      onToast(isEn ? "Opened GitHub Issue form" : "已为您打开 GitHub 反馈页");
      return;
    }

    setSubmitting(true);
    try {
      const res = await fetch(FEEDBACK_API_URL, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          category,
          platform,
          message: trimmed,
          contact: contact.trim(),
          version: latestTag,
          pageUrl: window.location.href,
          website: honeypot,
        }),
      });
      const data = (await res.json().catch(() => ({}))) as { ok?: boolean; id?: number; error?: string };
      if (!res.ok || !data.ok) {
        throw new Error(data.error || (isEn ? "Submission failed. Please try again." : "提交失败，请稍后重试。"));
      }
      setSubmittedId(typeof data.id === "number" ? data.id : 0);
      setMessage("");
      setContact("");
      onToast(isEn ? "Feedback received — thank you!" : "反馈已送达开发者，感谢支持！");
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : isEn ? "Network error." : "网络连接异常，请稍后重试。");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <>
      <button
        type="button"
        className="feedback-fab"
        onClick={() => {
          setSubmittedId(null);
          setErrorMsg("");
          setOpen(true);
        }}
        aria-label={isEn ? "Send feedback" : "提交产品反馈与建议"}
      >
        <MessageSquarePlus size={16} className="feedback-fab-icon" aria-hidden="true" />
        <span>{isEn ? "Feedback" : "意见反馈"}</span>
      </button>

      <dialog
        ref={dialogRef}
        className="feedback-dialog"
        aria-labelledby="feedback-dialog-title"
        onCancel={(e) => {
          e.preventDefault();
          handleClose();
        }}
        onClick={(e) => {
          if (e.target === dialogRef.current) handleClose();
        }}
      >
        <div className="feedback-sheet">
          <div className="feedback-head">
            <div>
              <h2 id="feedback-dialog-title">{isEn ? "Send Feedback" : "提交反馈与建议"}</h2>
              <p>
                {isEn
                  ? "No GitHub account required — sent privately to the maintainer."
                  : "无需登录 GitHub 账号，直达开发者私有收件箱。"}
              </p>
            </div>
            <button
              type="button"
              className="feedback-close"
              onClick={handleClose}
              aria-label={isEn ? "Close feedback dialog" : "关闭反馈窗口"}
            >
              <X size={18} aria-hidden="true" />
            </button>
          </div>

          {submittedId !== null ? (
            <div className="feedback-success">
              <CheckCircle2 size={36} className="feedback-success-icon" aria-hidden="true" />
              <h3>{isEn ? "Feedback Received" : "已收到你的反馈"}</h3>
              <p>
                {submittedId > 0
                  ? isEn
                    ? `Logged privately as ticket #${submittedId}. We'll review it shortly.`
                    : `已静默建档为私有工单 #${submittedId}，开发者会尽快查看跟进。`
                  : isEn
                    ? "Thank you for helping improve Portrait Craft."
                    : "感谢帮助 Portrait Craft 变得更好。"}
              </p>
              <div className="feedback-success-actions">
                <button
                  type="button"
                  className="btn btn--surface btn--sm"
                  onClick={() => setSubmittedId(null)}
                >
                  {isEn ? "Send another" : "再发一条"}
                </button>
                <button type="button" className="btn btn--primary btn--sm" onClick={handleClose}>
                  {isEn ? "Done" : "完成"}
                </button>
              </div>
            </div>
          ) : (
            <form className="feedback-form" onSubmit={handleSubmit} noValidate>
              {/* Hidden honeypot for spam bots */}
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
                <span className="field-label">{isEn ? "Category" : "反馈类型"}</span>
                <div className="fb-pill-row" role="group" aria-label={isEn ? "Category" : "反馈类型"}>
                  {CATEGORIES.map((c) => (
                    <button
                      key={c.key}
                      type="button"
                      className={`fb-pill${category === c.key ? " is-active" : ""}`}
                      onClick={() => setCategory(c.key)}
                    >
                      {isEn ? c.en : c.zh}
                    </button>
                  ))}
                </div>
              </div>

              <div className="field-group">
                <span className="field-label">{isEn ? "Platform" : "涉及端"}</span>
                <div className="fb-pill-row" role="group" aria-label={isEn ? "Platform" : "涉及端"}>
                  {PLATFORMS.map((p) => (
                    <button
                      key={p.key}
                      type="button"
                      className={`fb-pill${platform === p.key ? " is-active" : ""}`}
                      onClick={() => setPlatform(p.key)}
                    >
                      {isEn ? p.en : p.zh}
                    </button>
                  ))}
                </div>
              </div>

              <div className="field-group">
                <div className="field-label-bar">
                  <label className="field-label" htmlFor="fb-message">
                    {isEn ? "Details" : "具体描述"}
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
                  className="dark-textarea fb-textarea"
                  placeholder={
                    isEn
                      ? "Describe the bug, camera model, or feature idea…"
                      : "请描述遇到的问题、期望的修图功能，或需要适配的相机型号…"
                  }
                />
              </div>

              <div className="field-group">
                <label className="field-label" htmlFor="fb-contact">
                  {isEn ? "Contact (Optional — kept private)" : "联系方式（选填 · 仅开发者私密可见，绝不公开）"}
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
                  placeholder={isEn ? "Email or WeChat ID for follow-up…" : "可留微信号或邮箱，方便回复进展…"}
                />
              </div>

              {errorMsg && (
                <p className="workbench-error fb-error" role="alert">
                  {errorMsg}
                </p>
              )}

              <div className="feedback-footer">
                <a
                  href={buildFallbackGithubUrl()}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="fb-gh-fallback"
                >
                  <ExternalLink size={13} aria-hidden="true" />
                  <span>{isEn ? "Attach screenshots on GitHub" : "附截图请走 GitHub Issue"}</span>
                </a>

                <button type="submit" className="btn btn--primary btn--sm" disabled={submitting}>
                  {submitting ? (
                    <Loader2 size={15} className="fb-spin" aria-hidden="true" />
                  ) : (
                    <Send size={14} aria-hidden="true" />
                  )}
                  <span>{submitting ? (isEn ? "Sending…" : "提交中…") : isEn ? "Submit Feedback" : "立即提交"}</span>
                </button>
              </div>
            </form>
          )}
        </div>
      </dialog>
    </>
  );
}
