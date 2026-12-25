import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertCircle,
  ArrowLeft,
  ArrowRight,
  Check,
  CheckCircle2,
  Image as ImageIcon,
  LoaderCircle,
  MessageSquare,
  Send,
  Star,
  X,
} from "lucide-react";
import {
  initialReviewDraft,
  loadReviewDraft,
  reviewClientId,
  storeReviewDraft,
} from "./services/reviewDrafts";
import type { ReviewDraft } from "./services/reviewDrafts";
import {
  fetchPublicReview,
  ReviewRequestError,
  submitPublicReview,
} from "./services/reviewShares";
import type { ReviewPublicGallery, ReviewSelection } from "./types/review";
import "./styles/review.css";

function friendlyError(error: unknown): string {
  if (error instanceof ReviewRequestError) {
    if (error.status === 410) return "这个选片链接已到期或被摄影师关闭。";
    if (error.status === 404) return "没有找到这个选片集，请检查链接是否完整。";
    if (error.status === 409) return "这位客户已在另一个窗口提交了新版本。请读取最新提交后再修改。";
    if (error.status === 422) return "请填写称呼，并检查每张照片的评分、标记和意见。";
    if (error.status > 0) return error.message;
  }
  return error instanceof Error ? error.message : "选片服务暂时不可用，请稍后重试。";
}

export function PublicReviewApp({ token }: { token: string }) {
  const [clientId] = useState(() => reviewClientId(token));
  const [gallery, setGallery] = useState<ReviewPublicGallery | null>(null);
  const [draft, setDraft] = useState<ReviewDraft | null>(null);
  const [activeId, setActiveId] = useState("");
  const [loading, setLoading] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [storageWarning, setStorageWarning] = useState(false);
  const [conflict, setConflict] = useState(false);
  const [imageFailed, setImageFailed] = useState(false);
  const loadSeqRef = useRef(0);
  const draftRevRef = useRef(0);

  const load = useCallback(async (replaceDraft = false) => {
    const seq = ++loadSeqRef.current;
    setLoading(true);
    setError(null);
    setConflict(false);
    try {
      const result = await fetchPublicReview(token, clientId);
      if (loadSeqRef.current !== seq) return;
      setGallery(result);
      draftRevRef.current += 1;
      setDraft(replaceDraft
        ? initialReviewDraft(result)
        : loadReviewDraft(token, clientId, result));
      setActiveId((current) => result.images.some((image) => image.image_id === current)
        ? current : result.images[0]?.image_id || "");
      setImageFailed(false);
      if (replaceDraft) setNotice(result.submission ? "已读取服务器上的最新提交。" : "已恢复摄影师的初始标记。");
    } catch (reason) {
      if (loadSeqRef.current !== seq) return;
      setError(friendlyError(reason));
    } finally {
      if (loadSeqRef.current === seq) setLoading(false);
    }
  }, [clientId, token]);

  useEffect(() => {
    void load();
    return () => { loadSeqRef.current += 1; };
  }, [load]);

  useEffect(() => {
    if (!gallery) return;
    document.title = `${gallery.title} · 客户选片`;
    return () => { document.title = "Portrait Craft"; };
  }, [gallery]);

  useEffect(() => {
    if (!draft) return;
    try {
      storeReviewDraft(token, clientId, draft);
      setStorageWarning(false);
    } catch {
      setStorageWarning(true);
    }
  }, [clientId, draft, token]);

  const activeIndex = Math.max(0, gallery?.images.findIndex((image) => image.image_id === activeId) ?? 0);
  const active = gallery?.images[activeIndex];
  const selection = draft?.selections[activeId];
  const keptCount = useMemo(() => draft ? Object.values(draft.selections).filter(
    (item) => item.flag === "keep",
  ).length : 0, [draft]);
  const commentCount = useMemo(() => draft ? Object.values(draft.selections).filter(
    (item) => item.comment.trim(),
  ).length : 0, [draft]);

  const updateSelection = (patch: Partial<Omit<ReviewSelection, "image_id">>) => {
    draftRevRef.current += 1;
    setDraft((current) => current && active ? {
      ...current,
      selections: {
        ...current.selections,
        [active.image_id]: { ...current.selections[active.image_id], ...patch },
      },
    } : current);
    setNotice(null);
  };

  const choose = (index: number) => {
    if (!gallery) return;
    setActiveId(gallery.images[index].image_id);
    setImageFailed(false);
  };

  const submit = async () => {
    if (!gallery || !draft || submitting) return;
    if (!draft.clientName.trim()) {
      setError("请先填写你的称呼，摄影师才能区分不同客户的意见。");
      document.getElementById("review-client-name")?.focus();
      return;
    }
    const submitSeq = loadSeqRef.current;
    const submittedRev = draftRevRef.current;
    setSubmitting(true);
    setError(null);
    setNotice(null);
    setConflict(false);
    try {
      const submission = await submitPublicReview(token, {
        client_id: clientId,
        client_name: draft.clientName.trim(),
        base_version: draft.baseVersion,
        selections: gallery.images.map((image) => draft.selections[image.image_id]),
      });
      if (loadSeqRef.current !== submitSeq) return;
      setGallery((current) => current ? { ...current, submission } : current);
      if (draftRevRef.current === submittedRev) {
        setDraft({
          clientName: submission.client_name,
          baseVersion: submission.version,
          selections: Object.fromEntries(submission.selections.map((item) => [item.image_id, item])),
        });
        setNotice(`提交成功，摄影师现在可以读取你的第 ${submission.version} 版选片与意见。`);
      } else {
        setDraft((current) => current ? { ...current, baseVersion: submission.version } : current);
        setNotice(`第 ${submission.version} 版已提交成功；检测到提交期间有新修改，已为你保留，可再次点击提交。`);
      }
    } catch (reason) {
      if (loadSeqRef.current !== submitSeq) return;
      setConflict(reason instanceof ReviewRequestError && reason.status === 409);
      setError(friendlyError(reason));
    } finally {
      if (loadSeqRef.current === submitSeq) setSubmitting(false);
    }
  };

  if (loading && !gallery) {
    return <main className="review-state-page"><LoaderCircle className="review-spin" size={30} />
      <h1>正在打开你的选片集</h1><p>正在读取安全分享链接和照片预览。</p></main>;
  }

  if (error && !gallery) {
    return <main className="review-state-page"><AlertCircle size={36} />
      <h1>暂时无法打开选片集</h1><p role="alert">{error}</p>
      <button type="button" className="review-primary" onClick={() => void load()}>重新加载</button>
      <small>请使用摄影师发送的完整链接，不需要安装应用。</small></main>;
  }

  if (!gallery || !draft || !active || !selection) return null;
  const expiry = new Intl.DateTimeFormat("zh-CN", {
    year: "numeric", month: "long", day: "numeric", hour: "2-digit", minute: "2-digit",
  }).format(new Date(gallery.expires_at));

  return (
    <div className="public-review">
      <header className="review-header">
        <div className="review-wordmark"><ImageIcon size={20} /><span>PORTRAIT <b>/</b> CLIENT SELECT</span></div>
        <div className="review-deadline"><span>选片有效期至</span><time dateTime={gallery.expires_at}>{expiry}</time></div>
      </header>

      <form className="review-workspace" onSubmit={(event) => { event.preventDefault(); void submit(); }}>
        <section className="review-intro" aria-labelledby="review-title">
          <div><p className="review-overline">YOUR FAVORITE FRAMES</p>
            <h1 id="review-title">{gallery.title}</h1>
            <p>挑选喜欢的照片，给每张作品评分，也可以留下具体修改意见。</p></div>
          <label className="review-name-label" htmlFor="review-client-name">你的称呼
            <input id="review-client-name" value={draft.clientName} required maxLength={80}
              autoComplete="name" placeholder="例如：陈女士"
              onChange={(event) => {
                draftRevRef.current += 1;
                const value = event.target.value;
                setDraft((current) => current ? { ...current, clientName: value } : current);
                setNotice(null);
              }} />
            <small>用于区分不同客户的反馈，不会公开给其他客户。</small>
          </label>
        </section>

        <div className="review-status-strip" aria-label="选片进度">
          <span><strong>{gallery.images.length}</strong> 张照片</span>
          <span><strong>{keptCount}</strong> 张保留</span>
          <span><strong>{commentCount}</strong> 条意见</span>
          <span className="review-status-submission">{draft.baseVersion > 0
            ? `已提交第 ${draft.baseVersion} 版，可继续修改` : "尚未提交"}</span>
        </div>

        <nav className="review-filmstrip" aria-label="选择要查看的照片">
          {gallery.images.map((image, index) => {
            const item = draft.selections[image.image_id];
            return <button type="button" key={image.image_id}
              className={`review-thumbnail ${image.image_id === activeId ? "active" : ""}`}
              aria-label={`查看第 ${index + 1} 张：${image.filename}`}
              aria-pressed={image.image_id === activeId} onClick={() => choose(index)}>
              <img src={image.preview_url} alt="" loading="lazy" width={image.width} height={image.height} />
              <span>{String(index + 1).padStart(2, "0")} · {image.filename}</span>
              <i className={`review-flag-dot ${item.flag}`} aria-label={item.flag === "keep" ? "已保留" : item.flag === "reject" ? "已排除" : "未标记"} />
            </button>;
          })}
        </nav>

        <main className="review-stage">
          <section className="review-photo-panel" aria-label={`第 ${activeIndex + 1} 张照片`}>
            <div className="review-photo-counter">FRAME <strong>{String(activeIndex + 1).padStart(2, "0")}</strong> / {String(gallery.images.length).padStart(2, "0")}</div>
            {imageFailed ? <div className="review-image-fallback"><ImageIcon size={36} />
              <p>这张照片的预览暂时无法读取。</p><span>可切换其他照片，或稍后重新加载选片集。</span></div> :
              <img className="review-main-image" src={active.preview_url} alt={`选片照片：${active.filename}`}
                width={active.width} height={active.height} onError={() => setImageFailed(true)} />}
            <div className="review-photo-navigation">
              <button type="button" className="review-icon-button" aria-label="上一张照片"
                disabled={activeIndex === 0} onClick={() => choose(activeIndex - 1)}><ArrowLeft size={19} />上一张</button>
              <span title={active.filename}>{active.filename}</span>
              <button type="button" className="review-icon-button" aria-label="下一张照片"
                disabled={activeIndex === gallery.images.length - 1}
                onClick={() => choose(activeIndex + 1)}>下一张<ArrowRight size={19} /></button>
            </div>
          </section>

          <aside className="review-controls" aria-label="当前照片的选片与意见">
            <div><p className="review-control-label">这张照片</p><h2>保留这份瞬间吗？</h2></div>
            <div className="review-choice-group" role="group" aria-label="照片保留或排除">
              <button type="button" className={`review-choice keep ${selection.flag === "keep" ? "selected" : ""}`}
                aria-pressed={selection.flag === "keep"}
                onClick={() => updateSelection({ flag: selection.flag === "keep" ? "none" : "keep" })}>
                <Check size={21} /><span>保留</span><small>我喜欢这张</small></button>
              <button type="button" className={`review-choice reject ${selection.flag === "reject" ? "selected" : ""}`}
                aria-pressed={selection.flag === "reject"}
                onClick={() => updateSelection({ flag: selection.flag === "reject" ? "none" : "reject" })}>
                <X size={21} /><span>排除</span><small>暂不考虑</small></button>
            </div>
            <fieldset className="review-rating"><legend>喜欢程度</legend>
              <div>{([1, 2, 3, 4, 5] as const).map((rating) => <button type="button" key={rating}
                className={rating <= selection.rating ? "active" : ""}
                aria-label={`${active.filename}：${rating} 星`} aria-pressed={selection.rating === rating}
                title={`${rating} 星；再次点击可清除评分`}
                onClick={() => updateSelection({ rating: selection.rating === rating ? 0 : rating })}>
                <Star size={29} fill={rating <= selection.rating ? "currentColor" : "none"} /></button>)}</div>
              <small>{selection.rating ? `${selection.rating} 星` : "暂不评分"}</small>
            </fieldset>
            <label className="review-comment"><span><MessageSquare size={17} />给摄影师的意见</span>
              <textarea value={selection.comment} maxLength={2000} rows={5}
                placeholder="例如：喜欢这张的笑容，希望稍微提亮面部，保留自然肤质。"
                onChange={(event) => updateSelection({ comment: event.target.value })} />
              <small>{selection.comment.length} / 2000</small></label>
            <p className="review-privacy">此处展示的是修图后的 JPEG 预览。RAW、原始文件和摄影师的本地文件路径不会通过此页面提供。</p>
          </aside>
        </main>

        {storageWarning && <p className="review-warning" role="status">浏览器未允许保存草稿，请在关闭页面前完成提交。</p>}
        {error && <div className="review-error" role="alert"><AlertCircle size={19} /><span>{error}</span>
          {conflict && <button type="button" onClick={() => void load(true)}>读取最新提交</button>}</div>}
        {notice && <div className="review-notice" role="status"><CheckCircle2 size={19} />{notice}</div>}

        <footer className="review-submit-bar">
          <div><strong>完成挑选后，请记得提交</strong>
            <span>你的评分、保留／排除标记和文字意见会一起发送给摄影师。</span></div>
          <button type="submit" className="review-primary" disabled={submitting || loading}>
            {submitting ? <LoaderCircle className="review-spin" size={19} /> : <Send size={19} />}
            {submitting ? "正在提交…" : draft.baseVersion > 0 ? "提交更新" : "提交选片与意见"}
          </button>
        </footer>
      </form>
    </div>
  );
}
