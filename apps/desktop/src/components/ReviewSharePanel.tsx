import { useCallback, useEffect, useRef, useState } from "react";
import { Check, Copy, ExternalLink, Link2, RefreshCw, Send, Users, X } from "lucide-react";
import {
  applyReviewShare,
  createReviewShare,
  listReviewShares,
  loadReviewLinks,
  rememberReviewLink,
  revokeReviewShare,
} from "../services/reviewShares";
import { selectionLabel } from "../services/reviewDrafts";
import type { DeliveryItem } from "../types/api";
import type { ReviewAdminGallery, ReviewApplyItem } from "../types/review";

interface ReviewSharePanelProps {
  items: DeliveryItem[];
  onApply: (items: ReviewApplyItem[]) => void;
  onNotice: (message: string) => void;
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : "选片分享请求失败，请重试。";
}

export function ReviewSharePanel({ items, onApply, onNotice }: ReviewSharePanelProps) {
  const [reviews, setReviews] = useState<ReviewAdminGallery[]>([]);
  const [links, setLinks] = useState(loadReviewLinks);
  const [title, setTitle] = useState("客户选片");
  const [hours, setHours] = useState(168);
  const [pending, setPending] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [clients, setClients] = useState<Record<string, string>>({});
  const [confirmRevokeId, setConfirmRevokeId] = useState<string | null>(null);
  const mountedRef = useRef(true);
  const refreshSeqRef = useRef(0);
  const actionBusyRef = useRef(false);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      refreshSeqRef.current += 1;
      actionBusyRef.current = false;
    };
  }, []);

  const refresh = useCallback(async () => {
    if (actionBusyRef.current) return;
    const seq = ++refreshSeqRef.current;
    setPending("refresh");
    setError(null);
    try {
      const list = await listReviewShares();
      if (!mountedRef.current || refreshSeqRef.current !== seq) return;
      setReviews(list);
    } catch (reason) {
      if (!mountedRef.current || refreshSeqRef.current !== seq) return;
      setError(errorMessage(reason));
    } finally {
      if (mountedRef.current && refreshSeqRef.current === seq) {
        setPending((cur) => (cur === "refresh" ? null : cur));
      }
    }
  }, []);

  useEffect(() => { void refresh(); }, [refresh]);

  const create = async () => {
    if (!title.trim() || items.length === 0 || actionBusyRef.current || (pending && pending !== "refresh")) return;
    actionBusyRef.current = true;
    refreshSeqRef.current += 1;
    setPending("create");
    setError(null);
    setNotice(null);
    try {
      const created = await createReviewShare(title.trim(), hours, items);
      if (!mountedRef.current) return;
      refreshSeqRef.current += 1;
      rememberReviewLink(created.review.review_id, created.share_url);
      setLinks((current) => ({ ...current, [created.review.review_id]: created.share_url }));
      setReviews((current) => [created.review, ...current]);
      const message = `已为 ${created.review.images.length} 张照片创建真实修图预览和独立选片链接。`;
      setNotice(message);
      onNotice(message);
    } catch (reason) {
      if (!mountedRef.current) return;
      setError(errorMessage(reason));
    } finally {
      actionBusyRef.current = false;
      if (mountedRef.current) setPending(null);
    }
  };

  const copy = async (url: string) => {
    setError(null);
    setNotice(null);
    if (!navigator.clipboard?.writeText) {
      setError("浏览器未允许自动复制，请选中链接后手动复制。");
      return;
    }
    try {
      await navigator.clipboard.writeText(url);
      setNotice("选片链接已复制。请只把链接发送给需要选片的客户。");
    } catch {
      setError("浏览器未允许自动复制，请选中链接后手动复制。");
    }
  };

  const revoke = async (review: ReviewAdminGallery) => {
    if (actionBusyRef.current || (pending && pending !== "refresh")) return;
    actionBusyRef.current = true;
    refreshSeqRef.current += 1;
    setConfirmRevokeId(null);
    setPending(review.review_id);
    setError(null);
    setNotice(null);
    try {
      const updated = await revokeReviewShare(review.review_id);
      if (!mountedRef.current) return;
      refreshSeqRef.current += 1;
      rememberReviewLink(review.review_id, null);
      setLinks((current) => {
        const next = { ...current };
        delete next[review.review_id];
        return next;
      });
      setReviews((current) => current.map((item) => item.review_id === review.review_id ? updated : item));
      setNotice("选片链接已撤销；已提交的意见仍保留在摄影师的管理列表中。");
    } catch (reason) {
      if (!mountedRef.current) return;
      setError(errorMessage(reason));
    } finally {
      actionBusyRef.current = false;
      if (mountedRef.current) setPending(null);
    }
  };

  const apply = async (review: ReviewAdminGallery) => {
    if (actionBusyRef.current || (pending && pending !== "refresh")) return;
    actionBusyRef.current = true;
    refreshSeqRef.current += 1;
    setPending(review.review_id);
    setError(null);
    setNotice(null);
    try {
      const result = await applyReviewShare(review.review_id, clients[review.review_id] || undefined);
      if (!mountedRef.current) return;
      onApply(result.items);
      const message = `已收回 ${result.client_name} 的第 ${result.version} 版选片：${result.items.filter((item) => item.flag === "keep").length} 张保留，评分和逐张意见已写入图库。`;
      setNotice(message);
      onNotice(message);
    } catch (reason) {
      if (!mountedRef.current) return;
      setError(errorMessage(reason));
    } finally {
      actionBusyRef.current = false;
      if (mountedRef.current) setPending(null);
    }
  };

  return <details className="review-share-panel">
    <summary><Users size={14} /> 协同选片与客户意见 <span>{reviews.reduce((total, review) => total + review.submissions.length, 0)} 份反馈</span></summary>
    <div className="review-share-create">
      <label>选片集名称<input value={title} maxLength={120} onChange={(event) => setTitle(event.target.value)} /></label>
      <label>有效期<select aria-label="Review expiry" value={hours} onChange={(event) => setHours(Number(event.target.value))}>
        <option value={24}>24 小时</option><option value={168}>7 天</option><option value={720}>30 天</option>
      </select></label>
      <button type="button" className="btn btn-accent" disabled={!title.trim() || items.length === 0 || items.length > 500 || !!pending}
        onClick={() => void create()}><Link2 size={14} />{pending === "create" ? "正在生成预览…" : `分享当前 ${items.length} 张`}</button>
    </div>
    <p className="delivery-note">每张照片使用自己的修图配方。客户仅能看到 JPEG 预览，无法通过分享接口访问 RAW 或本地路径。</p>
    <p className="delivery-note">链接由此电脑的服务提供，客户需要能够访问该服务；当前不包含公有云托管或公网自动开放。</p>
    <button type="button" className="review-refresh" disabled={!!pending} onClick={() => void refresh()}>
      <RefreshCw size={12} />{pending === "refresh" ? "正在刷新…" : "刷新客户反馈"}</button>
    {error && <p className="delivery-error" role="alert">{error}</p>}
    {notice && <p className="review-share-notice" role="status">{notice}</p>}
    <div className="review-share-list">
      {reviews.map((review) => <details className="review-share-record" key={review.review_id}>
        <summary><span>{review.title}</span><small>{review.images.length} 张 · {review.submissions.length} 份反馈 · {{ active: "有效", expired: "已到期", revoked: "已撤销" }[review.status]}</small></summary>
        {review.status === "active" && links[review.review_id] && <div className="review-share-link">
          <input aria-label={`${review.title} 的分享链接`} readOnly value={links[review.review_id]} onFocus={(event) => event.target.select()} />
          <button type="button" className="btn btn-secondary" onClick={() => void copy(links[review.review_id])}><Copy size={13} />复制</button>
          <a className="btn btn-secondary" href={links[review.review_id]} target="_blank" rel="noopener noreferrer"><ExternalLink size={13} />打开</a>
        </div>}
        {review.status === "active" && !links[review.review_id] && <p className="delivery-note">此分享创建于其他浏览器。为保护令牌，服务器不重复显示链接；可撤销后重新创建。</p>}
        {review.submissions.length > 0 && <div className="review-share-apply">
          <select aria-label={`选择 ${review.title} 的客户`} value={clients[review.review_id] || ""}
            onChange={(event) => setClients({ ...clients, [review.review_id]: event.target.value })}>
            <option value="">最近提交的客户</option>
            {review.submissions.map((submission) => <option key={submission.client_id} value={submission.client_id}>
              {submission.client_name} · 第 {submission.version} 版</option>)}
          </select>
          <button type="button" className="btn btn-accent" disabled={!!pending} onClick={() => void apply(review)}><Check size={13} />收回选片与意见</button>
        </div>}
        {review.submissions.map((submission) => <details className="review-submission" key={submission.client_id}>
          <summary>{submission.client_name} · 第 {submission.version} 版 <time dateTime={submission.submitted_at}>{new Date(submission.submitted_at).toLocaleString("zh-CN")}</time></summary>
          <ul>{submission.selections.map((selection) => {
            const image = review.images.find((item) => item.image_id === selection.image_id);
            return <li key={selection.image_id}><strong>{image?.filename || selection.image_id}</strong>
              <span>{selectionLabel(selection.flag)} · {selection.rating} 星</span>
              {selection.comment && <p>{selection.comment}</p>}</li>;
          })}</ul>
        </details>)}
        {review.status !== "revoked" && (
          confirmRevokeId === review.review_id ? (
            <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap", marginTop: 6 }}>
              <span className="delivery-note" style={{ margin: 0 }}>撤销后客户将无法打开此页面：</span>
              <button
                type="button"
                className="review-revoke"
                disabled={!!pending}
                onClick={() => void revoke(review)}
              >
                <X size={12} />确认撤销
              </button>
              <button
                type="button"
                className="btn btn-secondary"
                disabled={!!pending}
                onClick={() => setConfirmRevokeId(null)}
              >
                取消
              </button>
            </div>
          ) : (
            <button
              type="button"
              className="review-revoke"
              disabled={!!pending}
              onClick={() => setConfirmRevokeId(review.review_id)}
            >
              <X size={12} />撤销链接
            </button>
          )
        )}
      </details>)}
    </div>
    {reviews.length === 0 && !error && <p className="delivery-note"><Send size={12} /> 创建链接后，客户的提交会显示在这里。</p>}
  </details>;
}
