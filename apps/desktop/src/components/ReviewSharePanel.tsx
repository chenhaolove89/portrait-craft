import { tr } from "../i18n";
import { formatDate } from "../i18n";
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
  return error instanceof Error ? error.message : tr("reviewSharePanel.reviewRequestFailedRetry");
}

export function ReviewSharePanel({ items, onApply, onNotice }: ReviewSharePanelProps) {
  const [reviews, setReviews] = useState<ReviewAdminGallery[]>([]);
  const [links, setLinks] = useState(loadReviewLinks);
  const [title, setTitle] = useState(tr("reviewSharePanel.clientReview"));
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
      const message = tr("reviewSharePanel.createdEditedPreviewsForPhotosAnd", { count: created.review.images.length });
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
      setError(tr("reviewSharePanel.clipboardBlockedSelectAndCopyThe"));
      return;
    }
    try {
      await navigator.clipboard.writeText(url);
      setNotice(tr("reviewSharePanel.linkCopiedShareOnlyWithThe"));
    } catch {
      setError(tr("reviewSharePanel.clipboardBlockedSelectAndCopyThe"));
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
      setNotice(tr("reviewSharePanel.linkRevokedSubmittedFeedbackRemainsAvailable"));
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
      const message = tr("reviewSharePanel.importedSVersionPicksRatingsAnd", { client_name: result.client_name, version: result.version, count: result.items.filter((item) => item.flag === "keep").length });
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
    <summary><Users size={14} /> {tr("reviewSharePanel.clientReviewAndFeedback")} <span>{reviews.reduce((total, review) => total + review.submissions.length, 0)} {tr("reviewSharePanel.responses")}</span></summary>
    <div className="review-share-create">
      <label>{tr("reviewSharePanel.galleryName")}<input value={title} maxLength={120} onChange={(event) => setTitle(event.target.value)} /></label>
      <label>{tr("reviewSharePanel.expires")}<select aria-label={tr("reviewSharePanel.reviewExpiry")} value={hours} onChange={(event) => setHours(Number(event.target.value))}>
        <option value={24}>{tr("reviewSharePanel.24Hours")}</option><option value={168}>{tr("reviewSharePanel.7Days")}</option><option value={720}>{tr("reviewSharePanel.30Days")}</option>
      </select></label>
      <button type="button" className="btn btn-accent" disabled={!title.trim() || items.length === 0 || items.length > 500 || !!pending}
        onClick={() => void create()}><Link2 size={14} />{pending === "create" ? tr("reviewSharePanel.generatingPreviews") : tr("reviewSharePanel.sharePhotos", { count: items.length })}</button>
    </div>
    <p className="delivery-note">{tr("reviewSharePanel.eachPhotoUsesItsOwnEdits")}</p>
    <p className="delivery-note">{tr("reviewSharePanel.thisComputerHostsTheLinkClients")}</p>
    <button type="button" className="review-refresh" disabled={!!pending} onClick={() => void refresh()}>
      <RefreshCw size={12} />{pending === "refresh" ? tr("reviewSharePanel.refreshing") : tr("reviewSharePanel.refreshFeedback")}</button>
    {error && <p className="delivery-error" role="alert">{error}</p>}
    {notice && <p className="review-share-notice" role="status">{notice}</p>}
    <div className="review-share-list">
      {reviews.map((review) => <details className="review-share-record" key={review.review_id}>
        <summary><span>{review.title}</span><small>{review.images.length} {tr("collaborationPanel.photos")} {review.submissions.length} {tr("reviewSharePanel.responses2")} {{ active: tr("reviewSharePanel.active"), expired: tr("reviewSharePanel.expired"), revoked: tr("reviewSharePanel.revoked") }[review.status]}</small></summary>
        {review.status === "active" && links[review.review_id] && <div className="review-share-link">
          <input aria-label={tr("reviewSharePanel.reviewLinkFor", { title: review.title })} readOnly value={links[review.review_id]} onFocus={(event) => event.target.select()} />
          <button type="button" className="btn btn-secondary" onClick={() => void copy(links[review.review_id])}><Copy size={13} />{tr("presetLibrary.copy2")}</button>
          <a className="btn btn-secondary" href={links[review.review_id]} target="_blank" rel="noopener noreferrer"><ExternalLink size={13} />{tr("appSettingsDialog.open")}</a>
        </div>}
        {review.status === "active" && !links[review.review_id] && <p className="delivery-note">{tr("reviewSharePanel.createdInAnotherBrowserTheServer")}</p>}
        {review.submissions.length > 0 && <div className="review-share-apply">
          <select aria-label={tr("reviewSharePanel.chooseClientFor", { title: review.title })} value={clients[review.review_id] || ""}
            onChange={(event) => setClients({ ...clients, [review.review_id]: event.target.value })}>
            <option value="">{tr("reviewSharePanel.latestRespondent")}</option>
            {review.submissions.map((submission) => <option key={submission.client_id} value={submission.client_id}>
              {submission.client_name} {tr("reviewSharePanel.revision", { version: submission.version })}</option>)}
          </select>
          <button type="button" className="btn btn-accent" disabled={!!pending} onClick={() => void apply(review)}><Check size={13} />{tr("reviewSharePanel.importPicksAndComments")}</button>
        </div>}
        {review.submissions.map((submission) => <details className="review-submission" key={submission.client_id}>
          <summary>{submission.client_name} {tr("reviewSharePanel.revision", { version: submission.version })} <time dateTime={submission.submitted_at}>{formatDate(submission.submitted_at)}</time></summary>
          <ul>{submission.selections.map((selection) => {
            const image = review.images.find((item) => item.image_id === selection.image_id);
            return <li key={selection.image_id}><strong>{image?.filename || selection.image_id}</strong>
              <span>{selectionLabel(selection.flag)} · {selection.rating} {tr("reviewSharePanel.stars")}</span>
              {selection.comment && <p>{selection.comment}</p>}</li>;
          })}</ul>
        </details>)}
        {review.status !== "revoked" && (
          confirmRevokeId === review.review_id ? (
            <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap", marginTop: 6 }}>
              <span className="delivery-note" style={{ margin: 0 }}>{tr("reviewSharePanel.revokingBlocksClientAccessToThis")}</span>
              <button
                type="button"
                className="review-revoke"
                disabled={!!pending}
                onClick={() => void revoke(review)}
              >
                <X size={12} />{tr("reviewSharePanel.confirmRevocation")}
              </button>
              <button
                type="button"
                className="btn btn-secondary"
                disabled={!!pending}
                onClick={() => setConfirmRevokeId(null)}
              >
                {tr("aiModelCenterDialog.cancel")}
              </button>
            </div>
          ) : (
            <button
              type="button"
              className="review-revoke"
              disabled={!!pending}
              onClick={() => setConfirmRevokeId(review.review_id)}
            >
              <X size={12} />{tr("reviewSharePanel.revokeLink")}
            </button>
          )
        )}
      </details>)}
    </div>
    {reviews.length === 0 && !error && <p className="delivery-note"><Send size={12} /> {tr("reviewSharePanel.submissionsWillAppearHereAfterYou")}</p>}
  </details>;
}
