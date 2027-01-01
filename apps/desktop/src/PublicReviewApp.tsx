import { formatDate, formatNumber, locale, tr } from "./i18n";
import { LanguageSelect } from "./i18n/LanguageSelect";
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
    if (error.status === 410) return tr("publicReviewApp.thisLinkExpiredOrWasClosed");
    if (error.status === 404) return tr("publicReviewApp.galleryNotFoundCheckTheFull");
    if (error.status === 409) return tr("publicReviewApp.aNewerSubmissionExistsInAnother");
    if (error.status === 422) return tr("publicReviewApp.enterYourNameAndCheckEach");
    if (error.status > 0) return error.message;
  }
  return error instanceof Error ? error.message : tr("publicReviewApp.photoReviewIsUnavailableTryAgain");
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
      if (replaceDraft) setNotice(result.submission ? tr("publicReviewApp.latestSubmissionLoaded") : tr("publicReviewApp.photographerSInitialChoicesRestored"));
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
    document.title = tr("publicReviewApp.photoReview", { title: gallery.title });
    return () => { document.title = "Portrait Craft"; };
  }, [gallery, locale()]);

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
      setError(tr("publicReviewApp.enterYourNameSoThePhotographer"));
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
        setNotice(tr("publicReviewApp.versionSentToThePhotographer", { version: submission.version }));
      } else {
        setDraft((current) => current ? { ...current, baseVersion: submission.version } : current);
        setNotice(tr("publicReviewApp.versionSentYourNewerEditsWere", { version: submission.version }));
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
    return <main className="review-state-page"><LanguageSelect /><LoaderCircle className="review-spin" size={30} />
      <h1>{tr("publicReviewApp.openingYourGallery")}</h1><p>{tr("publicReviewApp.loadingTheSecureLinkAndPreviews")}</p></main>;
  }

  if (error && !gallery) {
    return <main className="review-state-page"><LanguageSelect /><AlertCircle size={36} />
      <h1>{tr("publicReviewApp.couldnTOpenTheGallery")}</h1><p role="alert">{error}</p>
      <button type="button" className="review-primary" onClick={() => void load()}>{tr("publicReviewApp.reload")}</button>
      <small>{tr("publicReviewApp.useTheFullLinkFromYour")}</small></main>;
  }

  if (!gallery || !draft || !active || !selection) return null;
  const expiry = formatDate(gallery.expires_at, {
    year: "numeric", month: "long", day: "numeric", hour: "2-digit", minute: "2-digit",
  });

  return (
    <div className="public-review">
      <header className="review-header">
        <div className="review-wordmark"><ImageIcon size={20} /><span>PORTRAIT <b>/</b> {tr("publicReviewApp.clientSelect")}</span></div>
        <div className="review-deadline"><span>{tr("publicReviewApp.reviewBy")}</span><time dateTime={gallery.expires_at}>{expiry}</time></div>
        <LanguageSelect />
      </header>

      <form className="review-workspace" onSubmit={(event) => { event.preventDefault(); void submit(); }}>
        <section className="review-intro" aria-labelledby="review-title">
          <div><p className="review-overline">{tr("publicReviewApp.yourFavoriteFrames")}</p>
            <h1 id="review-title">{gallery.title}</h1>
            <p>{tr("publicReviewApp.pickYourFavoritesRatePhotosAnd")}</p></div>
          <label className="review-name-label" htmlFor="review-client-name">{tr("publicReviewApp.yourName")}
            <input id="review-client-name" value={draft.clientName} required maxLength={80}
              autoComplete="name" placeholder={tr("publicReviewApp.eGAlex")}
              onChange={(event) => {
                draftRevRef.current += 1;
                const value = event.target.value;
                setDraft((current) => current ? { ...current, clientName: value } : current);
                setNotice(null);
              }} />
            <small>{tr("publicReviewApp.onlyThePhotographerSeesYourName")}</small>
          </label>
        </section>

        <div className="review-status-strip" aria-label={tr("publicReviewApp.reviewProgress")}>
          <span><strong>{formatNumber(gallery.images.length)}</strong> {tr(gallery.images.length === 1 ? "publicReviewApp.onePhoto" : "publicReviewApp.photos")}</span>
          <span><strong>{formatNumber(keptCount)}</strong> {tr(keptCount === 1 ? "publicReviewApp.onePick" : "publicReviewApp.picks")}</span>
          <span><strong>{formatNumber(commentCount)}</strong> {tr(commentCount === 1 ? "publicReviewApp.oneComment" : "publicReviewApp.comments")}</span>
          <span className="review-status-submission">{draft.baseVersion > 0
            ? tr("publicReviewApp.versionSentYouCanStillEdit", { baseVersion: draft.baseVersion }) : tr("publicReviewApp.notSubmitted")}</span>
        </div>

        <nav className="review-filmstrip" aria-label={tr("publicReviewApp.chooseAPhoto")}>
          {gallery.images.map((image, index) => {
            const item = draft.selections[image.image_id];
            return <button type="button" key={image.image_id}
              className={`review-thumbnail ${image.image_id === activeId ? "active" : ""}`}
              aria-label={tr("publicReviewApp.viewPhoto", { value: index + 1, filename: image.filename })}
              aria-pressed={image.image_id === activeId} onClick={() => choose(index)}>
              <img src={image.preview_url} alt="" loading="lazy" width={image.width} height={image.height} />
              <span>{String(index + 1).padStart(2, "0")} · {image.filename}</span>
              <i className={`review-flag-dot ${item.flag}`} aria-label={item.flag === "keep" ? tr("publicReviewApp.picked") : item.flag === "reject" ? tr("publicReviewApp.excluded") : tr("publicReviewApp.unmarked")} />
            </button>;
          })}
        </nav>

        <main className="review-stage">
          <section className="review-photo-panel" aria-label={tr("publicReviewApp.photo", { value: activeIndex + 1 })}>
            <div className="review-photo-counter">{tr("publicReviewApp.frame")} <strong>{String(activeIndex + 1).padStart(2, "0")}</strong> / {String(gallery.images.length).padStart(2, "0")}</div>
            {imageFailed ? <div className="review-image-fallback"><ImageIcon size={36} />
              <p>{tr("publicReviewApp.thisPreviewIsUnavailable")}</p><span>{tr("publicReviewApp.tryAnotherPhotoOrReloadThe")}</span></div> :
              <img className="review-main-image" src={active.preview_url} alt={tr("publicReviewApp.photo2", { filename: active.filename })}
                width={active.width} height={active.height} onError={() => setImageFailed(true)} />}
            <div className="review-photo-navigation">
              <button type="button" className="review-icon-button" aria-label={tr("publicReviewApp.previousPhoto")}
                disabled={activeIndex === 0} onClick={() => choose(activeIndex - 1)}><ArrowLeft size={19} />{tr("publicReviewApp.previous")}</button>
              <span title={active.filename}>{active.filename}</span>
              <button type="button" className="review-icon-button" aria-label={tr("publicReviewApp.nextPhoto")}
                disabled={activeIndex === gallery.images.length - 1}
                onClick={() => choose(activeIndex + 1)}>{tr("publicReviewApp.next")}<ArrowRight size={19} /></button>
            </div>
          </section>

          <aside className="review-controls" aria-label={tr("publicReviewApp.choiceAndFeedbackForThisPhoto")}>
            <div><p className="review-control-label">{tr("publicReviewApp.thisPhoto")}</p><h2>{tr("publicReviewApp.keepThisMoment")}</h2></div>
            <div className="review-choice-group" role="group" aria-label={tr("publicReviewApp.keepOrExclude")}>
              <button type="button" className={`review-choice keep ${selection.flag === "keep" ? "selected" : ""}`}
                aria-pressed={selection.flag === "keep"}
                onClick={() => updateSelection({ flag: selection.flag === "keep" ? "none" : "keep" })}>
                <Check size={21} /><span>{tr("publicReviewApp.keep")}</span><small>{tr("publicReviewApp.iLikeThisOne")}</small></button>
              <button type="button" className={`review-choice reject ${selection.flag === "reject" ? "selected" : ""}`}
                aria-pressed={selection.flag === "reject"}
                onClick={() => updateSelection({ flag: selection.flag === "reject" ? "none" : "reject" })}>
                <X size={21} /><span>{tr("publicReviewApp.exclude")}</span><small>{tr("publicReviewApp.skipForNow")}</small></button>
            </div>
            <fieldset className="review-rating"><legend>{tr("publicReviewApp.rating")}</legend>
              <div>{([1, 2, 3, 4, 5] as const).map((rating) => <button type="button" key={rating}
                className={rating <= selection.rating ? "active" : ""}
                aria-label={tr(rating === 1 ? "publicReviewApp.oneStar" : "publicReviewApp.stars", { filename: active.filename, rating })} aria-pressed={selection.rating === rating}
                title={tr(rating === 1 ? "publicReviewApp.oneStarClickAgainToClear" : "publicReviewApp.starsClickAgainToClear", { rating })}
                onClick={() => updateSelection({ rating: selection.rating === rating ? 0 : rating })}>
                <Star size={29} fill={rating <= selection.rating ? "currentColor" : "none"} /></button>)}</div>
              <small>{selection.rating ? tr(selection.rating === 1 ? "publicReviewApp.oneStarRating" : "publicReviewApp.stars2", { rating: selection.rating }) : tr("publicReviewApp.unrated")}</small>
            </fieldset>
            <label className="review-comment"><span><MessageSquare size={17} />{tr("publicReviewApp.commentsForThePhotographer")}</span>
              <textarea value={selection.comment} maxLength={2000} rows={5}
                placeholder={tr("publicReviewApp.iLikeThisSmilePleaseBrighten")}
                onChange={(event) => updateSelection({ comment: event.target.value })} />
              <small>{selection.comment.length} / 2000</small></label>
            <p className="review-privacy">{tr("publicReviewApp.editedJpegPreviewsOnlyRawFiles")}</p>
          </aside>
        </main>

        {storageWarning && <p className="review-warning" role="status">{tr("publicReviewApp.yourBrowserBlockedDraftStorageSubmit")}</p>}
        {error && <div className="review-error" role="alert"><AlertCircle size={19} /><span>{error}</span>
          {conflict && <button type="button" onClick={() => void load(true)}>{tr("publicReviewApp.loadLatestSubmission")}</button>}</div>}
        {notice && <div className="review-notice" role="status"><CheckCircle2 size={19} />{notice}</div>}

        <footer className="review-submit-bar">
          <div><strong>{tr("publicReviewApp.submitWhenYouReDone")}</strong>
            <span>{tr("publicReviewApp.yourRatingsChoicesAndCommentsGo")}</span></div>
          <button type="submit" className="review-primary" disabled={submitting || loading}>
            {submitting ? <LoaderCircle className="review-spin" size={19} /> : <Send size={19} />}
            {submitting ? tr("publicReviewApp.submitting") : draft.baseVersion > 0 ? tr("publicReviewApp.submitUpdates") : tr("publicReviewApp.sendChoicesAndComments")}
          </button>
        </footer>
      </form>
    </div>
  );
}
