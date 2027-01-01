import { tr } from "../i18n";
import { legacyPatterns as pattern, tagCode, tagTone } from "../i18n/cullLegacy";
import type { PhotoCullAnalysis } from "../types/api";

const tagLabels: Record<string, string> = {
  get soft_focus() { return tr("cullPresentation.softFocus"); },
  get face_underexposed() { return tr("cullPresentation.darkFace"); },
  get closed_eye() { return tr("eyeLoupePanel.eyesClosed"); }, get blurry_eye() { return tr("burstEyeMatrixView.outOfFocus"); }, get blurry_subject() { return tr("cullPresentation.subjectOutOfFocus"); }, get awkward_mouth() { return tr("cullPresentation.mouthOpen"); },
  get squint() { return tr("eyeLoupePanel.smilingSquint"); }, get all_open() { return tr("burstEyeMatrixView.allEyesOpen"); }, get open() { return tr("cullPresentation.eyesOpen"); }, get sharp_eye() { return tr("eyeLoupePanel.sharpEyes"); },
  get sharp_subject() { return tr("cullPresentation.sharpSubject"); }, get smile() { return tr("cullPresentation.naturalSmile"); }, get light() { return tr("cullPresentation.goodLighting"); }, get overexposed() { return tr("cullPresentation.faceOverexposed"); },
  get cropped() { return tr("cullPresentation.cutOffAtEdge"); }, get no_face() { return tr("cullPresentation.noFaceFallback"); }, get manual_best() { return tr("cullPresentation.manualBest"); }, get reject() { return tr("eyeLoupePanel.suggestedReject"); },
};

export function cullLabel(value: string) {
  let match;
  if ((match = pattern.person.exec(value))) return tr("portraitRetouchSections.person2", { value: match[1] });
  if ((match = pattern.burst.exec(value))) return tr("cullPresentation.burst", { match: match[1] });
  if ((match = pattern.single.exec(value))) return tr("cullPresentation.single", { match: match[1] });
  if ((match = pattern.manualBurst.exec(value))) return tr("cullPresentation.manualBurst", { match: match[1] });
  if ((match = pattern.manualSingle.exec(value))) return tr("cullPresentation.manualSingle", { match: match[1] });
  return value;
}

export function describe(tag: string, code = tagCode(tag)) {
  code = tagCode(tag, code);
  if (!Object.hasOwn(tagLabels, code)) return tag;
  const person = pattern.numberedTag.exec(tag)?.[1];
  const label = tagLabels[code];
  return person ? tr("cullPresentation.person", { person, label }) : label;
}

export function cullTags(photo: PhotoCullAnalysis, loupe = false) {
  return photo.tags.map((tag, index) => {
    const code = tagCode(tag, photo.reason_codes?.[index] ?? photo.tag_codes?.[index]);
    return { text: describe(tag, code), tone: tagTone(code, loupe) };
  });
}

function issues(text: string) {
  return text.split(", ").map((item) => describe(item)).join(", ");
}

export function recommendation(photo: PhotoCullAnalysis) {
  const score = Math.round(photo.overall_score);
  const focus = Math.round(photo.focus_score);
  const rank = photo.burst_rank;
  switch (photo.recommendation_code) {
    case "manual_best": return tr("photoLibrary.manuallySelectedAsBest");
    case "dismissed": return tr("photoLibrary.aiTagsDismissedManually");
    case "reject_closed_eyes": return tr("cullPresentation.closedEyesRejectSuggested", {
      value: photo.closed_eye_faces.map(index => tr("portraitRetouchSections.person2", { value: index + 1 })).join(", "),
    });
    case "reject_focus": return tr("cullPresentation.eyesOutOfFocusRejectSuggested", { match: focus });
    case "reject_score": return tr("cullPresentation.lowScoreRejectSuggested", { match: score });
    case "reject_mouth": return tr("cullPresentation.awkwardOpenMouthBelowGroupBest");
    case "reject_rank": return tr("cullPresentation.rankWellBelowBest", { match: rank });
    case "backup": return tr("cullPresentation.strongAlternateRankTotal", { match: rank, match2: score });
    case "single_sharp": return tr("cullPresentation.singleOpenSharpEyesTotal", { match: score });
    default: return cullReason(photo.recommendation_reason, photo.recommendation_code);
  }
}

export function cullReason(value: string, code?: string): string {
  // Existing engines include counts and scores only in the legacy detail.
  // Preserve them where available, otherwise use the stable recommendation.
  const detail = legacyReason(value);
  if (!code || detail !== value) return detail;
  switch (code) {
    case "best_overall": return tr("cullPresentation.best");
    case "best_with_issues": return tr("cullPresentation.bestWithIssues");
    case "only_eyes_open": return tr("cullPresentation.onlyOpen");
    case "single_review": return tr("cullPresentation.review");
    case "closed_eyes_present": return tr("cullPresentation.closedPresent");
    case "blur_present": return tr("cullPresentation.blurPresent");
    default: return value;
  }
}

function legacyReason(value: string): string {
  const [head, rest] = value.split(pattern.result);
  if (rest) return [head, ...rest.split("、")].map(legacyReason).join(" · ");
  let match;
  if ((match = pattern.champion.exec(value))) return tr("cullPresentation.manualBest2", { match: match[1] });
  if ((match = pattern.closed.exec(value))) return tr("cullPresentation.blinks", { match: match[1] });
  if ((match = pattern.blurry.exec(value))) return tr("cullPresentation.outOfFocus", { match: match[1] });
  if ((match = pattern.top.exec(value))) return tr("cullPresentation.bestOfEyesTotal", { match: match[1], match2: match[2], match3: match[3] });
  if ((match = pattern.clear.exec(value))) return tr("cullPresentation.onlyOneOfWithAllEyes", { match: match[1], match2: match[2] });
  if ((match = pattern.relative.exec(value))) return tr("cullPresentation.bestOfButCheck", { match: match[1], issues: issues(match[2]) });
  if ((match = pattern.sharp.exec(value))) return tr("cullPresentation.singleOpenSharpEyesTotal", { match: match[1] });
  if ((match = pattern.defects.exec(value))) return tr("cullPresentation.singleShotIssues", { issues: issues(match[1]) });
  if ((match = pattern.closedReject.exec(value))) return tr("cullPresentation.closedEyesRejectSuggested", { value: match[1].split("、").map(cullLabel).join(", ") });
  if ((match = pattern.blurryReject.exec(value))) return tr("cullPresentation.eyesOutOfFocusRejectSuggested", { match: match[1] });
  if ((match = pattern.weakReject.exec(value))) return tr("cullPresentation.lowScoreRejectSuggested", { match: match[1] });
  if (pattern.mouthReject.test(value)) return tr("cullPresentation.awkwardOpenMouthBelowGroupBest");
  if ((match = pattern.lower.exec(value))) return tr("cullPresentation.rankWellBelowBest", { match: match[1] });
  if ((match = pattern.backup.exec(value))) return tr("cullPresentation.strongAlternateRankTotal", { match: match[1], match2: match[2] });
  return describe(value);
}
