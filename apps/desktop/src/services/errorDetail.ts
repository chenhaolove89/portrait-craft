import { tr, formatMessage, hasMessage } from "../i18n";
type RecordData = Record<string, unknown>;
function fields(value: unknown): RecordData {
  return value && typeof value === "object" && !Array.isArray(value) ? value as RecordData : {};
}
function text(value: unknown) {
  return typeof value === "string" ? value : "";
}

function codedMessage(code: string, params: RecordData) {
  const reason = text(params.reason) || text(params.license_reason);
  const key = "backend." + code;
  if (hasMessage(key)) {
    const values = Object.fromEntries(Object.entries(params).filter(
      (item): item is [string, string | number] => ["string", "number"].includes(typeof item[1]),
    ));
    const message = formatMessage(key, values);
    if (!/\{\w+\}/.test(message)) return message;
  }
  switch (code.toLowerCase().replace(/[.-]/g, "_")) {
    case "project_not_found": return tr("errorDetail.projectNotFound");
    case "review_not_found":
    case "share_not_found": return tr("publicReviewApp.galleryNotFoundCheckTheFull");
    case "review_expired":
    case "share_expired": return tr("publicReviewApp.thisLinkExpiredOrWasClosed");
    case "review_conflict": return tr("publicReviewApp.aNewerSubmissionExistsInAnother");
    case "workspace_conflict":
    case "project_conflict": return tr("errorDetail.projectUpdatedElsewhereReload");
    case "image_conflict":
    case "revision_conflict": return tr("errorDetail.aNewerPhotoVersionExistsResolve");
    case "authorization_expired":
    case "authentication_failed": return tr("errorDetail.sessionExpiredSignInAgain");
    case "license_required":
    case "license_invalid":
    case "license_validation_failed": return reason ? tr("errorDetail.commercialLicenseCheckFailed", { reason }) : tr("errorDetail.checkYourCommercialLicense");
    case "original_read_only": return tr("errorDetail.originalsAreReadOnlyChooseAnother");
    default: return "";
  }
}

// The engine may return a top-level envelope, a FastAPI detail object or validation rows.
export function errorDetail(value: unknown, fallback: string) {
  const body = fields(value);
  const detail = fields(body.detail);
  const licenseReason = text(body.license_reason) || text(detail.license_reason);
  const code = text(body.code) || text(detail.code);
  const params = { ...fields(detail.params), ...fields(body.params) };
  if (licenseReason) params.license_reason = licenseReason;
  let message = Array.isArray(body.detail) ? "" : codedMessage(code, params);
  if (!message && Array.isArray(body.detail)) {
    const entries = body.detail.map(fields);
    const lines = new Set(entries.map((entry) => {
      const field = Array.isArray(entry.loc) ? entry.loc.filter((part) => part !== "body").join(".") : "";
      const msg = codedMessage(text(entry.code), fields(entry.params)) || text(entry.msg);
      return field && msg ? `${field}: ${msg}` : msg;
    }).filter(Boolean));
    const summary = [...lines].slice(0, 3).join(" · ") + (lines.size > 3 ? " " + tr("errorDetail.ofTotal", { count: lines.size }) : "");
    message = entries.filter((row) => row.type === "extra_forbidden").length >= 3
      ? tr("errorDetail.clientAndEngineVersionsDifferQuit", { summary }) : summary;
  }
  if (licenseReason && !message) message = tr("errorDetail.commercialLicenseCheckFailed", { reason: licenseReason });
  return {
    message: message || text(body.detail) || text(detail.message) || text(body.message) || text(value) || fallback,
    currentImage: detail.current_image ?? body.current_image,
    licenseReason: licenseReason || undefined,
  };
}
