import { tr } from "../i18n";
import { AlertTriangle, CheckCircle2, ChevronDown, ChevronRight, FileWarning, Sparkles, X } from "lucide-react";
import { useState } from "react";
import type { PresetBatchImportResponse, PresetImportReport, PresetV2 } from "../types/api";

const FORMAT_LABELS: Record<string, string> = {
  lightroom_xmp: "LR XMP",
  get lightroom_lrtemplate() { return tr("presetImportDiagnosticsCard.lrClassic"); },
  get lightroom_dng() { return tr("presetImportDiagnosticsCard.lrMobileDng"); },
  get photoshop_acv() { return tr("presetImportDiagnosticsCard.psAcvCurves"); },
  get photoshop_amp() { return tr("presetImportDiagnosticsCard.psAmpCurves"); },
  lut_cube: "3D CUBE",
  lut_3dl: "3DL LUT",
  lut_look: "Adobe LOOK",
  capture_one_costyle: "Capture One",
  capture_one_copreset: "Capture One",
  davinci_drx: "DaVinci DRX",
  get portrait_craft_v2() { return tr("presetImportDiagnosticsCard.nativeV2"); },
  get portrait_craft_v1() { return tr("presetImportDiagnosticsCard.legacyV1"); },
  get preset_pack_zip() { return tr("presetImportDiagnosticsCard.presetPack"); },
};

interface PresetImportDiagnosticsCardProps {
  result: PresetBatchImportResponse;
  presetMap: Map<string, PresetV2>;
  onApplyPreset: (preset: PresetV2) => void;
  onDismiss: () => void;
}

function ReportItemRow({
  report,
  preset,
  onApplyPreset,
}: {
  report: PresetImportReport;
  preset?: PresetV2;
  onApplyPreset: (preset: PresetV2) => void;
}) {
  const [expanded, setExpanded] = useState(false);
  const fmtLabel = FORMAT_LABELS[report.detected_format] || report.detected_format;
  const hasDetails = report.diagnostics.length > 0;

  return (
    <div className="preset-import-diag-row">
      <div className="preset-import-diag-head">
        <button
          type="button"
          className="preset-import-diag-toggle"
          disabled={!hasDetails}
          aria-expanded={expanded}
          onClick={() => setExpanded((prev) => !prev)}
        >
          {hasDetails ? (
            expanded ? <ChevronDown size={12} aria-hidden="true" /> : <ChevronRight size={12} aria-hidden="true" />
          ) : (
            <Sparkles size={11} aria-hidden="true" />
          )}
          <span className="preset-import-fmt-pill">{fmtLabel}</span>
          <strong className="preset-import-item-name" title={report.filename}>
            {report.preset_name || report.filename}
          </strong>
        </button>
        {preset && (
          <button
            type="button"
            className="link-btn preset-import-apply-btn"
            onClick={() => onApplyPreset(preset)}
          >
            {tr("presetImportDiagnosticsCard.apply")}
          </button>
        )}
      </div>

      <div className="preset-import-diag-summary">{report.fidelity_summary}</div>

      {report.warnings.map((warning, idx) => (
        <div key={idx} className="preset-import-diag-warning">
          <AlertTriangle size={11} aria-hidden="true" />
          <span>{warning}</span>
        </div>
      ))}

      {expanded && report.diagnostics.length > 0 && (
        <ul className="preset-import-diag-list">
          {report.diagnostics.map((diag, idx) => (
            <li key={`${diag.source_key}-${idx}`} className={`is-${diag.status}`}>
              <span className="preset-import-diag-status">
                {diag.status === "mapped" ? tr("presetImportDiagnosticsCard.mapped") : diag.status === "approximate" ? tr("presetImportDiagnosticsCard.approximate") : tr("presetImportDiagnosticsCard.skipped")}
              </span>
              <code>{diag.source_key}</code>
              {diag.target_field && <span className="preset-import-diag-arrow">→ {diag.target_field}</span>}
              {diag.note && <span className="preset-import-diag-note">{diag.note}</span>}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

export function PresetImportDiagnosticsCard({
  result,
  presetMap,
  onApplyPreset,
  onDismiss,
}: PresetImportDiagnosticsCardProps) {
  return (
    <section className="preset-import-diagnostics" aria-label={tr("presetImportDiagnosticsCard.studioPresetImportReport")}>
      <div className="preset-import-diagnostics-top">
        <div className="preset-import-diagnostics-title">
          <CheckCircle2 size={13} aria-hidden="true" />
          <strong>{tr("presetImportDiagnosticsCard.importReport")}</strong>
          <span className="preset-import-count-chip is-ok">{tr("deliveryJobs.success")} {result.imported_count}</span>
          {result.imported_luts > 0 && (
            <span className="preset-import-count-chip is-lut">LUT {result.imported_luts}</span>
          )}
          {result.failed_count > 0 && (
            <span className="preset-import-count-chip is-err">{tr("deliveryJobs.failed")} {result.failed_count}</span>
          )}
        </div>
        <button
          type="button"
          className="preset-slot-icon-btn"
          aria-label={tr("presetImportDiagnosticsCard.closeImportReport")}
          title={tr("presetImportDiagnosticsCard.closeReport")}
          onClick={onDismiss}
        >
          <X size={13} />
        </button>
      </div>

      {result.reports.length > 0 && (
        <div className="preset-import-diagnostics-list">
          {result.reports.map((report, idx) => (
            <ReportItemRow
              key={`${report.preset_id || report.filename}-${idx}`}
              report={report}
              preset={report.preset_id ? presetMap.get(report.preset_id) : undefined}
              onApplyPreset={onApplyPreset}
            />
          ))}
        </div>
      )}

      {result.errors.length > 0 && (
        <div className="preset-import-errors" role="alert">
          <div className="preset-import-errors-head">
            <FileWarning size={12} aria-hidden="true" />
            <span>{tr("presetImportDiagnosticsCard.following")} {result.errors.length} {tr("presetImportDiagnosticsCard.itemsSkippedSafely")}</span>
          </div>
          <ul>
            {result.errors.map((err, idx) => (
              <li key={`${err.filename}-${idx}`}>
                <strong>{err.filename}</strong>：{err.error}
              </li>
            ))}
          </ul>
        </div>
      )}
    </section>
  );
}
