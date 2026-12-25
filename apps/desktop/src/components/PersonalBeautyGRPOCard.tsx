import { isTauri } from "@tauri-apps/api/core";
import { open } from "@tauri-apps/plugin-dialog";
import { Download, FolderOpen } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { comparePersonalBeautyGRPO, configurePersonalBeautyGRPO } from "../services/client";
import type {
  PersonalBeautyGRPOComparison,
  PersonalBeautyGRPOStatus,
  WorkbenchRecipe,
} from "../types/api";

interface PersonalBeautyGRPOCardProps {
  status: PersonalBeautyGRPOStatus;
  photoPath: string;
  recipe?: WorkbenchRecipe;
  onConfigured: (status: PersonalBeautyGRPOStatus) => void;
}

interface PhotoSelection {
  path: string;
  recipe: WorkbenchRecipe;
}

export function PersonalBeautyGRPOCard({
  status,
  photoPath,
  recipe,
  onConfigured,
}: PersonalBeautyGRPOCardProps) {
  const photo = useMemo(() => photoPath && recipe ? { path: photoPath, recipe } : null, [photoPath, recipe]);
  const [confirmed, setConfirmed] = useState<PhotoSelection | null>(null);
  const [comparison, setComparison] = useState<{
    photo: PhotoSelection;
    result: PersonalBeautyGRPOComparison;
  } | null>(null);
  const [bundleDraft, setBundleDraft] = useState<string | null>(null);
  const [action, setAction] = useState<"configure" | "compare" | null>(null);
  const [error, setError] = useState<string | null>(null);
  const latestPhotoPathRef = useRef(photoPath);
  latestPhotoPathRef.current = photoPath;
  const ready = status.state === "ready";
  const canCompare = photo !== null && confirmed === photo && action === null;
  const result = comparison?.photo === photo ? comparison?.result : undefined;
  const photoName = photoPath.split(/[\\/]/).pop() || photoPath;

  useEffect(() => {
    setError(null);
  }, [photoPath]);

  const configure = async (path?: string) => {
    if (!path && !isTauri()) {
      setBundleDraft((prev) => (prev === null ? (status.bundle_path ?? "") : prev));
      return;
    }
    setError(null);
    setAction("configure");
    try {
      const selected = path || await open({
        title: "选择 BeautyGRPO 模型目录",
        directory: true,
        multiple: false,
      });
      if (typeof selected !== "string") return;
      onConfigured(await configurePersonalBeautyGRPO(selected));
      setBundleDraft(null);
      setComparison(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "模型包验证失败");
    } finally {
      setAction(null);
    }
  };

  const compare = async () => {
    if (!photo || !canCompare) return;
    const reqPhoto = photo;
    setError(null);
    setAction("compare");
    setComparison(null);
    try {
      const next = await comparePersonalBeautyGRPO(reqPhoto.path, reqPhoto.recipe);
      if (latestPhotoPathRef.current !== reqPhoto.path) return;
      setComparison({ photo: reqPhoto, result: next });
    } catch (err) {
      if (latestPhotoPathRef.current !== reqPhoto.path) return;
      setError(err instanceof Error ? err.message : "无法生成本地对照");
    } finally {
      setAction(null);
    }
  };

  return (
    <section className="ai-tier-section" aria-labelledby="ai-personal-models-title">
      <div className="ai-section-head">
        <h3 id="ai-personal-models-title" className="ai-section-title">个人自用模型</h3>
      </div>
      <div className="ai-model-row ai-personal-model">
        <div className="ai-personal-model-line">
          <div className="ai-model-title-row">
            <strong>BeautyGRPO</strong>
            <span className="ai-model-tag noncommercial">非商用</span>
            {ready && <span className="ai-verified-ok" title={status.bundle_path ?? undefined}>本地就绪</span>}
          </div>
          {status.state !== "unsupported" && (
            <button type="button" className="btn btn-glass btn-xs" disabled={action !== null}
              onClick={() => void configure()}>
              <FolderOpen size={13} aria-hidden="true" />
              {ready ? "更换模型目录" : "选择模型目录"}
            </button>
          )}
        </div>
        {status.state === "unsupported" && <p className="ai-personal-message">当前模型包需要 Windows 和 NVIDIA CUDA。</p>}
        {bundleDraft !== null && (
          <form className="ai-personal-model-line" onSubmit={(event) => {
            event.preventDefault();
            if (bundleDraft.trim() && action === null) void configure(bundleDraft.trim());
          }}>
            <input type="text" aria-label="BeautyGRPO 模型目录" placeholder="本地模型目录"
              maxLength={4096} value={bundleDraft} disabled={action !== null}
              onChange={(event) => setBundleDraft(event.currentTarget.value)} />
            <button type="submit" className="btn btn-glass btn-xs" disabled={!bundleDraft.trim() || action !== null}>校验并接入</button>
          </form>
        )}
        {ready && (
          photo ? (
            <div className="ai-personal-model-line">
              <div className="ai-personal-selected-photo">
                <span title={photoName}>{photoName}</span>
                <label>
                  <input type="checkbox" checked={confirmed === photo} disabled={action !== null}
                    onChange={(event) => setConfirmed(event.currentTarget.checked ? photo : null)} />
                  已确认是非老年成年人的单人照（多频段 AI 皮肤/光影融合 · 锁定五官与原生毛孔）
                </label>
              </div>
              <button type="button" className="btn btn-accent btn-xs" disabled={!canCompare} onClick={() => void compare()}>
                生成 AI 精修对照
              </button>
            </div>
          ) : <p className="ai-personal-message">选择一张照片后可生成 BeautyGRPO 多频段 AI 精修对照（推理前自动释放 ONNX 显存）。</p>
        )}
        {action && (
          <p className="ai-personal-message" role="status">
            {action === "configure" ? "正在接入本地模型…" : "已释放其他显存模型，正在本地运行 BeautyGRPO 多频段精修，通常需要几分钟…"}
          </p>
        )}
        {error && <p className="ai-personal-message ai-dl-error" role="alert">{error}</p>}
        {result?.message && <p className="ai-personal-message" role="status">{result.message}</p>}
        {result?.applied && result.baseline && result.evaluated && (
          <>
            <div className="ai-personal-comparison">
              <figure>
                <img src={result.baseline} alt="常规修图效果" />
                <figcaption>常规修图</figcaption>
              </figure>
              <figure>
                <img src={result.evaluated} alt="加入 BeautyGRPO 多频段 AI 精修融合后的效果" />
                <figcaption>加入 BeautyGRPO</figcaption>
              </figure>
            </div>
            <a className="btn btn-glass btn-xs ai-personal-download" href={result.evaluated}
              download={`${photoName.replace(/\.[^.]+$/, "")}-BeautyGRPO.png`}>
              <Download size={13} aria-hidden="true" /> 保存 PNG 预览
            </a>
          </>
        )}
      </div>
    </section>
  );
}
