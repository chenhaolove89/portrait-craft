import {
  Blend,
  Crosshair,
  Eye,
  EyeOff,
  Layers2,
  Pipette,
  Sparkles,
  Stamp,
  Trash2,
  Undo2,
} from "lucide-react";
import { defaultFrequencySeparation } from "../services/recipes";
import type {
  EditSettings,
  FreqSepMethod,
  FreqSepSoloView,
  FreqSepToolMode,
  FrequencySeparationSettings,
} from "../types/api";
import type { FrequencySeparationEditorState } from "./FrequencySeparationCanvas";
import { isHighFreqTool } from "./FrequencySeparationCanvas";
import { OpticalSlider } from "./OpticalSlider";

interface FrequencySeparationControlsProps {
  settings: EditSettings;
  state: FrequencySeparationEditorState;
  previewReady: boolean;
  onState: (patch: Partial<FrequencySeparationEditorState>) => void;
  onUpdateConfig: (patch: Partial<Pick<FrequencySeparationSettings, "method" | "split_radius" | "radius_px">>, label: string) => void;
  onUndoLow: () => void;
  onUndoHigh: () => void;
  onClearAll: () => void;
}

const SOLO_VIEWS: ReadonlyArray<{ id: FreqSepSoloView; label: string; hint: string }> = [
  { id: "composite", label: "合成效果", hint: "查看低频光影与高频纹理无损合成效果" },
  { id: "low", label: "仅低频光影", hint: "隐藏毛孔纹理，专注检视肤色色块与光影起伏" },
  { id: "high", label: "仅高频纹理", hint: "50% 中性灰线性光纹理检视，毛孔/痘印/碎发一览无余" },
];

const METHODS: ReadonlyArray<{ id: FreqSepMethod; label: string; hint: string }> = [
  { id: "median_bilateral", label: "保边无光晕", hint: "中值+双边保边核，杜绝发际线与五官高对比泛白光晕" },
  { id: "gaussian", label: "标准高斯", hint: "经典 Photoshop 高斯低频拆分核，过渡柔和" },
];

export function FrequencySeparationControls({
  settings,
  state,
  previewReady,
  onState,
  onUpdateConfig,
  onUndoLow,
  onUndoHigh,
  onClearAll,
}: FrequencySeparationControlsProps) {
  const fs = settings.frequency_separation ?? defaultFrequencySeparation();
  const lowCount = fs.low_strokes.length;
  const highCount = fs.high_strokes.length;
  const totalCount = lowCount + highCount;
  const highActive = isHighFreqTool(state.tool);

  const selectTool = (tool: FreqSepToolMode) => {
    const switchingToHigh = isHighFreqTool(tool);
    const defaultRadius = switchingToHigh ? Math.min(state.radius, 0.024) : Math.max(state.radius, 0.036);
    const defaultFlow = tool === "high_clone" || tool === "high_heal" ? 0.88 : 0.46;
    onState({
      active: true,
      tool,
      radius: Math.round(defaultRadius * 1000) / 1000,
      feather: switchingToHigh ? 0.45 : 0.72,
      flow: defaultFlow,
    });
  };

  return (
    <div className="freq-sep-controls" aria-label="手工高低频分离双层精修">
      <div className="liquify-header-row">
        <span className="liquify-count-badge tnum">
          <Layers2 size={12} aria-hidden="true" /> 低频 {lowCount} · 高频 {highCount}
        </span>
        <button
          type="button"
          className={`btn btn-xs ${state.active ? "btn-accent" : "btn-glass"}`}
          disabled={!previewReady}
          aria-pressed={state.active}
          onClick={() => onState({ active: !state.active, ...(state.active ? { soloView: "composite" } : {}) })}
        >
          {state.active ? "退出高低频 (F)" : "进入高低频 (F)"}
        </button>
      </div>

      {/* ── 单频检视切换（合成 / 仅低频光影 / 仅高频 50% 灰纹理） ── */}
      <div className="freq-sep-block">
        <span className="freq-sep-sublabel">单频检视视图（Solo Preview）</span>
        <div className="edit-tabs freq-sep-solo-tabs" role="group" aria-label="高低频单频检视模式">
          {SOLO_VIEWS.map((view) => (
            <button
              key={view.id}
              type="button"
              aria-pressed={state.soloView === view.id}
              disabled={!previewReady}
              title={view.hint}
              onClick={() => onState({ soloView: view.id })}
            >
              {view.label}
            </button>
          ))}
        </div>
      </div>

      {/* ── 拆分核与拆分半径 ── */}
      <div className="freq-sep-block">
        <div className="freq-sep-row-head">
          <span className="freq-sep-sublabel">低频拆分核</span>
          <span className="freq-sep-radius-chip tnum">
            半径 {(fs.split_radius * 100).toFixed(2)}%
          </span>
        </div>
        <div className="edit-tabs freq-sep-method-tabs" role="group" aria-label="高低频拆分核">
          {METHODS.map((m) => (
            <button
              key={m.id}
              type="button"
              aria-pressed={fs.method === m.id}
              disabled={!previewReady}
              title={m.hint}
              onClick={() => onUpdateConfig({ method: m.id }, `高低频拆分核：${m.label}`)}
            >
              {m.label}
            </button>
          ))}
        </div>
        <OpticalSlider
          label="拆分半径 (0.2% – 2.5%)"
          min={0.002}
          max={0.025}
          step={0.0005}
          scale={100}
          suffix="%"
          defaultValue={0.008}
          value={fs.split_radius}
          disabled={!previewReady}
          hint="数值越小保留更多细腻光影，越大可将粗大痘印与斑块纳入高频"
          onChange={(val) =>
            onUpdateConfig(
              { split_radius: Math.round(val * 10000) / 10000, radius_px: null },
              "调整高低频拆分半径",
            )
          }
        />
      </div>

      {/* ── 双层四态画笔工具 ── */}
      <div className="freq-sep-block">
        <span className="freq-sep-sublabel">低频层 · 光影与色彩（100% 不伤毛孔）</span>
        <div className="edit-tabs freq-sep-tool-tabs" role="group" aria-label="低频层画笔模式">
          <button
            type="button"
            aria-pressed={state.active && state.tool === "mixer_smooth"}
            disabled={!previewReady}
            title="沿笔触方向柔和匀平斑驳阴影、泪沟暗沉与色块，上层毛孔纹丝不动"
            onClick={() => selectTool("mixer_smooth")}
          >
            <Blend size={13} aria-hidden="true" /> 柔笔匀光影 (Mixer)
          </button>
          <button
            type="button"
            aria-pressed={state.active && state.tool === "low_sample_paint"}
            disabled={!previewReady}
            title="Alt+点击拾取邻近健康肤色低频色值，柔边扫匀红血丝/暗黄斑块"
            onClick={() => selectTool("low_sample_paint")}
          >
            <Pipette size={13} aria-hidden="true" /> 低频吸色柔涂
          </button>
        </div>
      </div>

      <div className="freq-sep-block">
        <span className="freq-sep-sublabel">高频层 · 毛孔与细节（100% 不染底色）</span>
        <div className="edit-tabs freq-sep-tool-tabs" role="group" aria-label="高频层画笔模式">
          <button
            type="button"
            aria-pressed={state.active && state.tool === "high_clone"}
            disabled={!previewReady}
            title="Alt+点击拾取干净皮肤毛孔纹理源点，仅移植高频纹理，零色差贴片"
            onClick={() => selectTool("high_clone")}
          >
            <Stamp size={13} aria-hidden="true" /> 高频克隆图章 (Alt取源)
          </button>
          <button
            type="button"
            aria-pressed={state.active && state.tool === "high_heal"}
            disabled={!previewReady}
            title="衰减异常高频突刺（痘印/粉刺/干皮/单根碎发），保留周边微毛孔"
            onClick={() => selectTool("high_heal")}
          >
            <Sparkles size={13} aria-hidden="true" /> 高频祛瑕疵 / 碎发
          </button>
        </div>
      </div>

      {/* ── 模式实时提示条 ── */}
      {state.active && state.tool === "high_clone" && (
        <p className="person-hint freq-sep-tip" role="status">
          <Crosshair size={12} aria-hidden="true" />
          {state.cloneSource
            ? "已锁定高频纹理源点 · 直接涂抹移植毛孔，按住 Alt + 点击可重取源点"
            : "请先在干净皮肤区域按住 Alt + 点击（或直接单击）拾取高频纹理源点"}
        </p>
      )}
      {state.active && state.tool === "low_sample_paint" && (
        <p className="person-hint freq-sep-tip" role="status">
          <Pipette size={12} aria-hidden="true" />
          {state.lowSamplePoint
            ? "已锁定健康肤色低频采样点 · 柔涂红斑/暗沉，Alt + 点击可重新吸色"
            : "Alt + 点击吸取健康肤色低频色值，或直接下笔自动取起笔处低频均值"}
        </p>
      )}

      {/* ── 画笔光学滑块 ── */}
      <div className="slider-stack">
        <OpticalSlider
          label="画笔半径 ([ / ])"
          min={0.004}
          max={highActive ? 0.25 : 0.30}
          step={0.002}
          suffix="%"
          defaultValue={highActive ? 0.018 : 0.042}
          value={Math.min(highActive ? 0.25 : 0.30, state.radius)}
          disabled={!previewReady}
          hint="相对画面边长的双频画笔半径比例"
          onChange={(val) => onState({ radius: val })}
        />
        <OpticalSlider
          label="边缘羽化"
          min={0}
          max={1}
          step={0.05}
          defaultValue={highActive ? 0.45 : 0.72}
          value={state.feather}
          disabled={!previewReady}
          onChange={(val) => onState({ feather: val })}
        />
        <OpticalSlider
          label="笔触流量"
          min={0.05}
          max={1}
          step={0.02}
          defaultValue={highActive ? 0.88 : 0.48}
          value={state.flow}
          disabled={!previewReady}
          onChange={(val) => onState({ flow: val })}
        />
        <OpticalSlider
          label="数位板压感灵敏度"
          min={0}
          max={1}
          step={0.05}
          defaultValue={0.85}
          scale={100}
          suffix="%"
          value={state.pressureSensitivity ?? 0.85}
          disabled={!previewReady}
          hint="Wacom/手写笔动态压感控制低频柔笔与高频图章流量；鼠标自动平稳恒定"
          onChange={(val) => onState({ pressureSensitivity: val })}
        />
      </div>

      {(lowCount >= 128 || highCount >= 128) && (
        <p className="person-hint" role="status">单层笔触已达 128 笔上限，撤销或清空后可继续绘制。</p>
      )}

      {/* ── 独立撤销与轨迹开关 ── */}
      <div className="local-layer-actions liquify-actions freq-sep-actions">
        <button
          type="button"
          className="link-btn icon-link"
          onClick={() => onState({ showOverlay: !state.showOverlay })}
        >
          {state.showOverlay ? <Eye size={12} aria-hidden="true" /> : <EyeOff size={12} aria-hidden="true" />}
          {state.showOverlay ? "隐藏轨迹" : "显示轨迹"}
        </button>
        <button
          type="button"
          className="link-btn icon-link"
          disabled={!lowCount}
          onClick={onUndoLow}
          title="撤销最后一笔低频光影笔触"
        >
          <Undo2 size={12} aria-hidden="true" /> 撤低频
        </button>
        <button
          type="button"
          className="link-btn icon-link"
          disabled={!highCount}
          onClick={onUndoHigh}
          title="撤销最后一笔高频纹理笔触"
        >
          <Undo2 size={12} aria-hidden="true" /> 撤高频
        </button>
        <button
          type="button"
          className="link-btn local-delete"
          disabled={!totalCount}
          onClick={onClearAll}
        >
          <Trash2 size={12} aria-hidden="true" /> 清空全部
        </button>
      </div>
    </div>
  );
}
