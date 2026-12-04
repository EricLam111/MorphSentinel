import { useEffect, useState } from "react";
import { AlertTriangle, CheckCircle2, Cpu, EyeOff, Lock, RotateCw, ShieldAlert, Upload } from "lucide-react";
import { AnalyzeBundle, PresetItem, ProcessContext, api, fmt } from "../api";
import VoxelScene, { FieldMode } from "./VoxelScene";

const MATERIALS: ProcessContext["material"][] = ["PLA", "PETG", "ABS", "ASA"];

export default function PreprintTab({
  bundle,
  setBundle,
  onBindProfile,
}: {
  bundle: AnalyzeBundle | null;
  setBundle: (b: AnalyzeBundle) => void;
  onBindProfile: (b: AnalyzeBundle) => void;
}) {
  const [presets, setPresets] = useState<PresetItem[]>([]);
  const [surrogateInfo, setSurrogateInfo] = useState<{ loaded: boolean; checkpoint: string | null; device: string }>({
    loaded: false,
    checkpoint: null,
    device: "cpu",
  });
  const [presetId, setPresetId] = useState("abs_warp_box");
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [ctx, setCtx] = useState<ProcessContext>({
    material: "ABS",
    layer_height_mm: 0.2,
    brim_enabled: false,
    brim_width_mm: 5.0,
    supports_enabled: false,
  });
  const [rotationDeg, setRotationDeg] = useState(0);
  const [forceFea, setForceFea] = useState(false);
  const [fieldMode, setFieldMode] = useState<FieldMode>("peel");
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const [savedToast, setSavedToast] = useState("");

  useEffect(() => {
    api
      .presets()
      .then((r) => {
        setPresets(r.presets);
        setSurrogateInfo(r.surrogate);
        const def = r.presets.find((x) => x.id === "abs_warp_box") ?? r.presets[0];
        if (def && !bundle) {
          const initialCtx: ProcessContext = {
            material: (def.context.material as ProcessContext["material"]) ?? "ABS",
            layer_height_mm: def.context.layer_height_mm ?? 0.2,
            brim_enabled: Boolean(def.context.brim_enabled),
            brim_width_mm: def.context.brim_width_mm ?? 5.0,
            supports_enabled: Boolean(def.context.supports_enabled),
          };
          setCtx(initialCtx);
          runAnalyze(def.id, null, initialCtx, 0, false);
        }
      })
      .catch((e) => setError(String(e)));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  async function runAnalyze(
    pid: string,
    file: File | null,
    nextCtx: ProcessContext,
    rot: number,
    force: boolean
  ) {
    setLoading(true);
    setError("");
    setSavedToast("");
    try {
      const payload = {
        preset_id: pid,
        process_context: nextCtx,
        rotation_deg: rot,
        force_fea: force,
      };
      const res = file ? await api.analyzeUpload(file, payload) : await api.analyzeJson(payload);
      setBundle(res);
      if (file) {
        setCtx(res.profile.process_context);
      }
    } catch (e) {
      setError(String(e));
    } finally {
      setLoading(false);
    }
  }

  function selectPreset(id: string) {
    setPresetId(id);
    setUploadFile(null);
    const p = presets.find((x) => x.id === id);
    const nextCtx: ProcessContext = {
      material: (p?.context.material as ProcessContext["material"]) ?? "PLA",
      layer_height_mm: p?.context.layer_height_mm ?? 0.2,
      brim_enabled: Boolean(p?.context.brim_enabled),
      brim_width_mm: p?.context.brim_width_mm ?? 5.0,
      supports_enabled: Boolean(p?.context.supports_enabled),
    };
    setCtx(nextCtx);
    setRotationDeg(0);
    runAnalyze(id, null, nextCtx, 0, forceFea);
  }

  function handleFile(f: File | null) {
    if (!f) return;
    setUploadFile(f);
    setRotationDeg(0);
    runAnalyze(presetId, f, ctx, 0, forceFea);
  }

  async function lockAndBind() {
    if (!bundle) return;
    setSaving(true);
    setError("");
    try {
      await api.saveProfile(bundle.profile.id);
      setSavedToast(`档案 ${bundle.profile.id} 已锁定并绑定至印中哨兵`);
      onBindProfile(bundle);
    } catch (e) {
      setError(String(e));
    } finally {
      setSaving(false);
    }
  }

  const prof = bundle?.profile;
  const dec = bundle?.decision;
  const occludedIds = prof ? Object.entries(prof.occluded).filter(([, v]) => v).map(([k]) => k) : [];
  const recRot = prof?.recommended_rotation_deg;

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
      {/* Left column: Model & Process Context */}
      <div className="lg:col-span-3 panel p-4 flex flex-col gap-4">
        <div>
          <h2 className="text-base font-semibold text-[#E6EDF5]">待印模型与工艺上下文</h2>
          <p className="text-xs text-[#8B98A9] mt-0.5">
            体素预算 1,500–3,500 · 支撑不计入底面抗热剥离约束
          </p>
        </div>

        <div>
          <label className="block text-xs text-[#8B98A9] mb-1">内置典型 / OOD 测试预设</label>
          <select
            className="input-ctl w-full"
            value={uploadFile ? "__upload__" : presetId}
            onChange={(e) => {
              if (e.target.value !== "__upload__") selectPreset(e.target.value);
            }}
          >
            {presets.map((p) => (
              <option key={p.id} value={p.id}>
                {p.label}
              </option>
            ))}
            {uploadFile && <option value="__upload__">上传文件：{uploadFile.name}</option>}
          </select>
        </div>

        <div>
          <label className="block text-xs text-[#8B98A9] mb-1">上传自定义三维模型 (.stl / .3mf)</label>
          <label className="flex items-center justify-center gap-2 px-3 py-2 rounded border border-dashed border-[#364354] hover:border-[#0EA5E9] bg-[#12161B] cursor-pointer text-xs text-[#C7D2E0]">
            <Upload className="w-3.5 h-3.5 text-[#0EA5E9]" />
            <span>{uploadFile ? uploadFile.name : "选择 .stl 或 .3mf 文件"}</span>
            <input
              type="file"
              accept=".stl,.3mf"
              className="hidden"
              onChange={(e) => handleFile(e.target.files?.[0] ?? null)}
            />
          </label>
        </div>

        <div className="border-t border-[#2A3340] pt-3 space-y-3">
          <div className="grid grid-cols-2 gap-2">
            <div>
              <label className="block text-xs text-[#8B98A9] mb-1">耗材种类</label>
              <select
                className="input-ctl w-full"
                value={ctx.material}
                onChange={(e) => {
                  const next = { ...ctx, material: e.target.value as ProcessContext["material"] };
                  setCtx(next);
                  runAnalyze(presetId, uploadFile, next, rotationDeg, forceFea);
                }}
              >
                {MATERIALS.map((m) => (
                  <option key={m} value={m}>
                    {m}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label className="block text-xs text-[#8B98A9] mb-1">切片层高 (mm)</label>
              <select
                className="input-ctl w-full num"
                value={ctx.layer_height_mm}
                onChange={(e) => {
                  const next = { ...ctx, layer_height_mm: Number(e.target.value) };
                  setCtx(next);
                  runAnalyze(presetId, uploadFile, next, rotationDeg, forceFea);
                }}
              >
                {[0.12, 0.16, 0.2, 0.28].map((v) => (
                  <option key={v} value={v}>
                    {v.toFixed(2)} mm
                  </option>
                ))}
              </select>
            </div>
          </div>

          <label className="flex items-center justify-between text-xs py-1 cursor-pointer">
            <span>启用热床附着裙边 (Brim {ctx.brim_width_mm}mm)</span>
            <input
              type="checkbox"
              checked={ctx.brim_enabled}
              onChange={(e) => {
                const next = { ...ctx, brim_enabled: e.target.checked };
                setCtx(next);
                runAnalyze(presetId, uploadFile, next, rotationDeg, forceFea);
              }}
              className="accent-[#0EA5E9] w-4 h-4"
            />
          </label>

          <label className="flex items-center justify-between text-xs py-1 cursor-pointer">
            <span>启用切片支撑 (Supports)</span>
            <input
              type="checkbox"
              checked={ctx.supports_enabled}
              onChange={(e) => {
                const next = { ...ctx, supports_enabled: e.target.checked };
                setCtx(next);
                runAnalyze(presetId, uploadFile, next, rotationDeg, forceFea);
              }}
              className="accent-[#0EA5E9] w-4 h-4"
            />
          </label>

          <div>
            <div className="flex justify-between text-xs mb-1">
              <span className="text-[#8B98A9]">绕 Z 轴摆放朝向</span>
              <span className="num text-[#E6EDF5]">{rotationDeg}°</span>
            </div>
            <input
              type="range"
              min={0}
              max={345}
              step={15}
              value={rotationDeg}
              onChange={(e) => setRotationDeg(Number(e.target.value))}
              onMouseUp={() => runAnalyze(presetId, uploadFile, ctx, rotationDeg, forceFea)}
              onTouchEnd={() => runAnalyze(presetId, uploadFile, ctx, rotationDeg, forceFea)}
              className="w-full accent-[#0EA5E9]"
            />
          </div>

          <label className="flex items-center justify-between text-xs py-1 cursor-pointer border-t border-[#2A3340] pt-2">
            <span className="text-[#8B98A9]">强制调用精确体素 FEA 求解</span>
            <input
              type="checkbox"
              checked={forceFea}
              onChange={(e) => {
                setForceFea(e.target.checked);
                runAnalyze(presetId, uploadFile, ctx, rotationDeg, e.target.checked);
              }}
              className="accent-[#F59E0B] w-4 h-4"
            />
          </label>
        </div>

        <div className="mt-auto pt-2 border-t border-[#2A3340] text-[11px] text-[#8B98A9] flex items-center gap-1.5">
          <Cpu className="w-3.5 h-3.5 text-[#0EA5E9]" />
          {surrogateInfo.loaded ? (
            <span>
              已加载 5-GNN 集成 (<span className="num text-[#E6EDF5]">{surrogateInfo.checkpoint}</span> ·{" "}
              {surrogateInfo.device})
            </span>
          ) : (
            <span>未检测到 GNN 权重，当前使用直接体素 FEA 模式</span>
          )}
        </div>
      </div>

      {/* Center column: 3D Voxel Chamber & Occlusion Advisor */}
      <div className="lg:col-span-6 panel p-4 flex flex-col gap-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-1.5">
            {(
              [
                ["peel", "热剥离场 (翘边)"],
                ["cant", "悬臂挠度场 (移位/脱落)"],
                ["overhang", "无支撑悬垂 (炒面)"],
              ] as const
            ).map(([k, label]) => (
              <button
                key={k}
                onClick={() => setFieldMode(k)}
                className={`px-2.5 py-1 rounded text-xs border transition-colors cursor-pointer ${
                  fieldMode === k
                    ? "bg-[#0EA5E9]/20 border-[#0EA5E9] text-[#E0F2FE]"
                    : "bg-[#12161B] border-[#2A3340] text-[#8B98A9] hover:text-[#E6EDF5]"
                }`}
              >
                {label}
              </button>
            ))}
          </div>
          {bundle && (
            <div className="text-xs text-[#8B98A9] num">
              体素 {bundle.voxels.model_voxels} · 步长 {bundle.voxels.pitch_mm}mm · 总层数 {prof?.total_layers}
            </div>
          )}
        </div>

        {error && (
          <div className="px-3 py-2 rounded bg-[#4C0519]/60 border border-[#F43F5E] text-xs text-[#FECDD3]">
            {error}
          </div>
        )}

        {occludedIds.length > 0 && (
          <div className="px-3 py-2.5 rounded bg-[#4C0519]/75 border border-[#F43F5E] flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-xs text-[#FFE4E6]">
              <EyeOff className="w-4 h-4 text-[#F43F5E] shrink-0" />
              <span>
                检测到高危点处于单目相机<strong>视觉盲区 (Occlusion Zone)</strong>：
                <span className="num ml-1">{occludedIds.join(", ")}</span>
              </span>
            </div>
            {recRot !== null && recRot !== undefined && recRot !== rotationDeg && (
              <button
                onClick={() => {
                  setRotationDeg(recRot);
                  runAnalyze(presetId, uploadFile, ctx, recRot, forceFea);
                }}
                className="flex items-center gap-1.5 px-2.5 py-1 rounded bg-[#F43F5E] hover:bg-[#E11D48] text-white text-xs font-medium cursor-pointer"
              >
                <RotateCw className="w-3.5 h-3.5" />
                旋转至最佳观测朝向 ({recRot}°)
              </button>
            )}
          </div>
        )}

        <div className="relative">
          <VoxelScene
            voxels={bundle?.voxels ?? null}
            hotspots={prof?.hotspots ?? []}
            occluded={prof?.occluded ?? {}}
            mode={fieldMode}
            cameraInfo={bundle?.camera}
          />
          {loading && (
            <div className="absolute top-3 right-3 px-2.5 py-1 rounded bg-[#12161B]/90 border border-[#0EA5E9] text-xs text-[#38BDF8] num">
              正在计算三维成型物理场…
            </div>
          )}
        </div>

        <div className="flex items-center justify-between text-[11px] text-[#8B98A9]">
          <div className="flex items-center gap-3">
            <span className="inline-flex items-center gap-1">
              <span className="w-2.5 h-2.5 rounded-xs bg-[#26466D] inline-block" /> 安全 (&lt;0.5)
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="w-2.5 h-2.5 rounded-xs bg-[#F59E0B] inline-block" /> 关注/临界 (0.7–1.0)
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="w-2.5 h-2.5 rounded-xs bg-[#F43F5E] inline-block" /> 高危失效点 (≥1.0 / 悬垂)
            </span>
          </div>
          <span>左键旋转 · 右键平移 · 滚轮缩放</span>
        </div>
      </div>

      {/* Right column: Conformal Gate & Hotspot Export */}
      <div className="lg:col-span-3 panel p-4 flex flex-col gap-3">
        <div className="flex items-center justify-between">
          <h2 className="text-base font-semibold">共形不确定性门控</h2>
          {bundle && (
            <span
              className={`px-2 py-0.5 rounded text-[11px] font-medium num ${
                bundle.source === "fea"
                  ? "bg-[#F59E0B]/20 border border-[#F59E0B]/60 text-[#FDE68A]"
                  : "bg-[#10B981]/20 border border-[#10B981]/60 text-[#A7F3D0]"
              }`}
            >
              {bundle.source === "fea" ? "已升级精确 FEA" : "GNN 快速放行"}
            </span>
          )}
        </div>

        {bundle && (
          <div className="grid grid-cols-2 gap-2 text-xs">
            <div className="p-2 rounded bg-[#12161B] border border-[#26303D]">
              <div className="text-[#8B98A9]">5-GNN 推理耗时</div>
              <div className="text-base font-semibold num mt-0.5 text-[#38BDF8]">
                {bundle.timings.gnn_ms !== null ? `${fmt(bundle.timings.gnn_ms, 1)} ms` : "未启用"}
              </div>
            </div>
            <div className="p-2 rounded bg-[#12161B] border border-[#26303D]">
              <div className="text-[#8B98A9]">体素 FEA 求解</div>
              <div className="text-base font-semibold num mt-0.5 text-[#F59E0B]">
                {bundle.timings.fea_ms !== null ? `${fmt(bundle.timings.fea_ms, 0)} ms` : "已跳过"}
              </div>
            </div>
          </div>
        )}

        {dec ? (
          <div className="space-y-2.5 p-2.5 rounded bg-[#12161B] border border-[#26303D] text-xs">
            <BoundBar label="热剥离共形上界 (Peel Upper)" point={dec.point_peel} upper={dec.upper_peel} />
            <BoundBar label="悬臂倾覆共形上界 (Cant Upper)" point={dec.point_cant} upper={dec.upper_cant} />
            <div className="pt-1 border-t border-[#26303D] flex items-center justify-between text-[11px]">
              <span className="text-[#8B98A9]">未校准单模型判定：</span>
              <span className="num text-[#C7D2E0]">
                {dec.uncalibrated_verdict === "unsafe" ? "高危 (Unsafe)" : "安全 (Safe)"}
              </span>
            </div>
            {dec.reasons.length > 0 && (
              <div className="text-[11px] text-[#FDE68A] flex items-start gap-1.5">
                <ShieldAlert className="w-3.5 h-3.5 text-[#F59E0B] shrink-0 mt-0.5" />
                <span>触发 Solver Escalation：{dec.reasons.join(", ")}</span>
              </div>
            )}
          </div>
        ) : (
          bundle && (
            <div className="p-2.5 rounded bg-[#12161B] border border-[#26303D] text-xs space-y-1">
              <div className="flex justify-between">
                <span className="text-[#8B98A9]">峰值热剥离指数：</span>
                <span className="num font-medium">{fmt(bundle.peaks.peel, 2)}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-[#8B98A9]">峰值悬臂挠度指数：</span>
                <span className="num font-medium">{fmt(bundle.peaks.cant, 2)}</span>
              </div>
            </div>
          )
        )}

        <div className="border-t border-[#2A3340] pt-2 flex-1 flex flex-col min-h-0">
          <div className="flex items-center justify-between mb-1.5">
            <span className="text-xs font-semibold text-[#C7D2E0]">识别到的高危失效点 (Hotspots)</span>
            <span className="text-xs num text-[#8B98A9]">{prof?.hotspots.length ?? 0} 处</span>
          </div>

          <div className="space-y-1.5 overflow-y-auto max-h-[185px] pr-1">
            {prof && prof.hotspots.length === 0 && (
              <div className="p-3 rounded bg-[#12161B] border border-[#26303D] text-xs text-[#A7F3D0] flex items-center gap-2">
                <CheckCircle2 className="w-4 h-4 text-[#10B981] shrink-0" />
                <span>印前几何与工艺评估安全，无显著热剥离/倾覆/悬垂热点。</span>
              </div>
            )}
            {prof?.hotspots.map((h) => {
              const isOcc = prof.occluded[h.id];
              return (
                <div
                  key={h.id}
                  className={`p-2 rounded border text-xs ${
                    isOcc ? "bg-[#4C0519]/40 border-[#F43F5E]/70" : "bg-[#12161B] border-[#26303D]"
                  }`}
                >
                  <div className="flex items-center justify-between font-medium">
                    <span className="num text-[#E6EDF5]">
                      {h.id} → {h.anomaly_class}
                    </span>
                    <span className="num text-[#F59E0B]">先验 {fmt(h.prior_strength, 2)}</span>
                  </div>
                  <div className="text-[11px] text-[#8B98A9] mt-0.5 flex justify-between num">
                    <span>
                      高危层 L{h.layer_start}–L{h.layer_end}
                    </span>
                    <span>{isOcc ? "相机遮挡!" : `可见 ${(((bundle?.visible_fraction[h.id]) ?? 0) * 100).toFixed(0)}%`}</span>
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {savedToast && (
          <div className="px-2.5 py-1.5 rounded bg-[#064E3B]/70 border border-[#10B981] text-xs text-[#A7F3D0]">
            {savedToast}
          </div>
        )}

        <button
          disabled={!bundle || saving}
          onClick={lockAndBind}
          className="w-full py-2.5 px-3 rounded bg-[#0EA5E9] hover:bg-[#0284C7] disabled:opacity-50 text-white text-xs font-semibold flex items-center justify-center gap-1.5 cursor-pointer"
        >
          <Lock className="w-3.5 h-3.5" />
          锁定印前风险档案并进入印中哨兵
        </button>

        {occludedIds.length > 0 && (
          <div className="text-[11px] text-[#FDE68A] flex items-center gap-1">
            <AlertTriangle className="w-3.5 h-3.5 text-[#F59E0B] shrink-0" />
            <span>建议先旋转消除盲区后再锁定档案</span>
          </div>
        )}
      </div>
    </div>
  );
}

function BoundBar({ label, point, upper }: { label: string; point: number; upper: number }) {
  const maxScale = 1.6;
  const pPct = Math.min(100, (point / maxScale) * 100);
  const uPct = Math.min(100, (upper / maxScale) * 100);
  const thrPct = (1.0 / maxScale) * 100;
  return (
    <div>
      <div className="flex justify-between text-[11px] mb-1">
        <span className="text-[#8B98A9]">{label}</span>
        <span className="num">
          点估计 {fmt(point, 2)} / 上界{" "}
          <b className={upper >= 1.0 ? "text-[#F43F5E]" : "text-[#38BDF8]"}>{fmt(upper, 2)}</b>
        </span>
      </div>
      <div className="h-2.5 bg-[#1B2129] rounded overflow-hidden relative border border-[#2E3846]">
        <div
          className="absolute top-0 bottom-0 bg-[#F59E0B]/45"
          style={{ left: `${pPct}%`, width: `${Math.max(0, uPct - pPct)}%` }}
        />
        <div className="h-full bg-[#0EA5E9]" style={{ width: `${pPct}%` }} />
        <div className="absolute top-0 bottom-0 w-[2px] bg-[#F43F5E]" style={{ left: `${thrPct}%` }} title="风险阈值 1.0" />
      </div>
    </div>
  );
}
