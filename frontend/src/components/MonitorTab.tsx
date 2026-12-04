import { useEffect, useRef, useState } from "react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Crosshair, PauseCircle, Play, Settings as SettingsIcon, Square, Video } from "lucide-react";
import {
  AlertEv,
  AnalyzeBundle,
  CalibrationData,
  Diagnosis,
  Labels,
  PrintRiskProfile,
  SessionSummary,
  Settings,
  Timeline,
  VoxelPayload,
  api,
  wsUrl,
} from "../api";
import VoxelScene from "./VoxelScene";

type Ev = Record<string, any>;
type SubView = "live" | "replay" | "calibrate" | "settings";

const CLASS_COLORS: Record<string, string> = {
  warping: "#F59E0B",
  part_shift: "#A78BFA",
  spaghetti: "#F43F5E",
  detachment: "#FB7185",
  stringing: "#38BDF8",
};

const LEVEL_BADGE: Record<string, { text: string; cls: string }> = {
  normal: { text: "Normal 正常", cls: "bg-[#10B981]/20 border-[#10B981]/60 text-[#A7F3D0]" },
  watch: { text: "Watch 关注", cls: "bg-[#0EA5E9]/20 border-[#0EA5E9]/60 text-[#BAE6FD]" },
  warning: { text: "Warning 警告", cls: "bg-[#F59E0B]/20 border-[#F59E0B]/60 text-[#FDE68A]" },
  danger: { text: "Danger 危险", cls: "bg-[#F43F5E]/25 border-[#F43F5E] text-[#FECDD3]" },
};

export default function MonitorTab({ boundBundle }: { boundBundle: AnalyzeBundle | null }) {
  const [sub, setSub] = useState<SubView>("live");
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [srcType, setSrcType] = useState("session");
  const [sessionId, setSessionId] = useState("");
  const [usbIndex, setUsbIndex] = useState(0);
  const [speed, setSpeed] = useState(6);
  const [printerType, setPrinterType] = useState("mock");
  const [level, setLevel] = useState("confirm");
  const [ablation, setAblation] = useState("full");
  const [useBoundProfile, setUseBoundProfile] = useState(false);

  const [running, setRunning] = useState(false);
  const [error, setError] = useState("");
  const [liveState, setLiveState] = useState<Ev | null>(null);
  const [series, setSeries] = useState<Ev[]>([]);
  const [events, setEvents] = useState<Ev[]>([]);
  const [pending, setPending] = useState<Ev[]>([]);
  const [liveSid, setLiveSid] = useState("");
  const [alertsInfo, setAlertsInfo] = useState<Record<string, Diagnosis | null>>({});
  const [activeProfile, setActiveProfile] = useState<PrintRiskProfile | null>(boundBundle?.profile ?? null);
  const [activeVoxels, setActiveVoxels] = useState<VoxelPayload | null>(boundBundle?.voxels ?? null);
  const wsRef = useRef<WebSocket | null>(null);

  useEffect(() => {
    api
      .sessions()
      .then((list) => {
        setSessions(list);
        const preferred = list.find((s) => s.id === "pair_03") ?? list[0];
        if (preferred) setSessionId(preferred.id);
      })
      .catch((e) => setError(String(e)));
  }, []);

  useEffect(() => {
    if (boundBundle) {
      setActiveProfile(boundBundle.profile);
      setActiveVoxels(boundBundle.voxels);
    }
  }, [boundBundle]);

  // When user picks a replay session (and isn't overriding with boundBundle), preview that session's profile + 3D voxels
  useEffect(() => {
    if (srcType === "session" && sessionId && !useBoundProfile) {
      api
        .sessionProfile(sessionId)
        .then((r) => {
          if (r.profile) setActiveProfile(r.profile);
          if (r.voxels) setActiveVoxels(r.voxels);
        })
        .catch(() => {});
    }
  }, [srcType, sessionId, useBoundProfile]);

  useEffect(() => {
    const ws = new WebSocket(wsUrl());
    wsRef.current = ws;
    ws.onmessage = (m) => {
      const d: Ev = JSON.parse(m.data);
      if (d.type === "state") {
        setLiveState(d);
        const maxPrior = d.prior ? Math.max(0, ...Object.values(d.prior as Record<string, number>)) : 0;
        setSeries((s) => [
          ...s.slice(-260),
          { ts: Number(d.ts.toFixed(1)), ...d.per_class, risk: d.risk, prior: maxPrior },
        ]);
      } else if (d.type === "event") {
        const ev = d.event as Ev;
        setEvents((e) => [ev, ...e].slice(0, 100));
        if (ev.type === "pending_confirmation") setPending((p) => [...p, ev]);
        if (["paused_after_confirmation", "dismissed", "confirm_failed"].includes(ev.type)) {
          setPending((p) => p.filter((x) => x.intervention_id !== ev.intervention_id));
        }
        if (ev.type === "diagnosis") {
          setAlertsInfo((a) => ({ ...a, [ev.alert_id]: ev.diagnosis }));
        }
      } else if (d.type === "stopped") {
        setRunning(false);
      }
    };
    return () => ws.close();
  }, []);

  async function start() {
    setError("");
    setSeries([]);
    setEvents([]);
    setPending([]);
    setAlertsInfo({});
    setLiveState(null);
    const source =
      srcType === "session"
        ? { type: "session", session_id: sessionId }
        : srcType === "usb"
          ? { type: "usb", index: usbIndex }
          : { type: srcType };
    try {
      const pid = useBoundProfile && boundBundle ? boundBundle.profile.id : null;
      const r = await api.startMonitor({
        source,
        printer: { type: printerType },
        level,
        speed,
        ablation,
        risk_profile_id: pid,
      });
      setLiveSid(r.session_id);
      if (r.recording_only) {
        setError("当前处于纯录制模式：未配置 YOLO 检测权重，仅保存视频帧与遥测流。");
      }
      setRunning(true);
    } catch (e) {
      setError(String(e));
    }
  }

  async function stop() {
    try {
      await api.stopMonitor();
    } catch (e) {
      setError(String(e));
    }
  }

  async function act(id: string, action: "confirm" | "dismiss") {
    try {
      await api.intervene(id, action);
    } catch (e) {
      setError(String(e));
    }
  }

  const alerts = events.filter((e) => ["alert", "failure_alarm", "quality_alert"].includes(e.type)) as AlertEv[];
  const lvl = liveState?.level ?? "normal";
  const badge = LEVEL_BADGE[lvl] ?? LEVEL_BADGE.normal;
  const curLayer: number | undefined = liveState?.telemetry?.layer_num ?? undefined;

  return (
    <div className="space-y-4">
      {/* Sub-navigation + Pause-only safety notice */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-1.5">
          {(
            [
              ["live", "实时 / 配对回放哨兵", Video],
              ["replay", "会话帧回放与标注", Play],
              ["calibrate", "热床四角透视标定", Crosshair],
              ["settings", "打印机与诊断设置", SettingsIcon],
            ] as const
          ).map(([k, label, Icon]) => (
            <button
              key={k}
              onClick={() => setSub(k)}
              className={`flex items-center gap-1.5 px-3 py-1.5 rounded text-xs border cursor-pointer ${
                sub === k
                  ? "bg-[#0EA5E9]/20 border-[#0EA5E9] text-[#E0F2FE] font-medium"
                  : "bg-[#1B2129] border-[#2A3340] text-[#8B98A9] hover:text-[#E6EDF5]"
              }`}
            >
              <Icon className="w-3.5 h-3.5" />
              {label}
            </button>
          ))}
        </div>
        <div className="text-xs text-[#8B98A9] px-2.5 py-1 rounded bg-[#1B2129] border border-[#2A3340]">
          安全红线：系统仅具备 <strong className="text-[#E6EDF5]">暂停 (Pause)</strong> 权限，无停止/取消指令；无持续视觉证据绝不盲触发报警
        </div>
      </div>

      {error && (
        <div className="px-3 py-2 rounded bg-[#4C0519]/60 border border-[#F43F5E] text-xs text-[#FECDD3]">{error}</div>
      )}

      {sub === "live" && (
        <div className="space-y-4">
          {/* Controls bar */}
          <div className="panel p-3.5 flex flex-wrap items-end gap-3">
            <div>
              <label className="block text-xs text-[#8B98A9] mb-1">视频帧来源</label>
              <select className="input-ctl" value={srcType} onChange={(e) => setSrcType(e.target.value)}>
                <option value="session">回放录制会话 (Paired / Synthetic)</option>
                <option value="usb">外置侧视 USB 相机</option>
                <option value="bambu_rtsps">拓竹 X1 RTSPS 相机 (实验性)</option>
                <option value="bambu_jpeg">拓竹 P1/A1 JPEG 相机 (实验性)</option>
              </select>
            </div>

            {srcType === "session" && (
              <>
                <div>
                  <label className="block text-xs text-[#8B98A9] mb-1">选择会话</label>
                  <select className="input-ctl num" value={sessionId} onChange={(e) => setSessionId(e.target.value)}>
                    {sessions.map((s) => (
                      <option key={s.id} value={s.id}>
                        {s.id} {s.scenario ? `· ${s.scenario}` : s.synthetic ? "· SYNTHETIC" : ""}
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className="block text-xs text-[#8B98A9] mb-1">倍速 ×</label>
                  <input
                    type="number"
                    min={1}
                    max={500}
                    value={speed}
                    onChange={(e) => setSpeed(Number(e.target.value))}
                    className="input-ctl w-20 num"
                  />
                </div>
              </>
            )}

            {srcType === "usb" && (
              <div>
                <label className="block text-xs text-[#8B98A9] mb-1">相机序号</label>
                <input
                  type="number"
                  value={usbIndex}
                  onChange={(e) => setUsbIndex(Number(e.target.value))}
                  className="input-ctl w-20 num"
                />
              </div>
            )}

            <div>
              <label className="block text-xs text-[#8B98A9] mb-1">消融模式 (Ablation)</label>
              <select className="input-ctl" value={ablation} onChange={(e) => setAblation(e.target.value)}>
                <option value="full">full · 融合印前时空先验</option>
                <option value="vision_telemetry">vision_telemetry · 仅视觉+遥测</option>
                <option value="vision_only">vision_only · 纯多帧视觉</option>
                <option value="single_frame">single_frame · 单帧无持续确认</option>
              </select>
            </div>

            <div>
              <label className="block text-xs text-[#8B98A9] mb-1">打印机连接</label>
              <select className="input-ctl" value={printerType} onChange={(e) => setPrinterType(e.target.value)}>
                <option value="mock">Mock 虚拟遥测与暂停</option>
                <option value="none">无打印机</option>
                <option value="bambu">Bambu LAN MQTT (仅暂停)</option>
              </select>
            </div>

            <div>
              <label className="block text-xs text-[#8B98A9] mb-1">干预级别</label>
              <select className="input-ctl" value={level} onChange={(e) => setLevel(e.target.value)}>
                <option value="shadow">Shadow 影子记录</option>
                <option value="confirm">Confirm 人工确认暂停</option>
                <option value="auto_pause">Auto-Pause 自动暂停 (需真机门控)</option>
              </select>
            </div>

            {boundBundle && (
              <label className="flex items-center gap-1.5 text-xs pb-1.5 cursor-pointer">
                <input
                  type="checkbox"
                  checked={useBoundProfile}
                  onChange={(e) => setUseBoundProfile(e.target.checked)}
                  className="accent-[#0EA5E9]"
                />
                <span>强制使用印前刚锁定的档案 ({boundBundle.profile.id})</span>
              </label>
            )}

            <div className="ml-auto">
              {!running ? (
                <button
                  onClick={start}
                  className="flex items-center gap-1.5 px-4 py-2 rounded bg-[#0EA5E9] hover:bg-[#0284C7] text-white text-xs font-semibold cursor-pointer"
                >
                  <Play className="w-3.5 h-3.5" />
                  启动监控
                </button>
              ) : (
                <button
                  onClick={stop}
                  className="flex items-center gap-1.5 px-4 py-2 rounded bg-[#F43F5E] hover:bg-[#E11D48] text-white text-xs font-semibold cursor-pointer"
                >
                  <Square className="w-3.5 h-3.5" />
                  结束监控
                </button>
              )}
            </div>
          </div>

          {/* Pending Human-in-the-Loop Confirm Pause Banner */}
          {pending.map((p) => (
            <div
              key={String(p.intervention_id)}
              className="p-3.5 rounded bg-[#4C0519]/85 border border-[#F43F5E] flex flex-wrap items-center justify-between gap-3"
            >
              <div className="text-sm">
                <strong className="text-[#FFE4E6]">请求人工确认暂停打印机：</strong>
                <span className="ml-2 num text-[#FECDD3]">
                  检测到持续 {String(p.cls)} 异常 (t={Number(p.ts).toFixed(1)}s)
                </span>
                {p.fallback_reason && <span className="ml-2 text-xs text-[#FDA4AF]">· {String(p.fallback_reason)}</span>}
              </div>
              <div className="flex items-center gap-2">
                <button
                  onClick={() => act(String(p.intervention_id), "confirm")}
                  className="flex items-center gap-1.5 px-3 py-1.5 rounded bg-[#F43F5E] hover:bg-[#E11D48] text-white text-xs font-semibold cursor-pointer"
                >
                  <PauseCircle className="w-4 h-4" />
                  确认暂停打印 (Pause)
                </button>
                <button
                  onClick={() => act(String(p.intervention_id), "dismiss")}
                  className="px-3 py-1.5 rounded bg-[#1B2129] border border-[#364354] text-xs text-[#C7D2E0] cursor-pointer"
                >
                  忽略继续
                </button>
              </div>
            </div>
          ))}

          {/* Dual Linked Viewport: Left 2D Camera + ROI Overlay | Right 3D Layer Slice + Risk Chart */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
            <div className="lg:col-span-6 panel p-4 flex flex-col gap-3">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <span className={`px-2.5 py-0.5 rounded border text-xs font-medium ${badge.cls}`}>{badge.text}</span>
                  {liveState?.prior && Math.max(0, ...(Object.values(liveState.prior) as number[])) > 0 && (
                    <span className="px-2 py-0.5 rounded bg-[#0EA5E9]/20 border border-[#0EA5E9] text-[11px] text-[#BAE6FD] num">
                      时空先验激活 ×
                      {(1 + 0.4 * Math.max(0, ...(Object.values(liveState.prior) as number[]))).toFixed(2)}
                    </span>
                  )}
                </div>
                <span className="text-xs text-[#8B98A9] num">
                  {liveSid || "待启动"} {liveState ? `· t=${liveState.ts.toFixed(1)}s` : ""}
                </span>
              </div>

              {/* Camera frame with projected Hotspot ROI reticles & live detection boxes */}
              <div className="relative w-full aspect-video bg-[#0E1217] rounded border border-[#26303D] overflow-hidden flex items-center justify-center">
                {liveState?.thumb ? (
                  <>
                    <img
                      src={`data:image/jpeg;base64,${liveState.thumb}`}
                      alt="camera"
                      className="w-full h-full object-fill"
                    />
                    {/* Projected 2D Hotspot ROIs */}
                    {activeProfile?.hotspots.map((h) => {
                      const roi = activeProfile.rois[h.id];
                      if (!roi) return null;
                      const inWindow =
                        curLayer !== undefined && curLayer >= h.layer_start && curLayer <= h.layer_end;
                      const isOcc = activeProfile.occluded[h.id];
                      return (
                        <div
                          key={h.id}
                          style={{
                            left: `${roi[0] * 100}%`,
                            top: `${roi[1] * 100}%`,
                            width: `${(roi[2] - roi[0]) * 100}%`,
                            height: `${(roi[3] - roi[1]) * 100}%`,
                          }}
                          className={`absolute border border-dashed pointer-events-none transition-opacity ${
                            isOcc
                              ? "border-[#F43F5E]/70 opacity-60"
                              : inWindow
                                ? "border-[#38BDF8] bg-[#0EA5E9]/10 opacity-100"
                                : "border-[#64748B]/60 opacity-45"
                          }`}
                        >
                          <span className="absolute -top-4 left-0 px-1 rounded bg-[#12161B]/90 text-[10px] text-[#BAE6FD] num whitespace-nowrap">
                            ROI {h.id} {inWindow ? "● 增敏中" : `(L${h.layer_start}-${h.layer_end})`}
                          </span>
                        </div>
                      );
                    })}

                    {/* Live detector bounding boxes */}
                    {(liveState.detections as any[] | undefined)?.map((d, idx) => {
                      if (!d.bbox) return null;
                      const [x1, y1, x2, y2] = d.bbox;
                      return (
                        <div
                          key={idx}
                          style={{
                            left: `${x1 * 100}%`,
                            top: `${y1 * 100}%`,
                            width: `${(x2 - x1) * 100}%`,
                            height: `${(y2 - y1) * 100}%`,
                          }}
                          className="absolute border-2 border-[#F59E0B] pointer-events-none"
                        >
                          <span className="absolute -bottom-4 left-0 px-1 bg-[#F59E0B] text-[#12161B] text-[10px] font-semibold num whitespace-nowrap">
                            {d.cls} {(d.conf * 100).toFixed(0)}%
                          </span>
                        </div>
                      );
                    })}
                  </>
                ) : (
                  <span className="text-xs text-[#8B98A9]">点击右上角「启动监控」播放视频帧与三维 ROI 投影叠加</span>
                )}
              </div>

              <div className="flex flex-wrap items-center justify-between text-xs text-[#8B98A9] num pt-1">
                <span>
                  层进度：
                  <strong className="text-[#E6EDF5] ml-1">
                    {liveState?.telemetry?.layer_num ?? "-"} / {liveState?.telemetry?.total_layer_num ?? activeProfile?.total_layers ?? "-"}
                  </strong>
                </span>
                <span>
                  热床 {liveState?.telemetry?.bed_temper?.toFixed?.(0) ?? "-"}°C · 喷嘴{" "}
                  {liveState?.telemetry?.nozzle_temper?.toFixed?.(0) ?? "-"}°C · 腔温{" "}
                  {liveState?.telemetry?.chamber_temper?.toFixed?.(0) ?? "-"}°C ·{" "}
                  {liveState?.telemetry?.filament_type ?? activeProfile?.process_context.material ?? "-"}
                </span>
              </div>
            </div>

            {/* Right pane: 3D Active-Layer Slice + Multi-Class Risk Curve */}
            <div className="lg:col-span-6 flex flex-col gap-4">
              <div className="panel p-3.5">
                <div className="flex items-center justify-between mb-2">
                  <span className="text-xs font-semibold text-[#C7D2E0]">三维模型实时打印层截面联动</span>
                  <span className="text-xs text-[#38BDF8] num">
                    {activeProfile ? `${activeProfile.model_name} (${activeProfile.id})` : "无印前档案"} · 当前层{" "}
                    {curLayer ?? 1}
                  </span>
                </div>
                <VoxelScene voxels={activeVoxels} mode="layer_slice" activeLayer={curLayer ?? 1} compact />
              </div>

              <div className="panel p-3.5 flex-1">
                <div className="flex items-center justify-between mb-1">
                  <span className="text-xs font-semibold text-[#C7D2E0]">多帧持续性风险分与时空先验曲线</span>
                  <span className="text-xs num text-[#8B98A9]">Warning 阈值 0.50</span>
                </div>
                <ResponsiveContainer width="100%" height={195}>
                  <LineChart data={series}>
                    <CartesianGrid stroke="#252E3B" strokeDasharray="3 3" />
                    <XAxis dataKey="ts" stroke="#8B98A9" fontSize={11} />
                    <YAxis domain={[0, 1]} stroke="#8B98A9" fontSize={11} />
                    <Tooltip contentStyle={{ background: "#12161B", border: "1px solid #2A3340", fontSize: 12 }} />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <ReferenceLine y={0.5} stroke="#F59E0B" strokeDasharray="4 4" />
                    <Line dataKey="risk" name="综合风险 Risk" stroke="#E6EDF5" dot={false} strokeWidth={2} isAnimationActive={false} />
                    <Line dataKey="prior" name="时空先验 Prior" stroke="#0EA5E9" dot={false} strokeDasharray="3 3" isAnimationActive={false} />
                    {Object.keys(CLASS_COLORS).map((c) => (
                      <Line key={c} dataKey={c} stroke={CLASS_COLORS[c]} dot={false} isAnimationActive={false} />
                    ))}
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          {/* Alerts, Evidence Strips & Grounded Diagnosis */}
          <div className="panel p-4 space-y-3">
            <h3 className="text-sm font-semibold">触发预警与有据诊断记录 ({alerts.length})</h3>
            {alerts.length === 0 && <p className="text-xs text-[#8B98A9]">当前尚无预警事件。</p>}
            {alerts.map((a) => {
              const diag = alertsInfo[a.id];
              const would = events.find((e) => e.type === "would_pause" && e.alert_id === a.id);
              const b = LEVEL_BADGE[a.level] ?? LEVEL_BADGE.warning;
              return (
                <div key={a.id} className="p-3 rounded bg-[#12161B] border border-[#2A3340] space-y-2.5">
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                    <div className="flex items-center gap-2">
                      <span className={`px-2 py-0.5 rounded border ${b.cls}`}>{b.text}</span>
                      <strong className="text-[#E6EDF5]">{a.kind}</strong>
                      <span className="num text-[#F59E0B]">{a.cls}</span>
                      <span className="num text-[#8B98A9]">
                        t={a.ts.toFixed(1)}s · risk={a.risk.toFixed(2)}
                      </span>
                    </div>
                    {would && <span className="text-[11px] text-[#8B98A9]">Shadow 模式：记录“此处应暂停”，未下发指令</span>}
                  </div>

                  {diag && (
                    <div className="grid grid-cols-4 gap-2">
                      {[-30, -15, 0, 5].map((o) => (
                        <figure key={o} className="m-0">
                          <img
                            src={api.alertFileUrl(liveSid, a.id, `t${o >= 0 ? "+" : "-"}${Math.abs(o)}s.jpg`)}
                            alt=""
                            className="w-full rounded border border-[#26303D]"
                            onError={(e) => ((e.target as HTMLImageElement).style.display = "none")}
                          />
                          <figcaption className="text-[10px] text-[#8B98A9] num mt-0.5 text-center">
                            {o >= 0 ? "+" : ""}
                            {o}s
                          </figcaption>
                        </figure>
                      ))}
                    </div>
                  )}

                  {diag ? <DiagnosisCard d={diag} /> : <p className="text-xs text-[#8B98A9]">正在截取报警后 +5s 证据帧并生成有据诊断…</p>}
                </div>
              );
            })}
          </div>
        </div>
      )}

      {sub === "replay" && <ReplaySubView sessions={sessions} />}
      {sub === "calibrate" && <CalibrateSubView sessions={sessions} />}
      {sub === "settings" && <SettingsSubView />}
    </div>
  );
}

function DiagnosisCard({ d }: { d: Diagnosis }) {
  if (d.abstain) {
    return (
      <div className="p-2.5 rounded bg-[#1B2129] border border-[#364354] text-xs text-[#C7D2E0]">
        <strong>Abstention 有据拒答：</strong> {d.abstain_reason}
      </div>
    );
  }
  return (
    <div className="p-2.5 rounded bg-[#1B2129] border border-[#2E3846] text-xs space-y-1">
      <div>
        <strong className="text-[#E6EDF5]">诊断结论 ({d.confidence})：</strong> {d.visual_evidence}
      </div>
      {d.physics_evidence && (
        <div className="text-[#38BDF8] num">印前物理锚定：{d.physics_evidence}</div>
      )}
      <div className="text-[#8B98A9] num">
        遥测佐证：{d.telemetry_evidence.map((t) => `${t.field}=${String(t.value)}`).join(", ")}
      </div>
      {d.checks.length > 0 && (
        <ul className="list-disc list-inside text-[#C7D2E0] pt-0.5">
          {d.checks.map((c, i) => (
            <li key={i}>{c}</li>
          ))}
        </ul>
      )}
    </div>
  );
}

function ReplaySubView({ sessions }: { sessions: SessionSummary[] }) {
  const [sid, setSid] = useState(sessions[0]?.id ?? "");
  const [frames, setFrames] = useState<{ name: string; ts: number }[]>([]);
  const [idx, setIdx] = useState(0);
  const [tlFull, setTlFull] = useState<Timeline | null>(null);
  const [tlVt, setTlVt] = useState<Timeline | null>(null);
  const [labels, setLabels] = useState<Labels>({ outcome: "failure", onset_ts: null, unrecoverable_ts: null, notes: "" });
  const [savedMsg, setSavedMsg] = useState("");

  useEffect(() => {
    if (!sid && sessions[0]) setSid(sessions[0].id);
  }, [sessions, sid]);

  useEffect(() => {
    if (!sid) return;
    setSavedMsg("");
    api.frames(sid).then((f) => {
      setFrames(f);
      setIdx(0);
    });
    api.timeline(sid, "full").then((t) => {
      setTlFull(t);
      setLabels(t.labels);
    });
    api.timeline(sid, "vision_telemetry").then(setTlVt);
  }, [sid]);

  const cur = frames[idx];
  const mergedSeries =
    tlFull?.points.map((p, i) => ({
      ts: Number(p.ts.toFixed(1)),
      full_risk: p.risk,
      vt_risk: tlVt?.points[i]?.risk ?? 0,
    })) ?? [];

  async function save() {
    await api.saveLabels(sid, labels);
    setSavedMsg("标注已保存至 labels.json");
  }

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
      <div className="lg:col-span-6 panel p-4 space-y-3">
        <div className="flex items-center justify-between gap-2">
          <select className="input-ctl num" value={sid} onChange={(e) => setSid(e.target.value)}>
            {sessions.map((s) => (
              <option key={s.id} value={s.id}>
                {s.id} {s.scenario ? `(${s.scenario})` : ""}
              </option>
            ))}
          </select>
          <span className="text-xs text-[#8B98A9] num">
            帧 {idx + 1}/{frames.length} · t={cur?.ts.toFixed(1) ?? 0}s
          </span>
        </div>
        {cur && (
          <img
            src={api.frameUrl(sid, cur.name)}
            alt="replay"
            className="w-full aspect-video object-fill rounded border border-[#26303D]"
          />
        )}
        <input
          type="range"
          min={0}
          max={Math.max(0, frames.length - 1)}
          value={idx}
          onChange={(e) => setIdx(Number(e.target.value))}
          className="w-full accent-[#0EA5E9]"
        />
      </div>

      <div className="lg:col-span-6 panel p-4 space-y-3">
        <h3 className="text-sm font-semibold">离线对比：`full` (含印前先验) vs `vision_telemetry`</h3>
        <ResponsiveContainer width="100%" height={200}>
          <LineChart data={mergedSeries}>
            <CartesianGrid stroke="#252E3B" strokeDasharray="3 3" />
            <XAxis dataKey="ts" stroke="#8B98A9" fontSize={11} />
            <YAxis domain={[0, 1]} stroke="#8B98A9" fontSize={11} />
            <Tooltip contentStyle={{ background: "#12161B", border: "1px solid #2A3340", fontSize: 12 }} />
            <Legend wrapperStyle={{ fontSize: 11 }} />
            <ReferenceLine y={0.5} stroke="#F59E0B" strokeDasharray="4 4" />
            <Line dataKey="full_risk" name="full (融合印前先验)" stroke="#38BDF8" dot={false} strokeWidth={2} isAnimationActive={false} />
            <Line dataKey="vt_risk" name="vision_telemetry (无印前先验)" stroke="#94A3B8" dot={false} isAnimationActive={false} />
          </LineChart>
        </ResponsiveContainer>

        <div className="border-t border-[#2A3340] pt-3 space-y-2 text-xs">
          <div className="font-semibold">人工标注时间点 (Onset / Unrecoverable Point)</div>
          <div className="grid grid-cols-3 gap-2">
            <div>
              <label className="block text-[#8B98A9] mb-1">结果 Outcome</label>
              <select
                className="input-ctl w-full"
                value={labels.outcome ?? "success"}
                onChange={(e) => setLabels({ ...labels, outcome: e.target.value })}
              >
                <option value="success">success</option>
                <option value="failure">failure</option>
                <option value="quality_defect">quality_defect</option>
              </select>
            </div>
            <div>
              <label className="block text-[#8B98A9] mb-1">前兆出现 Onset (s)</label>
              <input
                type="number"
                step="0.5"
                value={labels.onset_ts ?? ""}
                onChange={(e) => setLabels({ ...labels, onset_ts: e.target.value ? Number(e.target.value) : null })}
                className="input-ctl w-full num"
              />
            </div>
            <div>
              <label className="block text-[#8B98A9] mb-1">不可挽救点 (s)</label>
              <input
                type="number"
                step="0.5"
                value={labels.unrecoverable_ts ?? ""}
                onChange={(e) =>
                  setLabels({ ...labels, unrecoverable_ts: e.target.value ? Number(e.target.value) : null })
                }
                className="input-ctl w-full num"
              />
            </div>
          </div>
          <div className="flex items-center gap-3 pt-1">
            <button
              onClick={save}
              className="px-3 py-1.5 rounded bg-[#0EA5E9] hover:bg-[#0284C7] text-white font-medium cursor-pointer"
            >
              保存会话标注
            </button>
            <button
              onClick={() => cur && setLabels({ ...labels, onset_ts: cur.ts })}
              className="px-2.5 py-1.5 rounded bg-[#12161B] border border-[#2E3846] cursor-pointer"
            >
              设当前帧为 Onset
            </button>
            {savedMsg && <span className="text-[#A7F3D0]">{savedMsg}</span>}
          </div>
        </div>
      </div>
    </div>
  );
}

function CalibrateSubView({ sessions }: { sessions: SessionSummary[] }) {
  const [cal, setCal] = useState<CalibrationData | null>(null);
  const [mode, setMode] = useState("default");
  const [pts, setPts] = useState<[number, number][]>([]);
  const [msg, setMsg] = useState("");
  const sampleSid = sessions.find((s) => s.id.startsWith("pair_"))?.id ?? sessions[0]?.id ?? "";

  useEffect(() => {
    api.getCalibration().then((r) => {
      setCal(r.calibration);
      setMode(r.mode);
    });
  }, []);

  function onImgClick(e: React.MouseEvent<HTMLDivElement>) {
    if (pts.length >= 4) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const w = cal?.image_size[0] ?? 1280;
    const h = cal?.image_size[1] ?? 720;
    const u = Math.round(((e.clientX - rect.left) / rect.width) * w);
    const v = Math.round(((e.clientY - rect.top) / rect.height) * h);
    setPts([...pts, [u, v]]);
  }

  async function submit() {
    if (pts.length !== 4) return;
    const sz: [number, number] = cal?.image_size ?? [1280, 720];
    try {
      const r = await api.saveCalibration(pts, sz);
      setCal(r.calibration);
      setMode(r.mode);
      setPts([]);
      setMsg("已解算 PnP 相机外参并保存至 data/calibration.json");
    } catch (e) {
      setMsg(String(e));
    }
  }

  async function reset() {
    const r = await api.resetCalibration();
    setCal(r.calibration);
    setMode(r.mode);
    setPts([]);
    setMsg("已恢复默认合成侧视相机标定");
  }

  const orderLabels = ["1. 左前角 (-X,-Y)", "2. 右前角 (+X,-Y)", "3. 右后角 (+X,+Y)", "4. 左后角 (-X,+Y)"];

  return (
    <div className="panel p-4 grid grid-cols-1 lg:grid-cols-12 gap-4">
      <div className="lg:col-span-7 space-y-2">
        <div className="flex items-center justify-between text-xs">
          <span className="font-semibold">在画面上依次点击热床四个角点（当前模式：{mode}）</span>
          <span className="text-[#38BDF8] num">
            {pts.length < 4 ? `下一步点击：${orderLabels[pts.length]}` : "已选满 4 点，可保存标定"}
          </span>
        </div>
        <div
          onClick={onImgClick}
          className="relative w-full aspect-video bg-[#0E1217] rounded border border-[#2E3846] cursor-crosshair overflow-hidden"
        >
          {sampleSid && (
            <img src={api.frameUrl(sampleSid, "00000_000.jpg")} alt="bed" className="w-full h-full object-fill opacity-85" />
          )}
          {pts.map(([u, v], i) => {
            const w = cal?.image_size[0] ?? 1280;
            const h = cal?.image_size[1] ?? 720;
            return (
              <div
                key={i}
                style={{ left: `${(u / w) * 100}%`, top: `${(v / h) * 100}%` }}
                className="absolute -translate-x-1/2 -translate-y-1/2 w-5 h-5 rounded-full bg-[#0EA5E9] text-white text-[11px] font-bold flex items-center justify-center num"
              >
                {i + 1}
              </div>
            );
          })}
        </div>
      </div>

      <div className="lg:col-span-5 flex flex-col gap-3 text-xs">
        <h3 className="text-sm font-semibold">三维热床 → 二维画面透视对齐说明</h3>
        <p className="text-[#8B98A9] leading-relaxed">
          通过一次点击热床四角即可用 IPPE PnP 标定相机位姿，将印前三维 Hotspot 精确投射为监控画面上的{" "}
          <strong className="text-[#E6EDF5]">Hotspot ROI</strong>，并用体素射线检测遮挡盲区；若未标定，印中引擎会自动平滑退化为仅按打印层区间增敏。
        </p>
        <div className="p-2.5 rounded bg-[#12161B] border border-[#26303D] num space-y-1">
          <div>已选像素点：{pts.length ? pts.map((p, i) => `#${i + 1}(${p[0]},${p[1]})`).join(" ") : "尚未点击"}</div>
          <div className="text-[#8B98A9]">
            热床尺寸：{cal?.bed_size_mm.join(" × ") ?? "256 × 256"} mm · HFOV {cal?.hfov_deg ?? 70}°
          </div>
        </div>
        <div className="flex items-center gap-2">
          <button
            disabled={pts.length !== 4}
            onClick={submit}
            className="px-3 py-2 rounded bg-[#0EA5E9] disabled:opacity-40 text-white font-semibold cursor-pointer"
          >
            解算并保存四角标定
          </button>
          <button onClick={() => setPts([])} className="px-3 py-2 rounded bg-[#12161B] border border-[#2E3846] cursor-pointer">
            清空重选
          </button>
          <button onClick={reset} className="px-3 py-2 rounded bg-[#12161B] border border-[#2E3846] cursor-pointer">
            恢复默认标定
          </button>
        </div>
        {msg && <div className="text-[#A7F3D0]">{msg}</div>}
      </div>
    </div>
  );
}

function SettingsSubView() {
  const [s, setS] = useState<Settings | null>(null);
  const [code, setCode] = useState("");
  const [saved, setSaved] = useState("");

  useEffect(() => {
    api.settings().then(setS);
  }, []);

  if (!s) return <div className="panel p-4 text-xs text-[#8B98A9]">加载设置中…</div>;

  async function save() {
    if (!s) return;
    const body: Record<string, unknown> = { ...s };
    if (code) body.printer_access_code = code;
    const next = await api.saveSettings(body);
    setS(next);
    setCode("");
    setSaved("设置已写入 config/user.yaml");
  }

  return (
    <div className="panel p-4 max-w-2xl space-y-3 text-xs">
      <h3 className="text-sm font-semibold">拓竹局域网 MQTT 与多模态诊断设置</h3>
      <div className="grid grid-cols-2 gap-3">
        <div>
          <label className="block text-[#8B98A9] mb-1">默认干预级别</label>
          <select
            className="input-ctl w-full"
            value={s.intervention_level}
            onChange={(e) => setS({ ...s, intervention_level: e.target.value })}
          >
            <option value="shadow">shadow</option>
            <option value="confirm">confirm</option>
            <option value="auto_pause">auto_pause</option>
          </select>
        </div>
        <div>
          <label className="block text-[#8B98A9] mb-1">VLM 诊断提供方 (无 Key 自动走有据规则诊断)</label>
          <select
            className="input-ctl w-full"
            value={s.vlm_provider}
            onChange={(e) => setS({ ...s, vlm_provider: e.target.value })}
          >
            <option value="none">none (离线规则诊断)</option>
            <option value="openai">openai</option>
            <option value="qwen">qwen (DashScope)</option>
          </select>
        </div>
        <div>
          <label className="block text-[#8B98A9] mb-1">打印机局域网 IP (LAN-Only + Developer Mode)</label>
          <input
            className="input-ctl w-full num"
            value={s.printer_host}
            onChange={(e) => setS({ ...s, printer_host: e.target.value })}
            placeholder="192.168.1.x"
          />
        </div>
        <div>
          <label className="block text-[#8B98A9] mb-1">打印机序列号 Serial</label>
          <input
            className="input-ctl w-full num"
            value={s.printer_serial}
            onChange={(e) => setS({ ...s, printer_serial: e.target.value })}
          />
        </div>
        <div>
          <label className="block text-[#8B98A9] mb-1">
            LAN Access Code ({s.printer_access_code_set ? "已设置，只写不回显" : "未设置"})
          </label>
          <input
            type="password"
            className="input-ctl w-full num"
            value={code}
            onChange={(e) => setCode(e.target.value)}
            placeholder="输入新访问码覆盖"
          />
        </div>
        <div>
          <label className="block text-[#8B98A9] mb-1">默认 USB 相机序号</label>
          <input
            type="number"
            className="input-ctl w-full num"
            value={s.camera_index}
            onChange={(e) => setS({ ...s, camera_index: Number(e.target.value) })}
          />
        </div>
      </div>
      <div className="flex items-center gap-3 pt-1">
        <button
          onClick={save}
          className="px-4 py-2 rounded bg-[#0EA5E9] hover:bg-[#0284C7] text-white font-semibold cursor-pointer"
        >
          保存设置
        </button>
        {saved && <span className="text-[#A7F3D0]">{saved}</span>}
      </div>
    </div>
  );
}
