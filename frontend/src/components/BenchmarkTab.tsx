import { useEffect, useState } from "react";
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Play, RefreshCw, ShieldCheck } from "lucide-react";
import { EvalReport, PreprintBenchmark, api, fmt } from "../api";

const ORDER = ["full", "vision_telemetry", "vision_only", "single_frame"] as const;
const LABELS: Record<string, string> = {
  full: "full (融合印前时空先验)",
  vision_telemetry: "vision_telemetry (视觉+遥测)",
  vision_only: "vision_only (纯多帧视觉)",
  single_frame: "single_frame (单帧无确认)",
};

export default function BenchmarkTab() {
  const [preBench, setPreBench] = useState<PreprintBenchmark | null>(null);
  const [evalRep, setEvalRep] = useState<EvalReport | null>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState("");

  async function loadAll() {
    try {
      const [pb, reps] = await Promise.all([api.preprintBenchmark(), api.evalReports()]);
      setPreBench(pb);
      if (reps.length > 0) setEvalRep(reps[0]);
    } catch (e) {
      setError(String(e));
    }
  }

  useEffect(() => {
    loadAll();
  }, []);

  async function rerunEval() {
    setRunning(true);
    setError("");
    try {
      const rep = await api.evalRun();
      setEvalRep(rep);
    } catch (e) {
      setError(String(e));
    } finally {
      setRunning(false);
    }
  }

  const chartData = evalRep
    ? ORDER.filter((k) => evalRep.configs[k]).map((k) => ({
        name: k,
        LeadTime_s: evalRep.configs[k].aggregate.median_lead_time_s ?? 0,
        Latency_s: evalRep.configs[k].aggregate.median_detection_latency_s ?? 0,
        FAPH: evalRep.configs[k].aggregate.faph,
      }))
    : [];

  const scenarios = evalRep?.configs.full?.by_scenario ? Object.keys(evalRep.configs.full.by_scenario) : [];

  return (
    <div className="space-y-4">
      <div className="px-3.5 py-2.5 rounded bg-[#1B2129] border border-[#2A3340] flex flex-wrap items-center justify-between gap-2 text-xs text-[#8B98A9]">
        <span>
          当前所有数值均基于 <strong className="text-[#FDE68A]">程序化有限元 / 透视对齐合成会话 (SYNTHETIC)</strong>，用于验证管线与消融增益，不代表真机实测且永远不会开启 Auto-Pause Gate。
        </span>
        <button
          onClick={loadAll}
          className="flex items-center gap-1 px-2.5 py-1 rounded bg-[#12161B] border border-[#2E3846] text-[#C7D2E0] cursor-pointer"
        >
          <RefreshCw className="w-3.5 h-3.5" />
          刷新报告
        </button>
      </div>

      {error && (
        <div className="px-3 py-2 rounded bg-[#4C0519]/60 border border-[#F43F5E] text-xs text-[#FECDD3]">{error}</div>
      )}

      {/* Domain 1: Pre-Print Surrogate + Conformal Gate */}
      <div className="panel p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold">域一：印前 5-GNN 集成与共形不确定性门控评测</h2>
            <p className="text-xs text-[#8B98A9]">
              数据集：{preBench?.data_dir ?? "尚未运行"} · 显著性水平 α = {preBench?.alpha ?? 0.02}
            </p>
          </div>
          {preBench?.data_dir?.includes("demo") && (
            <span className="px-2.5 py-1 rounded bg-[#0EA5E9]/15 border border-[#0EA5E9]/50 text-xs text-[#BAE6FD]">
              当前为本地 CPU Demo 权重；推送至 Linux RTX 3060 训练 full 权重后自动切换
            </span>
          )}
        </div>

        {preBench ? (
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
            <MetricBox
              title="OOD 危险漏报 (未校准单模型)"
              value={`${preBench.ood?.uncalibrated_unsafe_false_negatives ?? 0} / ${preBench.ood?.n_unsafe ?? 0}`}
              sub="分布外奇异几何漏判数"
              tone="warn"
            />
            <MetricBox
              title="OOD 危险漏报 (MorphCheck 共形门控)"
              value={`${preBench.ood?.morphcheck_unsafe_false_negatives ?? 0} / ${preBench.ood?.n_unsafe ?? 0}`}
              sub={`OOD 升级率 ${((preBench.ood?.escalation_rate ?? 0) * 100).toFixed(1)}%`}
              tone="good"
            />
            <MetricBox
              title="未升级设计推理加速比"
              value={`${fmt(preBench.latency?.speedup, 1)}×`}
              sub={`GNN ${fmt(preBench.latency?.gnn_ms, 1)}ms vs FEA ${fmt(preBench.latency?.fea_ms, 0)}ms (${preBench.latency?.device})`}
              tone="info"
            />
            <MetricBox
              title="分布内测试集 (ID Test)"
              value={`MAE ${fmt(preBench.id_test?.peel_mae, 3)}`}
              sub={`ID 升级率 ${((preBench.id_test?.escalation_rate ?? 0) * 100).toFixed(1)}% · n=${preBench.id_test?.n ?? 0}`}
              tone="neutral"
            />
          </div>
        ) : (
          <div className="text-xs text-[#8B98A9] p-3 rounded bg-[#12161B] border border-[#26303D]">
            尚未生成 `preprint_benchmark.json`，运行 `python -m preprint.benchmark` 后即可在此查看。
          </div>
        )}
      </div>

      {/* Domain 2: Live Monitor Ablations */}
      <div className="panel p-4 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold">域二：印中风险引擎四档消融对比 (Held-out Test Split)</h2>
            <p className="text-xs text-[#8B98A9]">
              对比印前物理时空先验对预警提前量 (Lead Time) 与每打印小时误报数 (FAPH) 的真实增益
            </p>
          </div>
          <button
            disabled={running}
            onClick={rerunEval}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded bg-[#0EA5E9] hover:bg-[#0284C7] disabled:opacity-50 text-white text-xs font-semibold cursor-pointer"
          >
            <Play className="w-3.5 h-3.5" />
            {running ? "正在重跑留出集评测…" : "重新运行留出集消融评测"}
          </button>
        </div>

        {evalRep && (
          <>
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
              <div className="lg:col-span-7 overflow-x-auto">
                <table className="w-full text-xs border-collapse">
                  <thead>
                    <tr className="border-b border-[#2A3340] text-left text-[#8B98A9]">
                      <th className="py-2 pr-3">消融配置</th>
                      <th className="py-2 px-2 num">FAPH</th>
                      <th className="py-2 px-2 num">误报数</th>
                      <th className="py-2 px-2 num">翻车召回率</th>
                      <th className="py-2 px-2 num">中位提前量 Lead Time</th>
                      <th className="py-2 pl-2 num">检测延迟</th>
                    </tr>
                  </thead>
                  <tbody>
                    {ORDER.filter((k) => evalRep.configs[k]).map((k) => {
                      const a = evalRep.configs[k].aggregate;
                      const isFull = k === "full";
                      return (
                        <tr
                          key={k}
                          className={`border-b border-[#222A35] ${isFull ? "bg-[#0EA5E9]/10 font-medium" : ""}`}
                        >
                          <td className="py-2 pr-3 text-[#E6EDF5]">{LABELS[k] ?? k}</td>
                          <td className={`py-2 px-2 num ${a.faph > 0.1 ? "text-[#F43F5E]" : "text-[#A7F3D0]"}`}>
                            {fmt(a.faph, 2)}
                          </td>
                          <td className="py-2 px-2 num">{a.false_alarms}</td>
                          <td className="py-2 px-2 num">{fmt(a.failure_recall, 2)}</td>
                          <td className={`py-2 px-2 num ${isFull ? "text-[#38BDF8] font-bold" : ""}`}>
                            {fmt(a.median_lead_time_s, 1)} s
                          </td>
                          <td className="py-2 pl-2 num">{fmt(a.median_detection_latency_s, 1)} s</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              <div className="lg:col-span-5">
                <ResponsiveContainer width="100%" height={195}>
                  <BarChart data={chartData}>
                    <CartesianGrid stroke="#252E3B" strokeDasharray="3 3" />
                    <XAxis dataKey="name" stroke="#8B98A9" fontSize={11} />
                    <YAxis stroke="#8B98A9" fontSize={11} />
                    <Tooltip contentStyle={{ background: "#12161B", border: "1px solid #2A3340", fontSize: 12 }} />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Bar dataKey="LeadTime_s" name="中位提前量 (s) ↑" fill="#0EA5E9" radius={[3, 3, 0, 0]} />
                    <Bar dataKey="Latency_s" name="检测延迟 (s) ↓" fill="#F59E0B" radius={[3, 3, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            {scenarios.length > 0 && (
              <div className="border-t border-[#2A3340] pt-3">
                <h3 className="text-xs font-semibold text-[#C7D2E0] mb-2">
                  分场景细项验证：`full` (含印前先验) vs `vision_telemetry` (无印前先验)
                </h3>
                <div className="overflow-x-auto">
                  <table className="w-full text-xs border-collapse">
                    <thead>
                      <tr className="border-b border-[#2A3340] text-left text-[#8B98A9]">
                        <th className="py-1.5 pr-3">验证场景</th>
                        <th className="py-1.5 px-2 num">测试会话数</th>
                        <th className="py-1.5 px-2 num">召回率 (full / vt)</th>
                        <th className="py-1.5 px-2 num">中位提前量 Lead Time (full / vt)</th>
                        <th className="py-1.5 pl-2 num">误报数 (full / vt)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {scenarios.map((sc) => {
                        const af = evalRep.configs.full.by_scenario![sc];
                        const av = evalRep.configs.vision_telemetry.by_scenario![sc];
                        return (
                          <tr key={sc} className="border-b border-[#222A35]">
                            <td className="py-1.5 pr-3 num text-[#E6EDF5]">{sc}</td>
                            <td className="py-1.5 px-2 num">{af.sessions}</td>
                            <td className="py-1.5 px-2 num">
                              {fmt(af.failure_recall, 2)} / {fmt(av.failure_recall, 2)}
                            </td>
                            <td className="py-1.5 px-2 num text-[#38BDF8]">
                              {fmt(af.median_lead_time_s, 1)} s / {fmt(av.median_lead_time_s, 1)} s
                            </td>
                            <td className="py-1.5 pl-2 num">
                              {af.false_alarms} / {av.false_alarms}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </div>
            )}

            <div className="border-t border-[#2A3340] pt-3 flex flex-wrap items-center justify-between gap-2 text-xs">
              <div className="flex items-center gap-1.5 text-[#8B98A9]">
                <ShieldCheck className="w-4 h-4 text-[#10B981]" />
                <span>Auto-Pause Gate 门控状态：</span>
              </div>
              <div className="flex flex-wrap gap-2 num">
                {Object.entries(evalRep.gate).map(([cls, g]) => (
                  <span key={cls} className="px-2 py-0.5 rounded bg-[#12161B] border border-[#2E3846] text-[11px]">
                    {cls}: FAPH {fmt(g.faph, 2)} ≤ {g.max_faph} →{" "}
                    <b className={g.pass ? "text-[#10B981]" : "text-[#F59E0B]"}>{g.pass ? "PASS" : "LOCKED (SYNTHETIC)"}</b>
                  </span>
                ))}
              </div>
            </div>
          </>
        )}
      </div>
    </div>
  );
}

function MetricBox({
  title,
  value,
  sub,
  tone,
}: {
  title: string;
  value: string;
  sub: string;
  tone: "good" | "warn" | "info" | "neutral";
}) {
  const valueColor =
    tone === "good"
      ? "text-[#10B981]"
      : tone === "warn"
        ? "text-[#F59E0B]"
        : tone === "info"
          ? "text-[#38BDF8]"
          : "text-[#E6EDF5]";
  return (
    <div className="p-3 rounded bg-[#12161B] border border-[#26303D]">
      <div className="text-xs text-[#8B98A9]">{title}</div>
      <div className={`text-xl font-bold num mt-1 ${valueColor}`}>{value}</div>
      <div className="text-[11px] text-[#8B98A9] mt-0.5 num">{sub}</div>
    </div>
  );
}
