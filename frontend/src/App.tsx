import { useState } from "react";
import { BarChart3, Box, Eye, Shield } from "lucide-react";
import { AnalyzeBundle } from "./api";
import BenchmarkTab from "./components/BenchmarkTab";
import MonitorTab from "./components/MonitorTab";
import PreprintTab from "./components/PreprintTab";

type StageTab = "preprint" | "monitor" | "benchmark";

export default function App() {
  const [tab, setTab] = useState<StageTab>("preprint");
  const [currentBundle, setCurrentBundle] = useState<AnalyzeBundle | null>(null);
  const [boundBundle, setBoundBundle] = useState<AnalyzeBundle | null>(null);

  return (
    <div className="min-h-screen flex flex-col bg-[#12161B] text-[#E6EDF5]">
      {/* Top Instrument Spine */}
      <header className="border-b border-[#2A3340] bg-[#161B22] px-4 lg:px-6 py-3">
        <div className="max-w-[1600px] mx-auto flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="w-8 h-8 rounded bg-[#0EA5E9]/15 border border-[#0EA5E9] flex items-center justify-center text-[#38BDF8] font-bold num">
              MS
            </div>
            <div>
              <div className="text-sm font-semibold tracking-tight text-[#E6EDF5]">
                MorphSentinel 印前物理先验 × 印中前兆哨兵
              </div>
              <div className="text-[11px] text-[#8B98A9]">
                体素成型有限元 + 共形门控升级 · 单向时空先验监控
              </div>
            </div>
          </div>

          {/* 3-Stage Sequential Pipeline Navigation */}
          <nav className="flex items-center gap-1.5">
            {(
              [
                ["preprint", "1. 印前物理体检", Box],
                ["monitor", "2. 印中融合哨兵", Eye],
                ["benchmark", "3. 双域消融看板", BarChart3],
              ] as const
            ).map(([id, label, Icon]) => (
              <button
                key={id}
                onClick={() => setTab(id)}
                className={`flex items-center gap-1.5 px-3.5 py-1.5 rounded text-xs border transition-colors cursor-pointer ${
                  tab === id
                    ? "bg-[#0EA5E9] border-[#0EA5E9] text-white font-semibold"
                    : "bg-[#12161B] border-[#2A3340] text-[#C7D2E0] hover:border-[#3E4C5E]"
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                {label}
              </button>
            ))}
          </nav>

          {/* Bound Risk Profile & Safety Status */}
          <div className="flex items-center gap-2 text-xs">
            {boundBundle ? (
              <div className="px-2.5 py-1 rounded bg-[#0C4A6E]/50 border border-[#0EA5E9]/70 text-[#BAE6FD] num">
                已绑定档案：{boundBundle.profile.model_name} ({boundBundle.profile.id} ·{" "}
                {boundBundle.profile.hotspots.length} 热点)
              </div>
            ) : (
              <div className="px-2.5 py-1 rounded bg-[#12161B] border border-[#2A3340] text-[#8B98A9]">
                尚未手动绑定印前档案（回放配对会话自动加载内置档案）
              </div>
            )}
            <div className="hidden sm:flex items-center gap-1 px-2.5 py-1 rounded bg-[#12161B] border border-[#2A3340] text-[#A7F3D0]">
              <Shield className="w-3.5 h-3.5 text-[#10B981]" />
              <span>仅暂停 Pause-Only</span>
            </div>
          </div>
        </div>
      </header>

      {/* Active Stage Workspace */}
      <main className="flex-1 max-w-[1600px] w-full mx-auto p-4 lg:p-6">
        {tab === "preprint" && (
          <PreprintTab
            bundle={currentBundle}
            setBundle={setCurrentBundle}
            onBindProfile={(b) => {
              setBoundBundle(b);
              setTab("monitor");
            }}
          />
        )}
        {tab === "monitor" && <MonitorTab boundBundle={boundBundle} />}
        {tab === "benchmark" && <BenchmarkTab />}
      </main>
    </div>
  );
}
