from docx import Document
from docx.shared import Pt
from docx.oxml.ns import qn

doc = Document()
st = doc.styles["Normal"]
st.font.name = "Microsoft YaHei"
st.font.size = Pt(10.5)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
for s in ("Heading 1", "Heading 2", "Heading 3"):
    h = doc.styles[s]
    h.font.name = "Microsoft YaHei"
    h.element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")


import html as _h
HT = []
def E(t): return _h.escape(t).replace(chr(10), '<br>')
def H(t, l=1):
    doc.add_heading(t, level=l); HT.append('<h%d>%s</h%d>' % (l+1, E(t), l+1))
def P(t):
    doc.add_paragraph(t); HT.append('<p>%s</p>' % E(t))
def B(items):
    for i in items: doc.add_paragraph(i, style="List Bullet")
    HT.append('<ul>' + ''.join('<li>%s</li>' % E(i) for i in items) + '</ul>')
def N(items):
    for i in items: doc.add_paragraph(i, style="List Number")
    HT.append('<ol>' + ''.join('<li>%s</li>' % E(i) for i in items) + '</ol>')
def CODE(t):
    p = doc.add_paragraph()
    r = p.add_run(t); r.font.name = "Consolas"; r.font.size = Pt(8.5)
    HT.append('<pre>%s</pre>' % _h.escape(t))
def TABLE(rows, header=True):
    t = doc.add_table(rows=len(rows), cols=len(rows[0])); t.style = "Light Grid Accent 1"
    for i, row in enumerate(rows):
        for j, c in enumerate(row):
            t.cell(i, j).text = c
    doc.add_paragraph()
    s = '<table>'
    for i, row in enumerate(rows):
        tag = 'th' if i == 0 else 'td'
        s += '<tr>' + ''.join('<%s>%s</%s>' % (tag, E(c), tag) for c in row) + '</tr>'
    HT.append(s + '</table>')


doc.add_heading("融合实施方案：印前物理风险先验 + 印中多帧前兆监控", 0)
HT.append('<h1>融合实施方案：印前物理风险先验 + 印中多帧前兆监控</h1>')
P("项目整合：MorphCheck（不确定性感知神经 FEA 代理） × PrintSentinel（3D 打印翻车前兆预测）\n日期：2026-12-04　　状态：待确认（尚未编写业务代码）")

H("一、背景与目标")
P("纯摄像头只能在翻车发生后（或前兆出现后）被动发现问题，无法在打印前预测，也可能被零件自身遮挡。"
  "本方案将 MorphCheck 的“快速神经代理 + 共形不确定性门控 + 求解器升级”思想改造为印前成型力学分析，"
  "预测模型上最可能失效的三维位置与打印层区间，并把结果作为时空先验交给印中视觉哨兵。")

H("二、已锁定的 11 项设计决策")
TABLE([
    ["编号", "决策", "结论"],
    ["R1-Q1", "仓库落点", "在 e:\\HACK 新建融合仓，多上下文（印前 / 印中）"],
    ["R1-Q2", "交付目标", "端到端可交互原型 + 消融评测；兼容真机接入，但不要求真机验收"],
    ["R1-Q3", "印前输入", "三维网格(.stl/.3mf) + 工艺上下文（耗材/层高/Brim/支撑，可自动解析）"],
    ["R1-Q4", "物理重定义", "体素网格 + 热剥离/喷头悬臂/悬垂三类风险场 + 5-GNN + 共形门控 + scikit-fem 升级"],
    ["R1-Q5", "先验权限", "印前引导摆放；印中仅在有持续视觉证据时增敏，绝不盲触发"],
    ["R2-Q1", "空间对齐", "热床四角标定 + 体素视线遮挡检测；未标定则退化为按层号全画面增敏"],
    ["R2-Q2", "体素粒度", "1,500–3,500 有效体素；程序化典型件训练，陌生 STL 靠共形不确定性升级求解"],
    ["R2-Q3", "工艺建模", "材料/Brim/支撑直接作用于物理边界；支撑不计入抗翘边约束（保守）"],
    ["R2-Q4", "增敏机制", "高危窗口单向增敏；非高危区保留完整基线兜底"],
    ["R2-Q5", "前端形态", "单页三阶段工作台：印前体检 / 印中哨兵 / 双域消融看板"],
    ["R2-Q6", "运行环境", "Python 3.12 单一 FastAPI 后端 + trimesh 体素化（免 Gmsh）+ React/Three.js"],
])

H("三、总体架构与数据流")
CODE("""[阶段 1：印前物理评估 backend/preprint]
 上传 .stl/.3mf + Process Context
   -> 自适应有界体素化 (trimesh, 1.5k-3.5k 体素, 扩增 Brim 底环)
      |- 几何悬垂分析 -> Unsupported Overhang (spaghetti)
      '- 5 模型 MeshGraphNet 集成 (含 z/H、底面接触比等全局特征)
           |- Thermal Peel Risk (warping) / Cantilever Deflection Risk (part_shift, detachment)
           '- Raw Uncertainty -> 共形上界 Conformal Upper Bound
                |- 安全且分布内 -> <40 ms 输出 3D 风险热力图
                '- 越界/分布外 -> Solver Escalation: scikit-fem (<0.8 s)
   -> 热床四角标定 + 体素视线投射
      |- 检测 Hotspot 是否处于 Occlusion Zone -> 推荐旋转角 / 加裙边支撑
      '- 导出 Print Risk Profile (Hotspot 3D 坐标、高危层区间、Hotspot ROI)

[阶段 2：印中视觉哨兵 backend/monitor]
 视频帧流 + 60s 环形缓存 + 检测器 ; 打印机遥测 + Print Risk Profile -> RiskEngine
   - 非高危区：基线 (阈值 0.50, 4/6 帧)
   - 高危层 + Hotspot ROI：阈值最低 0.38, 3/6 帧, 先验乘子最高 1.4x
   -> Alert -> Evidence Strip (t-30/-15/0/+5 s) -> 有据 Diagnosis (不足则 Abstention)
   -> 干预: Shadow / Confirm / Auto-Pause (仅 pause/resume)""")

H("四、仓库目录结构（e:\\HACK）")
CODE("""GLOSSARY-MAP.md  README.md
config/        default.yaml, rulebook.yaml
docs/adr/      全局决策 0001-0002 (已生成)
backend/
  pyproject.toml            Python 3.12
  preprint/                 GLOSSARY.md, docs/adr/0001-0004 (已生成)
    domain.py ingest.py voxelizer.py archetypes.py fea_solver.py
    gnn_ensemble.py conformal.py visibility.py benchmark.py
  monitor/                  GLOSSARY.md, docs/adr/0001 (已生成)
    domain.py sources.py printer/ detection/ risk_engine.py
    evidence.py diagnosis.py intervention.py evaluate.py
  demo/make_paired_dataset.py
  api/main.py               /api/preprint/*, /api/monitor/*, /ws/live
  tests/
checkpoints/  data/preprint  data/sessions  reports/
frontend/     React + Vite + TypeScript + @react-three/fiber""")

H("五、核心技术细节")
H("5.1 印前上下文 (backend/preprint)", 2)
N([
    "输入与工艺解析：支持 .stl/.3mf；从 .3mf / .gcode 自动提取耗材、层高、Brim、支撑，前端可覆盖。",
    "自适应体素化：底面平齐 z=0，二分搜索 pitch 使有效体素落在 1,500–3,500；Brim 在底面外扩一圈固定附着环；按面法向与临界角（约 50°）标记悬垂，开启支撑则消除受支撑区域标记。",
    "双工况有限元：工况 A（热剥离）按材料收缩应变（ABS/ASA > PETG > PLA）求底层边界法向拉应力，不计支撑抗拉；工况 B（悬臂）在上部施加水平剪切力，求侧向挠度与倾覆拉应力。",
    "5-GNN 集成与共形门控：节点特征含归一化坐标、固定/Brim 掩码、热收缩系数、悬垂度、z/H、接触面积比；200 样本 Calibration Set（alpha=0.02）标定分位数与 OOD 宽度门限；越界自动 Solver Escalation，目标 OOD 0 Unsafe False Negative。",
    "防遮挡与投影：四点标定得到透视矩阵；Amanatides-Woo 体素射线遍历判定遮挡；绕 Z 轴 0–360°（步长 15°）搜索最佳朝向；导出 Print Risk Profile（模型哈希、工艺参数、是否升级、Hotspot 包围盒与 ROI、层区间、异常类别、prior_strength）。",
])
H("5.2 印中上下文 (backend/monitor)", 2)
B([
    "命中规则：Detection 类别匹配（warping↔热剥离等）、layer_num 落在高危区间、检测框与 Hotspot ROI 相交（未标定则全画面）。",
    "设先验强度 p∈[0,1]：eff_thr = 0.50 − 0.12·p；p≥0.5 时 eff_k = 3（否则 4，绝不单帧触发）；score = clamp((ema + trend_bonus) × telemetry_modifier × (1 + 0.4·p), 0, 1)。",
    "四档消融：single_frame、vision_only、vision_telemetry、full（含时空先验）。",
    "安全红线：仅 pause/resume，禁止 stop/cancel（单测扫描）；synthetic 报告永不开启 Auto-Pause Gate；Diagnosis 需 ≥3 帧 + 真实遥测 + 已登记 Hotspot，否则 Abstention。",
])

H("六、数据集与评测设计")
B([
    "印前基准（约 1,150 组）：分布内 1,000（650 训练 / 200 校准 / 150 ID 测试），家族含 L 支架、薄壁盒、细高塔、悬垂拱桥 × 随机 Process Context；OOD 150 组含极端薄高件、镂空、异形悬臂与复杂 STL。",
    "印中配对会话：与 3D 模型透视对齐的合成会话 + 冻结 splits.json，覆盖四类场景：①高危底角早期微弱翘边；②高危点背对镜头 vs 按建议旋转后；③非高危区反光噪声（验证 FAPH=0）；④印前零风险方块因油污翘边（验证基线兜底）。",
    "核心指标：加速比、OOD Unsafe False Negative、Lead Time、Detection Latency、FAPH、召回率。",
])

H("七、前端三阶段工作台")
TABLE([
    ["页面", "内容"],
    ["Tab1 印前体检", "上传/预设模型，调整耗材、Brim、支撑与旋转角；3D 风险热力图；虚拟相机视锥与 Occlusion Zone 高亮；一键最佳朝向；共形上界条与是否升级求解；导出 Print Risk Profile"],
    ["Tab2 印中哨兵", "回放会话或接入 USB 摄像头 + 拓竹；四角标定；视频叠加 Hotspot ROI 与检测框；3D 层截面联动；多档风险曲线；Evidence Strip、融合 Diagnosis、Confirm Pause/Resume"],
    ["Tab3 消融看板", "印前：误差、加速比、未校准 vs 共形 OOD 漏报；印中：四档消融的 Lead Time / FAPH / 召回率"],
])

H("八、实施里程碑")
TABLE([
    ["里程碑", "内容", "验收"],
    ["M1", "骨架 + 印前体素物理求解器 + 遮挡投射", "物理单调性单测：加 Brim 风险下降、ABS>PLA、旋转后遮挡消除"],
    ["M2", "数据集生成、5-GNN 训练、共形校准", "OOD Unsafe False Negative = 0"],
    ["M3", "印中迁移 + 单向时空先验 + 安全干预", "安全红线单测通过"],
    ["M4", "配对会话集 + 四档消融评测", "reports/ 量化对比报告"],
    ["M5", "FastAPI + React/Three.js 工作台", "前端构建与联调通过"],
    ["M6", "全量测试与 README 收口", "pytest 全绿 + 构建通过"],
])

H("九、风险与开放事项")
B([
    "全部评测基于合成/程序化数据，不代表真机效果；真机验证（≥60 训练 + ≥15 留出会话）属于后续阶段。",
    "热-力模型为简化的等效物理（线弹性 + 等效收缩应变），用于风险排序而非精确应力预测，需用真实翘边记录标定。",
    "支撑保守建模可能对带支撑件略微高估翘边风险。",
    "已生成文档：GLOSSARY-MAP.md、两份 GLOSSARY.md、共 7 份 ADR（均位于 e:\\HACK）。",
])

doc.save(r"e:\HACK\docs\MorphSentinel-实施方案.docx")
print("saved")
css = 'body{font-family:"Microsoft YaHei",sans-serif;font-size:11pt;line-height:1.55}h1{font-size:20pt}h2{font-size:15pt;border-bottom:1px solid #999;margin-top:22px}h3{font-size:12.5pt}pre{background:#f4f4f4;padding:8px;font-size:8.5pt;white-space:pre-wrap;border:1px solid #ddd}table{border-collapse:collapse;width:100%;margin:8px 0}td,th{border:1px solid #999;padding:4px 6px;font-size:10pt;vertical-align:top}th{background:#e8eefc}'
open(r'e:\HACK\docs\plan.html', 'w', encoding='utf-8').write('<html><head><meta charset="utf-8"><style>' + css + '</style></head><body>' + ''.join(HT) + '</body></html>')
