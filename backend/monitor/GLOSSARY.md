# Live Print Monitoring

在三维打印进行过程中，融合单目侧置视觉前兆持续性、打印机遥测数据与印前物理先验，在零件不可挽救前发出低误报预警并执行安全暂停的领域上下文。

## Language

### 打印结果与异常分类

**Print Session**:
打印任务，指一次从开始到结束的完整打印过程及其对应的视频帧、遥测流、印前风险档案、标注与事件记录，是数据集划分与评测的最小单位。
_Avoid_: Run, job, clip, video

**Failure**:
翻车，指导致打印件彻底报废的结果，包括炒面（`spaghetti`）与热床脱落（`detachment`）。
_Avoid_: Crash, fail

**Precursor**:
前兆，指在 **Failure** 发生前可被视觉观测到的早期物理征兆，包括底角翘边（`warping`）与零件移位（`part_shift`）。
_Avoid_: Early defect, warning sign

**Quality Defect**:
质量缺陷，指影响成品外观但通常不会演变为 **Failure** 的瑕疵（如拉丝 `stringing`），仅作提示而绝不触发干预。
_Avoid_: Minor failure

**Anomaly Class**:
异常类别，指命名的五种视觉检测类别（`warping`、`part_shift`、`spaghetti`、`detachment`、`stringing`），每个类别唯一归属于 **Precursor**、**Failure** 或 **Quality Defect** 之一。
_Avoid_: Label, defect type

### 时间线与风险融合

**Onset**:
出现时刻，指人工标注的 **Precursor** 在 **Print Session** 中首次肉眼可见的时间点。
_Avoid_: Start time

**Unrecoverable Point**:
不可挽救点，指人工标注的 **Print Session** 中打印件已无法通过暂停挽救的临界时间点。
_Avoid_: Failure time, crash time

**Suspicion**:
疑似，指单帧图像上某一 **Anomaly Class** 置信度跨过检测门槛的事件，绝不直接作为 **Alert** 展示。
_Avoid_: Detection, alarm

**Alert**:
报警，指同一 **Anomaly Class** 在时间窗口内多次出现 **Suspicion** 并满足持续性确认后正式触发的预警事件。
_Avoid_: Notification, warning

**Failure Alarm**:
翻车报警，指因漏抓 **Precursor** 而由 **Failure** 类别本身经持续性确认后触发的兜底 **Alert**。
_Avoid_: Spaghetti alert

**Quality Alert**:
质量报警，指针对 **Quality Defect** 触发的纯提示性 **Alert**。
_Avoid_: Stringing alarm

**Risk Score**:
风险分，指 0 到 1 之间表达 **Failure** 发生可能性的综合分值，由持续视觉证据、增长趋势、**Telemetry Modifier** 与 **Spatiotemporal Prior** 共同构建。
_Avoid_: Confidence, probability

**Risk Level**:
风险等级，指 **Risk Score** 所处的风险区间（Normal、Watch、Warning、Danger）。
_Avoid_: Severity

**Telemetry Modifier**:
遥测修正，指根据打印机温度、层号与材料数据缩放持续视觉证据 **Risk Score** 的因子，绝不能单独触发 **Alert**。
_Avoid_: Telemetry trigger

**Spatiotemporal Prior**:
时空风险先验，指由印前 `Print Risk Profile` 映射得到的当前打印层与 **Hotspot ROI** 的风险权重，用于定向提升高危区视觉灵敏度并修正持续证据的 **Risk Score**，但绝不能在无持续视觉证据时单独触发 **Alert**。
_Avoid_: Physics trigger, blind layer alarm

**Hotspot ROI**:
高危投影区，指印前三维高危点经热床标定投影至二维监控画面的局部关注区域；若当前任务未完成热床标定，则自动退化为全画面范围。
_Avoid_: Crop box, detection bbox

### 干预与评测

**Intervention Level**:
干预级别，指系统对 **Alert** 可采取的动作权限：**Shadow Mode**、**Confirm Mode** 或 **Auto-Pause**，系统在任何级别下都只能暂停而绝不停止或取消打印。
_Avoid_: Autonomy mode

**Shadow Mode**:
影子模式，指仅记录“本应暂停”日志而不向打印机发送指令的 **Intervention Level**。
_Avoid_: Dry run

**Confirm Mode**:
确认模式，指必须经人工点击确认后才暂停打印机的 **Intervention Level**。
_Avoid_: Manual mode

**Auto-Pause**:
自动暂停，指对已通过非合成数据 **Auto-Pause Gate** 验收的 **Anomaly Class** 自动发送暂停指令的 **Intervention Level**。
_Avoid_: Auto-stop

**Auto-Pause Gate**:
自动暂停门槛，指某一 **Anomaly Class** 在真实 **Held-out Set** 上必须达到的最大允许 **FAPH** 上限。
_Avoid_: Threshold

**Lead Time**:
提前量，指从首次真实 **Alert** 到 **Unrecoverable Point** 之间为用户争取到的挽救时间。
_Avoid_: Warning time

**False Alarm**:
误报，指在无异常的 **Print Session** 中、或在 **Onset** 之前提前发出的干预类 **Alert**。
_Avoid_: False positive

**FAPH**:
每打印小时误报数，即衡量检测器打扰代价的核心指标。
_Avoid_: FPR

**Held-out Set**:
留出测试集，指在调参前冻结、绝不参与训练或阈值选择的 **Print Session** 集合。
_Avoid_: Test frames

**Ablation**:
消融实验，指移除系统某一特定模块（如多帧持续性、**Telemetry Modifier** 或 **Spatiotemporal Prior**）后运行的对照评测，用于量化该模块对 **Lead Time** 与 **FAPH** 的真实贡献。
_Avoid_: Variant

**Evidence Strip**:
证据序列，指围绕 **Alert** 截取的关键帧序列（报警前 30 秒、前 15 秒、报警时刻、报警后 5 秒）。
_Avoid_: Screenshot

**Diagnosis**:
诊断，指严格锚定于 **Evidence Strip**、打印机遥测与印前物理先验的结构化异常成因解释。
_Avoid_: Root cause

**Abstention**:
拒答，指当关键帧或佐证数据不足以支撑结论时，明确声明证据不足而不猜测成因的 **Diagnosis** 结果。
_Avoid_: Unknown
