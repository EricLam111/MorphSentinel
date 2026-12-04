# Pre-Print Mechanics

在三维打印启动前，根据待印几何与切片工艺设定评估成型期物理失效风险、量化代理模型不确定性并消除摄像头遮挡盲区的领域上下文。

## Language

### 几何与成型物理

**Print Model**:
待印模型，即准备置于热床上逐层堆叠成型的三维零件几何体。
_Avoid_: Bracket, CAD part, shape, sample

**Process Context**:
工艺上下文，即显著改变成型受力的打印设定集合，包括材料种类、层高、热床附着裙边（Brim）与支撑启用状态。
_Avoid_: Slicer config, G-code file, metadata

**Thermal Peel Risk**:
热剥离风险，指 **Print Model** 底部因材料冷却收缩力矩而在热床界面产生的翘起剥离倾向，是印中翘边前兆的物理成因。
_Avoid_: Von Mises stress, static yield, warping score

**Cantilever Deflection Risk**:
悬臂倾覆风险，指 **Print Model** 随打印高度增加在喷头水平拖拽力矩作用下相对于底面附着区发生摆动移位或整体脱落的倾向。
_Avoid_: Tip load stress, bending failure

**Unsupported Overhang**:
无支撑悬垂，指 **Print Model** 上超过材料自支撑临界角且未被 **Process Context** 中的支撑覆盖的悬空区域，是炒面失效的几何成因。
_Avoid_: Bad geometry, steep face

**Hotspot**:
高危失效点，指 **Print Model** 上 **Thermal Peel Risk**、**Cantilever Deflection Risk** 或 **Unsupported Overhang** 跨过安全阈值的局部三维区域及其对应的打印层区间。
_Avoid_: Stress concentration, weak point, failure node

### 不确定性与安全门控

**Raw Uncertainty**:
原始不确定度，指代理模型集成对同一 **Print Model** 风险预测结果的分歧程度，用于识别训练分布外的陌生几何。
_Avoid_: Variance, confidence score, standard deviation

**Calibration Set**:
校准集，指独立于代理模型训练之外的留出样本集，专门用于标定 **Conformal Upper Bound** 的有限样本覆盖分位数。
_Avoid_: Validation set, dev split

**Out-of-Distribution Set**:
分布外测试集，指拓扑形态或 **Process Context** 超出训练家族包络的陌生 **Print Model** 评估集合，用于验证 **Solver Escalation** 能否实现零 **Unsafe False Negative**。
_Avoid_: Edge cases, wild files, extreme test set

**Conformal Upper Bound**:
共形上界，指在代理模型风险点估计之上叠加经 **Calibration Set** 校准的不确定度宽度后得到的最坏情况风险上界。
_Avoid_: Error bar, safety margin, confidence interval

**Solver Escalation**:
求解器升级，指当 **Conformal Upper Bound** 触及风险阈值或不确定度宽度超出分布外门限时，自动将 **Print Model** 交由精确物理求解器重新计算的核验机制。
_Avoid_: Fallback, retry, alert

**Unsafe False Negative**:
危险漏报，指印前评估未触发 **Solver Escalation** 便将实际存在 **Hotspot** 的 **Print Model** 误判为安全的严重评估失误。
_Avoid_: Missed bug, hallucination, false safe

### 印前引导与交接

**Bed Calibration**:
热床标定，指建立三维热床坐标系与二维摄像头画面之间透视映射关系的参数集，用于计算 **Occlusion Zone** 并将三维 **Hotspot** 投射至监控画面。
_Avoid_: Camera matrix, homography, ArUco config

**Occlusion Zone**:
视觉盲区，指在当前零件摆放朝向与机位下被 **Print Model** 自身遮挡、导致印中单目摄像头无法观测的局部区域。
_Avoid_: Blind spot, hidden face

**Print Risk Profile**:
印前风险档案，指印前评估完成后导出的结构化先验清单，记录各 **Hotspot** 的三维位置、高危打印层区间、失效模式及消除 **Occlusion Zone** 后的摆放朝向，供印中监控消费。
_Avoid_: Stress map, output JSON, prediction report
