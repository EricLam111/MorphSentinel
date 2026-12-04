# Glossary Map

本项目融合印前三维物理风险预测与印中多帧视觉前兆监控，划分为两个有界上下文（Bounded Contexts）：

## Contexts

- [Pre-Print Mechanics](./backend/preprint/GLOSSARY.md)：在开始打印前评估三维零件在逐层成型过程中的热剥离、悬臂倾覆与无支撑悬垂风险，利用共形不确定性门控保障分布外几何零漏报，并指导零件朝向与机位摆放。
- [Live Print Monitoring](./backend/monitor/GLOSSARY.md)：在打印过程中结合摄像头多帧前兆持续性、打印机遥测数据与印前风险先验，在翻车不可挽救前发出低误报预警并执行安全暂停。

## Relationships

- **Pre-Print Mechanics → Live Print Monitoring**：印前上下文在完成几何与工艺评估后生成 **Print Risk Profile**（包含三维 **Hotspot**、高危层区间与防遮挡摆放朝向）；印中上下文将其消费并映射为 **Spatiotemporal Prior**，定向调节对应打印层与画面区域的前兆检测灵敏度及 **Diagnosis** 依据。
- **Pre-Print Mechanics ↔ Live Print Monitoring**：共享异常模式映射关系（**Thermal Peel Risk** 对应 `warping`，**Cantilever Deflection Risk** 对应 `part_shift` 与 `detachment`，**Unsupported Overhang** 对应 `spaghetti`）以及热床三维坐标系定义。
