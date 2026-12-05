# MorphSentinel — Technical Evaluation, Product Critique & Pivot Report

**Date:** 2026-12-05  
**Repository:** `C:\Users\ericl\Documents\GitHub\MorphSentinel` (Commit `f777ce5`)  
**Scope:** End-to-end engineering assessment of the MorphCheck × PrintSentinel integration, honest competitive audit against Bambu Lab's native ecosystem, and recommended product pivot.

---

## 1. Executive Summary

From an **engineering and ML** standpoint, the MorphSentinel prototype met every technical target: the RTX 3060 5-model `VoxelGNN` ensemble + Normalized Split Conformal Gate achieved **`0 / 35` Out-of-Distribution (OOD) Unsafe False Negatives** at **`12.9×` CUDA speedup (`29.5 ms` vs `379.9 ms`)**, and the paired synthetic monitor ablation extended median precursor **Lead Time** from `77.0 s` to `117.6 s` at `0.00` FAPH across `54 / 54` passing automated tests.

From a **product and user-value** standpoint, however, hands-on testing of the workbench exposes a fundamental flaw: **the "Predict → Watch Camera → Pause" product loop is largely redundant with Bambu Lab's existing ecosystem (Bambu Studio + Bambu Handy / X1 AI) and fails to solve the real user pain point.**

- **Reactive camera pausing cannot save a warped print:** Once a corner visibly lifts off the bed, pausing only saves filament—not the part—and pausing remotely when the user cannot inspect the printer is disruptive rather than helpful.
- **Passive pre-print heatmaps duplicate slicer UX:** Although our 3D thermo-mechanical FEA + Conformal Uncertainty engine is far more rigorous than Bambu Studio's local geometric rules, stopping at a red heatmap with generic advice (*"enable Brim / Supports"*) delivers the exact same user-facing value as a built-in slicer warning.
- **Core takeaway:** The genuinely novel asset in this repository is the **fast, uncertainty-guaranteed 3D print-mechanics surrogate (`backend/preprint`)**. To become a genuinely useful product, it must pivot from **reactive camera alarms** to **proactive, physics-driven print prevention** (automatically modifying G-code speed/acceleration per layer, placing localized mouse-ears at high-peel corners, and optimizing print orientation for minimum mechanical stress).

---

## 2. Verified Technical Results (Commit `f777ce5`)

> **Validation Note:** All metrics below were measured on procedural voxel FEA datasets and perspective-aligned synthetic print sessions (`SYNTHETIC`). No real physical printer validation has been conducted, and synthetic reports remain hard-blocked from unlocking `Auto-Pause`.

### 2.1 Pre-Print 5-GNN Surrogate & Conformal Gate (`checkpoints/full`, RTX 3060)

Trained on `650` procedural in-distribution (ID) print models, calibrated on `200` held-out calibration samples ($\alpha = 0.02$, $q_{\text{peel}} = 1.5$, $q_{\text{cant}} = 1.5$), and evaluated on `150` ID test + `150` OOD stress-test models (`reports/preprint_benchmark.md`):

| Split | Samples (FEA Unsafe) | Uncalibrated Unsafe FNs | MorphCheck Conformal + FEA FNs | Escalation Rate | Surrogate Accuracy |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`id_test`** | 150 (29) | 2 / 29 | **0 / 29** | 56.7% | Peel MAE `0.051` ($R^2 = 0.969$); Cant MAE `0.130` ($R^2 = 0.906$) |
| **`ood`** | 150 (35) | **13 / 35** (37.1% missed) | **0 / 35 (100% caught)** | 88.7% | `ood_tower` 14/14, `mushroom` 16/16, `ood_thin_box` 17/17, `t_shape` 19/19 escalated |

- **Inference Latency (RTX 3060 CUDA, batch 1 median):** `29.5 ms` (5-GNN ensemble) vs `379.9 ms` (voxel FEA) → **`12.9×` speedup** on non-escalated designs.
- **API Verification (`checkpoints/full` loaded locally):**
  - `safe_bracket` → `source = gnn`, `fea_ms = 0` (fast-path approved).
  - `abs_warp_box` → `source = fea` (`peel_upper_bound_crossed`, `peel_uncertainty_exceeded`).
  - `ood_mushroom` → `source = fea` (all 4 conformal bounds/uncertainty triggers fired).

### 2.2 Live Monitor Spatiotemporal Prior Ablation (`reports/eval_20261205_164924.md`)

Evaluated across `9` frozen held-out paired synthetic sessions:

| Ablation Config | FAPH | False Alarms | Failure Recall | Median Lead Time (s) | Median Detection Latency (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`full` (Pre-Print Prior + Vision + Telemetry)** | **0.00** | **0** | **0.86** | **117.6** | **1.5** |
| `vision_telemetry` (No Pre-Print Prior) | 0.00 | 0 | 0.86 | 77.0 | 49.7 |
| `vision_only` | 0.00 | 0 | 0.86 | 77.0 | 49.7 |
| `single_frame` | 7.40 | 4 | 0.86 | 78.5 | 48.2 |

- `subtle_hotspot_warp`: Lead Time improved from `74.4 s` → `122.4 s` (`+48.0 s`) with `0` false alarms.
- `occluded_unrotated` vs `occluded_rotated`: Recall improved from `0.00` (occluded) → `1.00` (`117.6 s` Lead Time) after applying recommended orientation.
- `dirty_bed_safe_cube`: Identical `1.00` recall and `109.2 s` Lead Time (baseline safety net intact).
- **Automated Test Suite:** `54 passed` (`pytest tests -q`), frontend production bundle built cleanly (`vite build`).

---

## 3. Product Critique & Competitive Reality Check vs. Bambu Lab

| Capability in MorphSentinel | Bambu Lab Native Ecosystem (Studio / Handy / X1 AI) | Honest Product Verdict |
| :--- | :--- | :--- |
| **Camera Failure Alert & Pause** | Native AI spaghetti detection + LiDAR first-layer scan + Bambu Handy push notifications; Obico / OctoEverywhere for third-party printers. | **Commoditized & Reactive.** Pausing after warping starts cannot un-warp the part; remote pause alerts without clear physical visibility frustrate users. |
| **Overhang & Small-Bed Warnings** | Bambu Studio natively highlights >45° overhangs and pops up *"floating regions / add brim / add supports"* before slicing. | **Redundant UX.** Even though our voxel FEA is physically deeper, outputting the same *"enable Brim / Supports"* suggestion gives no visible product differentiation. |
| **3D Thermo-Mechanical FEA + Conformal Gate (`29.5 ms`, `0` OOD FNs)** | **Not present** in Bambu Studio, OrcaSlicer, or PrusaSlicer (slicers only use local geometric rules, never volumetric stress/deflection PDEs or calibrated OOD uncertainty). | **Genuinely Novel Technical Core—Currently Underutilized.** Wasted when used only to lower a camera threshold instead of fixing the print plan. |

---

## 4. Root-Cause Diagnosis

1. **"Predict & Stop" is the wrong user goal:** Users do not want their printer stopped mid-job for an unclear reason; they want the print to **succeed without stopping**.
2. **Camera monitoring adds high complexity for low differentiation:** Competing against built-in printer vision with an external USB camera + manual 4-point bed calibration creates setup friction while remaining fundamentally reactive.
3. **Pre-print physics stopped one step too early:** Identifying *where* thermal peel or cantilever wobble will happen is only half the solution; **preventing it automatically in geometry/G-code** is what makes the prediction actionable.

---

## 5. Concrete Pivot Blueprint: Proactive Print Prevention

Drop the reactive camera-pause dashboard as the primary product and turn the `29.5 ms` uncertainty-guaranteed physics engine into a **Pre-Print Auto-Remediation & G-Code Optimizer**:

- **Pillar A — Physics-Driven Per-Layer G-Code Throttling (`part_shift` / `detachment`):**
  When `Cantilever Deflection Risk` crosses threshold on layers `[L_start, L_end]`, automatically patch the sliced `.gcode` (using `M204` acceleration and `M220` speed factor) **strictly within those unstable Z-layers** to reduce nozzle drag force below the overturning threshold while keeping the rest of the print at full speed.
- **Pillar B — Localized Corner Mouse-Ears (`warping`):**
  Instead of recommending a wasteful full-perimeter brim, use the exact `Thermal Peel Risk` hotspot coordinates `(x, y, z=0)` to generate **localized sacrificial mouse-ear discs** *only* on corners where peel index $\ge 1.0$, then re-run the `29.5 ms` surrogate in a closed loop to verify peak peel drops below `1.0`.
- **Pillar C — Stress-Minimizing 3D Build Orientation Search:**
  Repurpose orientation search from "camera visibility" to **3D build orientation optimization** (jointly minimizing `peak_peel`, `peak_cant`, and `Unsupported Overhang` volume), backed by conformal `Solver Escalation` so the optimizer never selects a hallucinated "false-safe" orientation.

---

## 6. Keep / Cut / Upgrade Matrix

| Component | Decision | Rationale |
| :--- | :---: | :--- |
| `backend/preprint/` (`voxelizer`, `fea_solver`, `gnn_ensemble`, `conformal`) | **KEEP & EXPAND** | Proven `0 / 35` OOD false negatives, $R^2 = 0.969$ / `0.906`, `12.9×` CUDA speedup. This is the real IP. |
| `backend/preprint/visibility.py` (camera occlusion & 4-point bed PnP) | **CUT / ARCHIVE** | Only needed for single-camera monitoring; unnecessary once moving to proactive pre-print prevention. |
| `backend/monitor/` (reactive camera watcher, USB/MQTT pause loop) | **CUT / ARCHIVE** | Duplicates Bambu Lab / Obico and cannot prevent warping once visually detected. |
| `frontend` Tab 1 (`PreprintTab` + Three.js `VoxelScene`) | **UPGRADE** | Evolve from passive heatmap viewer into a **"Before vs. After Auto-Fix"** workbench showing stress reduction and downloadable patched `.gcode` / `.3mf` + mouse-ear STL. |
| New Module: `backend/preprint/remediate.py` | **BUILD NEXT** | Generates localized mouse-ear geometry, per-layer `M204`/`M220` G-code patches, and closed-loop before/after FEA verification. |
