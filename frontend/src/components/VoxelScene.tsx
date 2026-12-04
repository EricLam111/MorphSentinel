import { useEffect, useMemo, useRef } from "react";
import { Canvas, useFrame } from "@react-three/fiber";
import { Grid, Html, Line, OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import { Hotspot, VoxelPayload } from "../api";

export type FieldMode = "peel" | "cant" | "overhang" | "layer_slice";

// Convert print bed coordinates (X right, Y back, Z up) -> Three.js (X right, Y up, Z towards viewer = -Y_bed)
function toThree([x, y, z]: [number, number, number]): [number, number, number] {
  return [x, z, -y];
}

function heatColor(val: number): THREE.Color {
  // Normalized risk index: 0..0.5 cool slate-blue -> 0.7..1.0 amber -> >1.2 molten coral
  const t = Math.max(0, Math.min(1, val / 1.35));
  const c = new THREE.Color();
  if (t < 0.45) {
    c.lerpColors(new THREE.Color("#26466D"), new THREE.Color("#0EA5E9"), t / 0.45);
  } else if (t < 0.75) {
    c.lerpColors(new THREE.Color("#0EA5E9"), new THREE.Color("#F59E0B"), (t - 0.45) / 0.30);
  } else {
    c.lerpColors(new THREE.Color("#F59E0B"), new THREE.Color("#F43F5E"), (t - 0.75) / 0.25);
  }
  return c;
}

function InstancedVoxels({
  voxels,
  mode,
  activeLayer,
}: {
  voxels: VoxelPayload;
  mode: FieldMode;
  activeLayer?: number;
}) {
  const meshRef = useRef<THREE.InstancedMesh>(null);
  const count = voxels.count;
  const dummy = useMemo(() => new THREE.Object3D(), []);

  useEffect(() => {
    const mesh = meshRef.current;
    if (!mesh || count === 0) return;
    const p = voxels.pitch_mm * 0.96;
    for (let i = 0; i < count; i++) {
      const x = voxels.centers[3 * i];
      const y = voxels.centers[3 * i + 1];
      const z = voxels.centers[3 * i + 2];
      const lyr = voxels.layer[i];
      const [tx, ty, tz] = toThree([x, y, z]);

      let scale = p;
      if (mode === "layer_slice" && activeLayer !== undefined) {
        if (lyr > activeLayer) {
          scale = p * 0.16; // unprinted upper ghost dots
        }
      }
      dummy.position.set(tx, ty, tz);
      dummy.scale.set(scale, scale, scale);
      dummy.updateMatrix();
      mesh.setMatrixAt(i, dummy.matrix);

      let col: THREE.Color;
      if (voxels.brim[i]) {
        col = new THREE.Color("#1E3A5F");
      } else if (voxels.support[i]) {
        col = new THREE.Color("#334155");
      } else if (mode === "layer_slice" && activeLayer !== undefined) {
        if (lyr > activeLayer) {
          col = new THREE.Color("#293240");
        } else if (Math.abs(lyr - activeLayer) <= 2) {
          col = new THREE.Color("#38BDF8");
        } else {
          const r = Math.max(voxels.peel[i], voxels.cant[i]);
          col = r >= 0.9 ? new THREE.Color("#F59E0B") : new THREE.Color("#475569");
        }
      } else if (mode === "overhang") {
        col = voxels.overhang[i] ? new THREE.Color("#F43F5E") : new THREE.Color("#2E3B4E");
      } else if (mode === "cant") {
        col = heatColor(voxels.cant[i]);
      } else {
        col = heatColor(voxels.peel[i]);
      }
      mesh.setColorAt(i, col);
    }
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
  }, [voxels, mode, activeLayer, count, dummy]);

  if (count === 0) return null;
  return (
    <instancedMesh ref={meshRef} args={[undefined, undefined, count]} key={count}>
      <boxGeometry args={[1, 1, 1]} />
      <meshStandardMaterial roughness={0.42} metalness={0.12} />
    </instancedMesh>
  );
}

function HotspotMarker({ hotspot, occluded }: { hotspot: Hotspot; occluded: boolean }) {
  const ringRef = useRef<THREE.Mesh>(null);
  const pos = toThree(hotspot.center_mm);
  useFrame(({ clock }) => {
    if (ringRef.current && occluded) {
      const s = 1 + 0.28 * Math.sin(clock.getElapsedTime() * 5.0);
      ringRef.current.scale.set(s, s, s);
    }
  });
  const color = occluded ? "#F43F5E" : hotspot.kind === "overhang" ? "#FB7185" : "#F59E0B";
  return (
    <group position={pos}>
      <mesh ref={ringRef}>
        <sphereGeometry args={[3.6, 18, 18]} />
        <meshBasicMaterial color={color} transparent opacity={occluded ? 0.85 : 0.65} />
      </mesh>
      <Html distanceFactor={190} style={{ pointerEvents: "none" }}>
        <div
          className={`px-1.5 py-0.5 rounded text-[11px] whitespace-nowrap border num ${
            occluded
              ? "bg-[#4C0519]/95 border-[#F43F5E] text-[#FECDD3]"
              : "bg-[#12161B]/90 border-[#F59E0B]/70 text-[#FDE68A]"
          }`}
        >
          {hotspot.id} {occluded ? "· 盲区遮挡" : `· L${hotspot.layer_start}-${hotspot.layer_end}`}
        </div>
      </Html>
    </group>
  );
}

function CameraFrustum({
  camPosMm,
  targetMm,
}: {
  camPosMm: [number, number, number];
  targetMm: [number, number, number];
}) {
  const c = toThree(camPosMm);
  const t = toThree(targetMm);
  // Shortened visual frustum rays from camera toward bed edge so it frames the plate cleanly
  const dir = new THREE.Vector3(t[0] - c[0], t[1] - c[1], t[2] - c[2]).normalize();
  const base = new THREE.Vector3(...c).addScaledVector(dir, 55);
  const w = 26;
  const h = 15;
  const corners: [number, number, number][] = [
    [base.x - w, base.y - h, base.z],
    [base.x + w, base.y - h, base.z],
    [base.x + w, base.y + h, base.z],
    [base.x - w, base.y + h, base.z],
  ];
  return (
    <group>
      <mesh position={c}>
        <boxGeometry args={[10, 7, 12]} />
        <meshStandardMaterial color="#0EA5E9" />
      </mesh>
      {corners.map((p, i) => (
        <Line key={i} points={[c, p]} color="#0EA5E9" lineWidth={1} transparent opacity={0.55} />
      ))}
      <Line points={[...corners, corners[0]]} color="#0EA5E9" lineWidth={1.2} transparent opacity={0.75} />
      <Html position={[c[0], c[1] + 10, c[2]]} distanceFactor={240} style={{ pointerEvents: "none" }}>
        <div className="px-1.5 py-0.5 rounded bg-[#0C4A6E]/90 border border-[#0EA5E9] text-[10px] text-[#E0F2FE] whitespace-nowrap">
          侧置相机视角 (-Y)
        </div>
      </Html>
    </group>
  );
}

export default function VoxelScene({
  voxels,
  hotspots = [],
  occluded = {},
  mode = "peel",
  activeLayer,
  cameraInfo,
  compact = false,
}: {
  voxels: VoxelPayload | null;
  hotspots?: Hotspot[];
  occluded?: Record<string, boolean>;
  mode?: FieldMode;
  activeLayer?: number;
  cameraInfo?: { position_mm: [number, number, number]; target_mm: [number, number, number] };
  compact?: boolean;
}) {
  return (
    <div className={`w-full ${compact ? "h-[250px]" : "h-[470px]"} bg-[#0E1217] rounded border border-[#26303D] relative overflow-hidden`}>
      <Canvas camera={{ position: compact ? [125, 95, 150] : [155, 115, 195], fov: 42, near: 1, far: 1200 }}>
        <color attach="background" args={["#0E1217"]} />
        <ambientLight intensity={0.65} />
        <directionalLight position={[120, 200, 140]} intensity={1.05} />
        <directionalLight position={[-100, 90, -120]} intensity={0.35} />

        {/* 256x256 mm Bambu PEI build plate */}
        <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -0.4, 0]}>
          <planeGeometry args={[256, 256]} />
          <meshStandardMaterial color="#181E26" roughness={0.85} metalness={0.2} />
        </mesh>
        <Grid
          position={[0, 0, 0]}
          args={[256, 256]}
          cellSize={16}
          cellThickness={0.5}
          cellColor="#25303E"
          sectionSize={64}
          sectionThickness={1}
          sectionColor="#334155"
          fadeDistance={420}
        />

        {voxels && <InstancedVoxels voxels={voxels} mode={mode} activeLayer={activeLayer} />}

        {mode !== "layer_slice" &&
          hotspots.map((h) => <HotspotMarker key={h.id} hotspot={h} occluded={Boolean(occluded[h.id])} />)}

        {!compact && cameraInfo && (
          <CameraFrustum camPosMm={cameraInfo.position_mm} targetMm={cameraInfo.target_mm} />
        )}

        <OrbitControls makeDefault target={[0, 22, 0]} maxPolarAngle={Math.PI / 2 - 0.02} />
      </Canvas>

      {!voxels && (
        <div className="absolute inset-0 flex items-center justify-center text-sm text-[#8B98A9] pointer-events-none">
          选择预设或上传 .stl / .3mf 模型以生成三维体素风险场
        </div>
      )}
    </div>
  );
}
