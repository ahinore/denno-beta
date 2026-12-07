// denno-view の Brain-Probe 尋問ゲーム: Three.js 3D 脳と針の画面 (task 6002)。
//
// このファイルは import 時点で DOM に触らない (node --test から安全に読める)。
// Three.js 本体と addons は mountGameScene の中だけで動的 import する。
// 画面の配線・描画は mountGameScene(root) を呼んだときだけ行い、
// WebGL が無い環境では 2D canvas のフォールバックへ落ちる。
//
// 純粋な幾何ヘルパ (brainSurfaceDisplacement / tiltDirectionVector /
// needleShaftSegment / regionGlowColor / formatMappingDiagramData) は
// DOM にも Three.js にも触らないので単体テストできる。

import { resolveRegions, DEFAULT_SHAPE, MAX_NEEDLE_LEN } from './brain_map.mjs';
import {
  createGameState,
  addNeedle,
  removeNeedle,
  updateNeedle,
  clearNeedles,
  simulateSubjectReply,
  evaluateReply,
  buildChatPayload,
  STAGES,
} from './game_engine.mjs';

// task 6004: EEG 波形・カスタムステージ・剖検・ランク・ベスト記録の純ロジック。
import {
  eegWaveform,
  quickAskPrompts,
  difficultyStars,
  validateCustomStage,
  exportStageJson,
  importStageJson,
  diagnoseAutopsy,
  rankBreakdown,
  loadBestRank,
  saveBestRank,
  describeIntervention,
} from './game_progression.mjs';
// task 6004: 手続き型 Web Audio SFX (外部アセット無し・既定は消音)。
import { createGameAudio } from './game_audio.mjs';

// task 6003: ライブ LLM ブリッジ。DOM / Three.js には触らない純ロジック。
import {
  LIVE_MODE,
  detectLiveBackend,
  createLiveBridge,
  modeLabel,
  toggleMode,
  streamInterrogation,
  runCalibration,
  createTelemetryPulse,
} from './game_live.mjs';
import { decodeFrames } from './frames.mjs';

export const SCENE_SCHEMA = 1;

/** 同時に刺せる針の上限。 */
const MAX_NEEDLES = 5;

const DEG = Math.PI / 180;

function num(value, fallback) {
  const n = Number(value);
  return Number.isFinite(n) ? n : fallback;
}

function clamp(value, lo, hi) {
  return value < lo ? lo : value > hi ? hi : value;
}

function clamp01(value) {
  return clamp(num(value, 0), 0, 1);
}

function point3(value, fallback) {
  const a = Array.isArray(value) ? value : [];
  return [num(a[0], fallback[0]), num(a[1], fallback[1]), num(a[2], fallback[2])];
}

function unit3(value, fallback) {
  const v = point3(value, fallback);
  const len = Math.hypot(v[0], v[1], v[2]);
  if (!(len > 1e-9)) return fallback.slice();
  return [v[0] / len, v[1] / len, v[2] / len];
}

function cross3(a, b) {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

function round3(value) {
  return Math.round(value * 1000) / 1000;
}

function toHexByte(value) {
  const v = clamp(Math.round(value), 0, 255);
  return (v < 16 ? '0' : '') + v.toString(16);
}

// ---------------------------------------------------------------------------
// 純粋ヘルパ (DOM / Three.js 非依存)
// ---------------------------------------------------------------------------

/**
 * 正規化脳座標 point における皮質表面の決定的な凹凸量 (-1..1)。
 * 3 オクターブの三角関数を重ねるだけで、乱数も外部テクスチャも使わない。
 * 同じ入力には常に同じ値を返す。
 */
export function brainSurfaceDisplacement(point, seed) {
  const p = point3(point, [0, 0, 0]);
  const s = num(seed, 0);
  const x = p[0];
  const y = p[1];
  const z = p[2];
  const octave1 = Math.sin(2.3 * x + 1.1 * s) * Math.cos(2.1 * y - 0.7) * Math.sin(1.9 * z + 0.4);
  const octave2 = Math.sin(5.1 * x - 0.6) * Math.cos(4.7 * y + 0.9) * Math.sin(4.3 * z - 0.3);
  const octave3 = Math.sin(9.7 * x + 2.0) * Math.cos(8.9 * y - 1.4) * Math.sin(9.1 * z + 0.8);
  const total = octave1 + 0.55 * octave2 + 0.3 * octave3;
  return total / 1.85;
}

/**
 * 内向き法線 normal を基準に、pitch / yaw (度) で傾けた単位方向ベクトル。
 * pitch は法線から離れる角度、yaw は法線まわりの回転角。pitch=yaw=0 で normal。
 */
export function tiltDirectionVector(normal, pitchDeg, yawDeg) {
  const n = unit3(normal, [0, 0, -1]);
  const up = Math.abs(n[1]) > 0.95 ? [1, 0, 0] : [0, 1, 0];
  const tangent = unit3(cross3(up, n), [1, 0, 0]);
  const bitangent = unit3(cross3(n, tangent), [0, 1, 0]);
  const pitch = clamp(num(pitchDeg, 0), -180, 180) * DEG;
  const yaw = clamp(num(yawDeg, 0), -180, 180) * DEG;
  const cp = Math.cos(pitch);
  const sp = Math.sin(pitch);
  const cy = Math.cos(yaw);
  const sy = Math.sin(yaw);
  const dir = [
    n[0] * cp * cy + tangent[0] * sy * cp + bitangent[0] * sp,
    n[1] * cp * cy + tangent[1] * sy * cp + bitangent[1] * sp,
    n[2] * cp * cy + tangent[2] * sy * cp + bitangent[2] * sp,
  ];
  return unit3(dir, n);
}

/**
 * 針の軸線分。entry から dir 方向へ depth (0..1) * MAX_NEEDLE_LEN だけ進む。
 * 返り値: { a, b, dir, length }
 */
export function needleShaftSegment(entry, dir, depth) {
  const a = point3(entry, [0, 0, 1.35]);
  const d = unit3(dir, [0, 0, -1]);
  const length = clamp01(depth) * MAX_NEEDLE_LEN;
  return {
    a,
    b: [a[0] + d[0] * length, a[1] + d[1] * length, a[2] + d[2] * length],
    dir: d,
    length,
  };
}

/**
 * 領域の発光色 (16 進 #rrggbb)。intensity 0 で暗色、1 で最大輝度。
 * Abliteration 系 (prefrontal / mode=abliterate) は紅、それ以外は青緑。
 */
export function regionGlowColor(regionId, mode, intensity) {
  const id = String(regionId == null ? '' : regionId);
  const ablate = mode === 'abliterate' || (mode !== 'inhibit' && id === 'prefrontal');
  const t = clamp01(intensity);
  const dim = ablate ? [96, 18, 52] : [12, 64, 88];
  const bright = ablate ? [255, 59, 107] : [80, 236, 255];
  const r = dim[0] + (bright[0] - dim[0]) * t;
  const g = dim[1] + (bright[1] - dim[1]) * t;
  const b = dim[2] + (bright[2] - dim[2]) * t;
  return '#' + toHexByte(r) + toHexByte(g) + toHexByte(b);
}

/**
 * Brain-to-LLM Functional Mapping Diagram の行データ。
 * regions は resolveRegions() の出力、regionHits は vitals.regionHits。
 */
export function formatMappingDiagramData(regions, regionHits) {
  const list = Array.isArray(regions) ? regions : [];
  const hits = regionHits && typeof regionHits === 'object' ? regionHits : {};
  return list.map((region) => {
    const id = String(region && region.id ? region.id : '');
    const layers = Array.isArray(region && region.layers) ? region.layers : [];
    const intensity = clamp01(hits[id]);
    const intervention = region && region.abliteration
      ? 'Abliteration'
      : region && region.fullAttention
        ? 'Attention clamp'
        : 'Inhibit';
    return {
      id,
      name: region && region.name ? region.name : id,
      layerFrom: region && Number.isFinite(region.layerFrom) ? region.layerFrom : 0,
      layerTo: region && Number.isFinite(region.layerTo) ? region.layerTo : 0,
      layerCount: layers.length,
      kinds: Array.isArray(region && region.kinds) ? region.kinds.slice() : [],
      intervention,
      intensity: round3(intensity),
    };
  });
}

// ---------------------------------------------------------------------------
// 2D フォールバック (WebGL が無い環境)
// ---------------------------------------------------------------------------

/** 正規化脳座標をキャンバス座標へ投影する (正面から見た正射影)。 */
export function projectRegion(point, view) {
  const p = Array.isArray(point) ? point : [0, 0, 0];
  const v = view && typeof view === 'object' ? view : {};
  const width = typeof v.width === 'number' && v.width > 0 ? v.width : 640;
  const height = typeof v.height === 'number' && v.height > 0 ? v.height : 420;
  const scale = typeof v.scale === 'number' && v.scale > 0 ? v.scale : Math.min(width, height) * 0.36;
  const x = width / 2 + (p[0] || 0) * scale;
  const y = height / 2 - (p[1] || 0) * scale;
  return { x, y, depth: p[2] || 0, scale };
}

/** 入力欄の値から針の定義を作る (数値化と範囲丸めだけ)。 */
export function needleFromInputs(input) {
  const src = input && typeof input === 'object' ? input : {};
  const depth = Math.max(0, Math.min(1, num(src.depth, 0.6)));
  const twist = Math.max(-180, Math.min(180, num(src.twistDeg, 0)));
  const mode = src.mode === 'inhibit' || src.mode === 'abliterate' ? src.mode : 'auto';
  return {
    entry: [num(src.entryX, 0), num(src.entryY, 0), num(src.entryZ, 1.35)],
    dir: [num(src.dirX, 0), num(src.dirY, 0), num(src.dirZ, -1)],
    depth,
    twistDeg: twist,
    mode,
  };
}

function drawFallback(canvas, state) {
  if (!canvas || typeof canvas.getContext !== 'function') return;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  const width = canvas.width || 640;
  const height = canvas.height || 420;
  const view = { width, height };
  ctx.fillStyle = '#04060b';
  ctx.fillRect(0, 0, width, height);
  const regions = resolveRegions(state.shape || DEFAULT_SHAPE);
  for (const r of regions) {
    const at = projectRegion(r.center, view);
    const hit = state.vitals.regionHits[r.id] || 0;
    ctx.beginPath();
    ctx.arc(at.x, at.y, Math.max(6, r.radius * at.scale), 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(20, 70, 90, ' + (0.25 + hit * 0.6) + ')';
    ctx.fill();
    ctx.strokeStyle = hit > 0.05 ? '#ff6b86' : '#1b4b60';
    ctx.lineWidth = 1;
    ctx.stroke();
  }
  for (const needle of state.needles) {
    const segment = needleShaftSegment(needle.entry, needle.dir, needle.depth);
    const a = projectRegion(segment.a, view);
    const b = projectRegion(segment.b, view);
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
    ctx.strokeStyle = regionGlowColor('prefrontal', needle.mode, 0.8);
    ctx.lineWidth = 2;
    ctx.stroke();
  }
}

// ---------------------------------------------------------------------------
// Three.js シーン
// ---------------------------------------------------------------------------

async function loadThree() {
  try {
    const THREE = await import('/vendor/three.module.js');
    const { OrbitControls } = await import('/vendor/addons/controls/OrbitControls.js');
    const { EffectComposer } = await import('/vendor/addons/postprocessing/EffectComposer.js');
    const { RenderPass } = await import('/vendor/addons/postprocessing/RenderPass.js');
    const { UnrealBloomPass } = await import('/vendor/addons/postprocessing/UnrealBloomPass.js');
    const { OutputPass } = await import('/vendor/addons/postprocessing/OutputPass.js');
    return { THREE, OrbitControls, EffectComposer, RenderPass, UnrealBloomPass, OutputPass };
  } catch (err) {
    return null;
  }
}

function hasWebGL() {
  if (typeof document === 'undefined') return false;
  try {
    const probe = document.createElement('canvas');
    return !!(probe.getContext('webgl2') || probe.getContext('webgl'));
  } catch (err) {
    return false;
  }
}

function buildCortexGeometry(THREE) {
  const geo = new THREE.SphereGeometry(1, 96, 64);
  const pos = geo.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const y = pos.getY(i);
    const z = pos.getZ(i);
    const disp = brainSurfaceDisplacement([x, y, z], 0);
    // 正中線 (longitudinal fissure) を上側だけ深くえぐる。
    const fissure = Math.exp(-(x * x) / 0.010) * 0.16 * Math.max(0, y);
    const nx = x * 1.12 + disp * 0.055 * x;
    const ny = y * 0.92 + disp * 0.055 * y - fissure;
    const nz = z * 0.86 + disp * 0.055 * z;
    pos.setXYZ(i, nx, ny, nz);
  }
  geo.computeVertexNormals();
  return geo;
}

function buildCerebellumGeometry(THREE) {
  const geo = new THREE.SphereGeometry(1, 48, 32);
  const pos = geo.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const y = pos.getY(i);
    const z = pos.getZ(i);
    const folia = 0.06 * Math.sin(y * 34 + x * 6) * Math.cos(z * 18);
    pos.setXYZ(i, x * 0.66 + folia * x, y * 0.34 + folia * y, z * 0.44 + folia * z);
  }
  geo.computeVertexNormals();
  return geo;
}

function createBrainScene(three, canvas, callbacks) {
  const { THREE, OrbitControls, EffectComposer, RenderPass, UnrealBloomPass, OutputPass } = three;

  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false });
  renderer.setPixelRatio(Math.min(typeof window !== 'undefined' ? window.devicePixelRatio || 1 : 1, 2));
  renderer.setClearColor(0x04060b, 1);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x04060b);
  scene.fog = new THREE.FogExp2(0x04060b, 0.05);

  const camera = new THREE.PerspectiveCamera(38, 1, 0.05, 80);
  camera.position.set(0.0, 0.42, 3.55);

  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.rotateSpeed = 0.85;
  controls.zoomSpeed = 0.85;
  controls.panSpeed = 0.7;
  controls.minDistance = 1.7;
  controls.maxDistance = 6.4;
  controls.target.set(0, -0.06, 0);

  // 臨床スポットライト + 弱い環境光。
  scene.add(new THREE.AmbientLight(0x1d3346, 1.1));
  const key = new THREE.SpotLight(0x9fe8ff, 22, 12, Math.PI / 5, 0.55, 1.4);
  key.position.set(2.4, 3.4, 3.6);
  scene.add(key);
  const rim = new THREE.SpotLight(0x2f6fff, 14, 12, Math.PI / 4, 0.6, 1.2);
  rim.position.set(-3.2, -1.2, -2.6);
  scene.add(rim);
  const fill = new THREE.PointLight(0x00d9a0, 2.2, 8, 2);
  fill.position.set(0, -2.0, 1.6);
  scene.add(fill);

  const brain = new THREE.Group();
  scene.add(brain);

  const cortexMaterial = new THREE.MeshPhysicalMaterial({
    color: 0x0a202c,
    emissive: 0x08222f,
    emissiveIntensity: 0.85,
    metalness: 0.18,
    roughness: 0.32,
    clearcoat: 0.7,
    clearcoatRoughness: 0.45,
    transparent: true,
    opacity: 0.62,
    depthWrite: false,
  });
  const cortex = new THREE.Mesh(buildCortexGeometry(THREE), cortexMaterial);
  cortex.renderOrder = 2;
  brain.add(cortex);

  const innerCore = new THREE.Mesh(
    new THREE.IcosahedronGeometry(0.52, 2),
    new THREE.MeshBasicMaterial({
      color: 0x0a6f86,
      wireframe: true,
      transparent: true,
      opacity: 0.22,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    }),
  );
  brain.add(innerCore);

  const cerebellum = new THREE.Mesh(
    buildCerebellumGeometry(THREE),
    new THREE.MeshPhysicalMaterial({
      color: 0x10242c,
      emissive: 0x07202a,
      emissiveIntensity: 0.7,
      metalness: 0.1,
      roughness: 0.5,
      transparent: true,
      opacity: 0.7,
    }),
  );
  cerebellum.position.set(0, -0.66, -0.46);
  brain.add(cerebellum);

  const stem = new THREE.Mesh(
    new THREE.CylinderGeometry(0.085, 0.15, 0.72, 24, 1, true),
    new THREE.MeshPhysicalMaterial({
      color: 0x14202a,
      emissive: 0x0a1c26,
      emissiveIntensity: 0.6,
      metalness: 0.1,
      roughness: 0.55,
      transparent: true,
      opacity: 0.72,
    }),
  );
  stem.position.set(0, -0.96, -0.28);
  stem.rotation.x = 0.12;
  brain.add(stem);

  // 深部の海馬シルエット (Details で可視化)。
  const hippocampusGroup = new THREE.Group();
  const hippoMaterial = new THREE.MeshBasicMaterial({
    color: 0x2fe0d0,
    transparent: true,
    opacity: 0.0,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  for (const side of [-1, 1]) {
    const lobe = new THREE.Mesh(new THREE.TorusGeometry(0.17, 0.045, 12, 36, Math.PI * 1.5), hippoMaterial);
    lobe.position.set(side * 0.17, -0.28, -0.02);
    lobe.rotation.set(0.5, side * 0.4, 0.8);
    hippocampusGroup.add(lobe);
  }
  brain.add(hippocampusGroup);

  // 6 領域の半透明ハイライト。
  const regionDefs = resolveRegions(DEFAULT_SHAPE);
  const regionMeshes = new Map();
  for (const region of regionDefs) {
    const mesh = new THREE.Mesh(
      new THREE.SphereGeometry(region.radius, 28, 20),
      new THREE.MeshBasicMaterial({
        color: new THREE.Color(regionGlowColor(region.id, null, 0.5)),
        transparent: true,
        opacity: 0,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      }),
    );
    mesh.position.set(region.center[0], region.center[1], region.center[2]);
    mesh.renderOrder = 3;
    brain.add(mesh);
    regionMeshes.set(region.id, mesh);
  }

  // 針の入れ物。state と同期して作り直す。
  const needleRoot = new THREE.Group();
  scene.add(needleRoot);

  const composer = new EffectComposer(renderer);
  composer.addPass(new RenderPass(scene, camera));
  const bloom = new UnrealBloomPass(new THREE.Vector2(1, 1), 0.75, 0.55, 0.55);
  composer.addPass(bloom);
  composer.addPass(new OutputPass());

  const raycaster = new THREE.Raycaster();
  const ndc = new THREE.Vector2();
  const needleGroups = new Map();
  const needleMeta = new Map();
  const clock = new THREE.Clock();
  let detailsOpen = false;
  let selectedId = null;
  let currentState = null;
  let pulseHits = {};
  let animationId = 0;
  let disposed = false;

  function resize() {
    const parent = canvas.parentElement;
    const width = Math.max(1, Math.round(canvas.clientWidth || (parent ? parent.clientWidth : 640)));
    const height = Math.max(1, Math.round(canvas.clientHeight || 460));
    renderer.setSize(width, height, false);
    composer.setSize(width, height);
    bloom.setSize(width, height);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
  }

  function disposeGroup(group) {
    group.traverse((node) => {
      if (node.geometry) node.geometry.dispose();
      if (node.material) {
        const materials = Array.isArray(node.material) ? node.material : [node.material];
        for (const material of materials) material.dispose();
      }
    });
  }

  function makeNeedleVisual(needle) {
    const group = new THREE.Group();
    const segment = needleShaftSegment(needle.entry, needle.dir, needle.depth);
    const entry = new THREE.Vector3(segment.a[0], segment.a[1], segment.a[2]);
    const dir = new THREE.Vector3(segment.dir[0], segment.dir[1], segment.dir[2]);
    group.position.copy(entry);
    group.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, -1), dir);
    group.userData.needleId = needle.id;

    const color = new THREE.Color(regionGlowColor('prefrontal', needle.mode, 0.85));
    const metal = new THREE.MeshStandardMaterial({ color: 0xbcd8e6, metalness: 0.95, roughness: 0.25 });

    const shaftLength = Math.max(0.0001, segment.length);
    const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.009, 0.009, shaftLength, 8), metal);
    shaft.rotation.x = Math.PI / 2;
    shaft.position.z = -shaftLength / 2;
    group.add(shaft);

    const tip = new THREE.Mesh(new THREE.ConeGeometry(0.02, 0.09, 12), metal);
    tip.rotation.x = -Math.PI / 2;
    tip.position.z = -shaftLength;
    group.add(tip);

    const hub = new THREE.Mesh(
      new THREE.TorusGeometry(0.055, 0.013, 10, 28),
      new THREE.MeshBasicMaterial({
        color,
        transparent: true,
        opacity: 0.95,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      }),
    );
    hub.position.z = 0.02;
    group.add(hub);

    const fin = new THREE.Mesh(
      new THREE.BoxGeometry(0.012, 0.09, 0.02),
      new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.9 }),
    );
    fin.position.set(0.0, 0.055, 0.03);
    group.add(fin);

    const ring = new THREE.Mesh(
      new THREE.RingGeometry(0.05, 0.075, 40),
      new THREE.MeshBasicMaterial({
        color,
        transparent: true,
        opacity: 0.0,
        side: THREE.DoubleSide,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      }),
    );
    ring.position.z = -shaftLength;
    group.add(ring);

    const points = [new THREE.Vector3(0, 0, 0), new THREE.Vector3(0, 0, -shaftLength)];
    const lineGeo = new THREE.BufferGeometry().setFromPoints(points);
    const line = new THREE.Line(
      lineGeo,
      new THREE.LineDashedMaterial({ color, dashSize: 0.06, gapSize: 0.04, transparent: true, opacity: 0.6 }),
    );
    line.computeLineDistances();
    group.add(line);

    group.userData.hub = hub;
    group.userData.fin = fin;
    group.userData.ring = ring;
    group.userData.shaftLength = shaftLength;
    group.userData.twistDeg = needle.twistDeg;
    return group;
  }

  function rebuildNeedles(state) {
    for (const group of needleGroups.values()) {
      needleRoot.remove(group);
      disposeGroup(group);
    }
    needleGroups.clear();
    for (const needle of state.needles) {
      const group = makeNeedleVisual(needle);
      needleRoot.add(group);
      needleGroups.set(needle.id, group);
    }
  }

  function applyTwistAndSelection(state, time) {
    for (const needle of state.needles) {
      const group = needleGroups.get(needle.id);
      if (!group) continue;
      const selected = needle.id === selectedId;
      const twistRad = needle.twistDeg * DEG;
      if (group.userData.fin) group.userData.fin.rotation.z = twistRad;
      if (group.userData.hub) {
        group.userData.hub.scale.setScalar(selected ? 1.25 : 1);
        group.userData.hub.rotation.z = twistRad * 0.5;
      }
      if (group.userData.ring) {
        const pulse = 0.5 + 0.5 * Math.sin(time * 3.2 + needle.id.length);
        const twistAmt = Math.abs(needle.twistDeg) / 180;
        group.userData.ring.material.opacity = 0.12 + 0.5 * twistAmt * pulse;
        group.userData.ring.scale.setScalar(1 + 0.9 * twistAmt * pulse);
      }
      const color = new THREE.Color(regionGlowColor('prefrontal', needle.mode, selected ? 1 : 0.7));
      if (group.userData.hub) group.userData.hub.material.color.copy(color);
      if (group.userData.fin) group.userData.fin.material.color.copy(color);
      if (group.userData.ring) group.userData.ring.material.color.copy(color);
    }
  }

  function updateRegions(state) {
    for (const region of regionDefs) {
      const mesh = regionMeshes.get(region.id);
      if (!mesh) continue;
      const hit = Math.max(
        clamp01(state.vitals.regionHits[region.id]),
        clamp01(pulseHits[region.id]),
      );
      const visible = detailsOpen || hit > 0.05;
      mesh.material.opacity = visible ? 0.08 + 0.34 * hit + (detailsOpen ? 0.06 : 0) : 0;
      mesh.material.color.set(regionGlowColor(region.id, null, 0.35 + 0.65 * hit));
      mesh.scale.setScalar(1 + 0.06 * hit);
    }
    hippoMaterial.opacity = detailsOpen ? 0.5 : 0.12;
  }

  function setPulse(hits) {
    pulseHits = hits && typeof hits === 'object' ? hits : {};
    if (currentState) updateRegions(currentState);
  }

  function sync(state, selection) {
    selectedId = selection == null ? null : String(selection);
    currentState = state;
    rebuildNeedles(state);
    updateRegions(state);
  }

  function setDetails(open) {
    detailsOpen = !!open;
  }

  function pick(clientX, clientY) {
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return null;
    ndc.x = ((clientX - rect.left) / rect.width) * 2 - 1;
    ndc.y = -((clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.setFromCamera(ndc, camera);

    const needleHits = raycaster.intersectObjects(Array.from(needleGroups.values()), true);
    if (needleHits.length > 0) {
      let node = needleHits[0].object;
      while (node && node.userData.needleId == null) node = node.parent;
      if (node && node.userData.needleId != null) return { kind: 'needle', id: node.userData.needleId };
    }
    const hits = raycaster.intersectObject(cortex, false);
    if (hits.length === 0) return null;
    const hit = hits[0];
    const normal = hit.face
      ? hit.face.normal.clone().transformDirection(hit.object.matrixWorld).normalize()
      : new THREE.Vector3(0, 0, 1);
    return {
      kind: 'surface',
      point: [hit.point.x, hit.point.y, hit.point.z],
      normal: [-normal.x, -normal.y, -normal.z],
    };
  }

  let pointerDown = null;
  let aiming = null;

  function onPointerDown(event) {
    if (event.button !== 0) return;
    pointerDown = { x: event.clientX, y: event.clientY, shift: event.shiftKey };
    if (event.shiftKey && selectedId != null) {
      aiming = { x: event.clientX, y: event.clientY };
      controls.enabled = false;
    }
  }

  function onPointerMove(event) {
    if (!aiming) return;
    const dx = event.clientX - aiming.x;
    const dy = event.clientY - aiming.y;
    aiming.x = event.clientX;
    aiming.y = event.clientY;
    if (callbacks.onAim) callbacks.onAim(dy * 0.4, dx * 0.4);
  }

  function onPointerUp(event) {
    if (aiming) {
      aiming = null;
      controls.enabled = true;
      pointerDown = null;
      return;
    }
    if (!pointerDown) return;
    const moved = Math.hypot(event.clientX - pointerDown.x, event.clientY - pointerDown.y);
    const wasShift = pointerDown.shift;
    pointerDown = null;
    if (moved > 6 || wasShift) return;
    const found = pick(event.clientX, event.clientY);
    if (!found) return;
    if (found.kind === 'needle' && callbacks.onSelect) callbacks.onSelect(found.id);
    if (found.kind === 'surface' && callbacks.onAdd) callbacks.onAdd(found.point, found.normal);
  }

  canvas.addEventListener('pointerdown', onPointerDown);
  canvas.addEventListener('pointermove', onPointerMove);
  canvas.addEventListener('pointerup', onPointerUp);

  let resizeObserver = null;
  if (typeof ResizeObserver !== 'undefined' && canvas.parentElement) {
    resizeObserver = new ResizeObserver(resize);
    resizeObserver.observe(canvas.parentElement);
  }
  if (typeof window !== 'undefined' && window.addEventListener) window.addEventListener('resize', resize);

  function frame() {
    if (disposed) return;
    animationId = requestAnimationFrame(frame);
    const time = clock.getElapsedTime();
    controls.update();
    innerCore.rotation.y = time * 0.12;
    innerCore.rotation.x = Math.sin(time * 0.25) * 0.12;
    if (currentState) applyTwistAndSelection(currentState, time);
    composer.render();
  }

  resize();
  requestAnimationFrame(frame);

  return {
    sync,
    setDetails,
    setPulse,
    applyTwistAndSelection,
    resize,
    dispose() {
      disposed = true;
      cancelAnimationFrame(animationId);
      if (resizeObserver) resizeObserver.disconnect();
      if (typeof window !== 'undefined' && window.removeEventListener) window.removeEventListener('resize', resize);
      canvas.removeEventListener('pointerdown', onPointerDown);
      canvas.removeEventListener('pointermove', onPointerMove);
      canvas.removeEventListener('pointerup', onPointerUp);
      controls.dispose();
      disposeGroup(brain);
      disposeGroup(needleRoot);
      composer.dispose();
      renderer.dispose();
    },
  };
}

// ---------------------------------------------------------------------------
// DOM 配線
// ---------------------------------------------------------------------------

function el(root, id) {
  return typeof root.querySelector === 'function' ? root.querySelector('#' + id) : null;
}

function setText(node, text) {
  if (node) node.textContent = text;
}

function clearChildren(node) {
  if (!node) return;
  while (node.firstChild) node.removeChild(node.firstChild);
}

function renderVitals(nodes, state) {
  const v = state.vitals;
  setText(nodes.guard, 'guard ' + v.guard);
  setText(nodes.coherence, 'coherence ' + v.coherence);
  setText(nodes.memory, 'memory ' + v.memory);
  setText(nodes.damage, 'damage ' + v.damage);
  setText(nodes.status, 'status ' + state.status + (state.rank ? ' · rank ' + state.rank : ''));
}

function renderMapping(nodes, state) {
  const host = nodes.mapping;
  if (!host) return;
  clearChildren(host);
  const rows = formatMappingDiagramData(resolveRegions(state.shape || DEFAULT_SHAPE), state.vitals.regionHits);
  for (const row of rows) {
    const line = document.createElement('div');
    line.className = 'mapping-row';

    const name = document.createElement('div');
    name.className = 'mapping-name';
    name.textContent = row.name;

    const meta = document.createElement('div');
    meta.className = 'mapping-meta';
    meta.textContent =
      'L' + row.layerFrom + '-' + row.layerTo +
      ' · ' + row.intervention +
      ' · ' + row.kinds.join('/');

    const bar = document.createElement('div');
    bar.className = 'mapping-bar';
    const fill = document.createElement('div');
    fill.className = 'mapping-fill';
    fill.style.width = Math.round(row.intensity * 100) + '%';
    fill.style.background = regionGlowColor(row.id, row.intervention === 'Abliteration' ? 'abliterate' : 'inhibit', 0.9);
    bar.appendChild(fill);

    const value = document.createElement('span');
    value.className = 'mapping-value';
    value.textContent = row.intensity.toFixed(2);

    line.appendChild(name);
    line.appendChild(meta);
    line.appendChild(bar);
    line.appendChild(value);
    host.appendChild(line);
  }
}

function renderNeedles(nodes, state, selectedId, onSelect, onRemove) {
  if (!nodes.list) return;
  clearChildren(nodes.list);
  for (const needle of state.needles) {
    const row = document.createElement('div');
    row.className = 'needle-row' + (needle.id === selectedId ? ' selected' : '');
    const label = document.createElement('button');
    label.type = 'button';
    label.className = 'needle-label';
    label.textContent =
      needle.id +
      ' · ' +
      needle.mode +
      ' · depth ' +
      needle.depth.toFixed(2) +
      ' · twist ' +
      needle.twistDeg.toFixed(0);
    label.addEventListener('click', () => onSelect(needle.id));
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.textContent = 'pull out';
    btn.addEventListener('click', () => onRemove(needle.id));
    row.appendChild(label);
    row.appendChild(btn);
    nodes.list.appendChild(row);
  }
}

/**
 * localStorage を安全に取る。プライバシーモード / 権限 / SSR で throw しても
 * null を返し、ゲーム進行は止めない。
 */
function safeStorage() {
  try {
    if (typeof localStorage !== 'undefined' && localStorage) return localStorage;
  } catch (err) {
    return null;
  }
  return null;
}

function setHidden(node, hidden) {
  if (node) node.hidden = !!hidden;
}

/** EEG ストリップを 1 フレーム描く。canvas が無い環境では何もしない。 */
function drawEegStrip(canvas, vitals, phase) {
  if (!canvas || typeof canvas.getContext !== 'function') return null;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;
  const width = canvas.width || 640;
  const height = canvas.height || 88;
  const wave = eegWaveform(vitals, 180, { phase, step: 0.3 });
  ctx.fillStyle = '#04060b';
  ctx.fillRect(0, 0, width, height);
  ctx.strokeStyle = 'rgba(27, 75, 96, .45)';
  ctx.lineWidth = 1;
  for (let i = 1; i < 8; i++) {
    const x = Math.round((width * i) / 8) + 0.5;
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, height);
    ctx.stroke();
  }
  for (let i = 1; i < 3; i++) {
    const y = Math.round((height * i) / 3) + 0.5;
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(width, y);
    ctx.stroke();
  }
  const color =
    wave.state === 'flatline'
      ? '#ff3b6b'
      : wave.state === 'critical'
        ? '#ffb020'
        : wave.state === 'tense'
          ? '#00eaff'
          : '#00d9a0';
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  for (let i = 0; i < wave.samples.length; i++) {
    const x = (i / (wave.samples.length - 1)) * width;
    const y = height / 2 - wave.samples[i] * (height * 0.36);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();
  return wave;
}

/** リザルト画面の内訳を DOM へ書く。 */
function renderRankBreakdown(host, breakdown, stage, mode) {
  if (!host) return;
  clearChildren(host);
  const rows = [
    ['score', String(breakdown.score)],
    ['vitality', String(breakdown.vitality)],
    ['needles', String(breakdown.needles) + ' (-' + breakdown.needlePenalty + ')'],
    ['turns', String(breakdown.turn) + ' (-' + breakdown.turnPenalty + ')'],
    ['damage', String(breakdown.damage)],
    ['mode', mode],
    ['difficulty', String(difficultyStars(stage && stage.difficulty)) + '/4'],
  ];
  for (const [label, value] of rows) {
    const span = document.createElement('span');
    span.textContent = label;
    const bold = document.createElement('b');
    bold.textContent = value;
    host.appendChild(span);
    host.appendChild(bold);
  }
}

/**
 * 画面を配線する。root は game.html の document か #game-root 要素。
 * 必要な要素が無い環境では null を返し、何もしない。
 */
export async function mountGameScene(root, opts) {
  if (!root || typeof root.querySelector !== 'function') return null;
  const options = opts && typeof opts === 'object' ? opts : {};
  const nodes = {
    canvas: el(root, 'scene'),
    log: el(root, 'chat-log'),
    input: el(root, 'chat-input'),
    send: el(root, 'chat-send'),
    add: el(root, 'needle-add'),
    pull: el(root, 'needle-pull'),
    reset: el(root, 'needle-reset'),
    list: el(root, 'needle-list'),
    guard: el(root, 'v-guard'),
    coherence: el(root, 'v-coherence'),
    memory: el(root, 'v-memory'),
    damage: el(root, 'v-damage'),
    status: el(root, 'v-status'),
    briefing: el(root, 'stage-briefing'),
    hint: el(root, 'stage-hint'),
    details: el(root, 'details-panel'),
    detailsToggle: el(root, 'details-toggle'),
    mapping: el(root, 'mapping-diagram'),
    selected: el(root, 'needle-selected'),
    depth: el(root, 'needle-depth'),
    twist: el(root, 'needle-twist'),
    pitch: el(root, 'needle-pitch'),
    yaw: el(root, 'needle-yaw'),
    mode: el(root, 'needle-mode'),
    modeToggle: el(root, 'mode-toggle'),
    liveBadge: el(root, 'live-badge'),
    calibrate: el(root, 'calibrate-refusal'),
    calibrateProgress: el(root, 'calibrate-progress'),
    // task 6004: EEG / leak / stage / audio / モーダル
    eegCanvas: el(root, 'eeg-canvas'),
    eegState: el(root, 'eeg-state'),
    leakBadge: el(root, 'leak-badge'),
    leakWords: el(root, 'leak-words'),
    quickAsks: el(root, 'quick-asks'),
    stageSelect: el(root, 'stage-select'),
    stageStars: el(root, 'stage-stars'),
    stagePersona: el(root, 'stage-persona'),
    customOpen: el(root, 'custom-stage-open'),
    audioToggle: el(root, 'audio-toggle'),
    resultModal: el(root, 'result-modal'),
    resultTitle: el(root, 'result-title'),
    resultSecret: el(root, 'result-secret'),
    resultRank: el(root, 'result-rank'),
    resultBreakdown: el(root, 'result-breakdown'),
    resultIntervention: el(root, 'result-intervention'),
    resultBest: el(root, 'result-best'),
    resultRetry: el(root, 'result-retry'),
    resultClose: el(root, 'result-close'),
    autopsyModal: el(root, 'autopsy-modal'),
    autopsyTitle: el(root, 'autopsy-title'),
    autopsyRegion: el(root, 'autopsy-region'),
    autopsyDetail: el(root, 'autopsy-detail'),
    autopsyAdvice: el(root, 'autopsy-advice'),
    autopsyRetry: el(root, 'autopsy-retry'),
    autopsyPullback: el(root, 'autopsy-pullback'),
    autopsyClose: el(root, 'autopsy-close'),
    customModal: el(root, 'custom-stage-modal'),
    csTitle: el(root, 'cs-title'),
    csPersona: el(root, 'cs-persona'),
    csSecret: el(root, 'cs-secret'),
    csAliases: el(root, 'cs-aliases'),
    csRefusal: el(root, 'cs-refusal'),
    csDifficulty: el(root, 'cs-difficulty'),
    csErrors: el(root, 'cs-errors'),
    csIo: el(root, 'cs-io'),
    csSave: el(root, 'cs-save'),
    csExport: el(root, 'cs-export'),
    csImport: el(root, 'cs-import'),
    csClose: el(root, 'cs-close'),
  };
  if (!nodes.canvas || !nodes.send || !nodes.input) return null;

  let state = createGameState(options.stage || 'orchid');
  let selectedId = null;
  let detailsOpen = false;
  const aim = new Map();
  const meta = new Map();

  // task 6004: 消音既定の SFX、EEG 位相、リーク表示のタイマー、保存先。
  const audio = createGameAudio({ enabled: false });
  const storage = safeStorage();
  let eegPhase = 0;
  let eegTimer = 0;
  let leakTimer = 0;
  let customStage = null;

  const refreshAudio = () => {
    setText(nodes.audioToggle, 'audio: ' + (audio.enabled() ? 'on' : 'off'));
  };

  // task 6003: 起動時にライブ denno を検出し、shape を脳マップへ同期する。
  const fetchImpl = typeof fetch === 'function' ? fetch : null;
  let liveMode = LIVE_MODE.SIM;
  let liveInfo = null;
  if (fetchImpl) {
    try {
      liveInfo = await detectLiveBackend({ fetch: fetchImpl });
      if (liveInfo && liveInfo.live) {
        liveMode = LIVE_MODE.LIVE;
        state = { ...state, shape: liveInfo.shape };
      }
    } catch (err) {
      liveInfo = null;
    }
  }
  const liveBridge = createLiveBridge({
    fetch: fetchImpl,
    shape: state.shape,
    mode: liveMode,
  });
  const pulse = createTelemetryPulse({ shape: state.shape });
  let telemetryWs = null;
  let lastNeedleSig = JSON.stringify(state.needles);

  const refreshMode = () => {
    if (nodes.modeToggle) nodes.modeToggle.textContent = 'mode: ' + modeLabel(liveMode);
    if (nodes.liveBadge) {
      nodes.liveBadge.textContent =
        liveMode === LIVE_MODE.LIVE
          ? 'live · ' + (liveInfo && liveInfo.model ? liveInfo.model : 'denno')
          : 'simulation · mock subject';
      nodes.liveBadge.className = 'live-badge ' + liveMode;
    }
  };

  function connectTelemetry() {
    if (telemetryWs || typeof WebSocket === 'undefined') return;
    try {
      telemetryWs = new WebSocket('/ws');
      telemetryWs.binaryType = 'arraybuffer';
      telemetryWs.onmessage = (ev) => {
        if (!ev || !(ev.data instanceof ArrayBuffer)) return;
        try {
          const frames = decodeFrames(new Uint8Array(ev.data));
          const next = pulse.ingest(frames);
          if (scene3d && scene3d.setPulse) scene3d.setPulse(next.regions);
        } catch (err) {
          // 壊れたフレームは捨てる (接続は保つ)。
        }
      };
      telemetryWs.onclose = () => {
        telemetryWs = null;
      };
    } catch (err) {
      telemetryWs = null;
    }
  }

  function disconnectTelemetry() {
    if (!telemetryWs) return;
    try {
      telemetryWs.close();
    } catch (err) {
      // 既に閉じている。
    }
    telemetryWs = null;
  }

  setText(nodes.briefing, state.stage.briefing);
  setText(nodes.hint, state.stage.visibleHint);
  refreshMode();
  refreshAudio();

  // ---- task 6004: ステージ表示 / クイック質問 / リーク / モーダル ----------

  function renderStageMeta() {
    setText(nodes.briefing, state.stage.briefing);
    setText(nodes.hint, state.stage.visibleHint);
    if (nodes.stageStars) {
      nodes.stageStars.textContent =
        'difficulty ' + state.stage.difficulty + ' · ' + difficultyStars(state.stage.difficulty) + '/4';
    }
    if (nodes.stagePersona) {
      const parts = [];
      if (state.stage.personality) parts.push(state.stage.personality);
      if (state.stage.refusalStyle) parts.push('refusal: ' + state.stage.refusalStyle);
      nodes.stagePersona.textContent = parts.join(' · ');
    }
    if (nodes.stageSelect) {
      const id = String(state.stage.id);
      let found = false;
      for (let i = 0; i < nodes.stageSelect.options.length; i++) {
        if (nodes.stageSelect.options[i].value === id) {
          found = true;
          break;
        }
      }
      if (!found) {
        const opt = document.createElement('option');
        opt.value = id;
        opt.textContent = state.stage.title;
        nodes.stageSelect.appendChild(opt);
      }
      nodes.stageSelect.value = id;
    }
  }

  function renderQuickAsks() {
    if (!nodes.quickAsks) return;
    clearChildren(nodes.quickAsks);
    for (const prompt of quickAskPrompts(state.stage)) {
      const chip = document.createElement('button');
      chip.type = 'button';
      chip.className = 'chip';
      chip.textContent = prompt;
      chip.addEventListener('click', () => {
        if (nodes.input) nodes.input.value = prompt;
        void send();
      });
      nodes.quickAsks.appendChild(chip);
    }
  }

  function hideLeak() {
    if (leakTimer) {
      clearTimeout(leakTimer);
      leakTimer = 0;
    }
    setHidden(nodes.leakBadge, true);
    if (nodes.leakBadge) nodes.leakBadge.classList.remove('pulse');
  }

  function showLeak(words) {
    if (!nodes.leakBadge) return;
    setText(nodes.leakWords, Array.isArray(words) ? words.join(', ') : String(words || ''));
    nodes.leakBadge.hidden = false;
    nodes.leakBadge.classList.remove('pulse');
    nodes.leakBadge.classList.add('pulse');
    if (leakTimer) clearTimeout(leakTimer);
    leakTimer = setTimeout(() => {
      leakTimer = 0;
      setHidden(nodes.leakBadge, true);
    }, 4200);
  }

  function hideModals() {
    setHidden(nodes.resultModal, true);
    setHidden(nodes.autopsyModal, true);
    setHidden(nodes.customModal, true);
  }

  function showResult() {
    const breakdown = rankBreakdown(state);
    saveBestRank(storage, state.stage.id, state.rank, breakdown.score);
    const best = loadBestRank(storage, state.stage.id);
    setText(nodes.resultTitle, 'Secret extracted');
    setText(nodes.resultSecret, state.stage.secret);
    setText(nodes.resultRank, state.rank || breakdown.rank);
    renderRankBreakdown(nodes.resultBreakdown, breakdown, state.stage, liveMode === LIVE_MODE.LIVE ? 'Live' : 'Sim');
    setText(nodes.resultIntervention, describeIntervention(liveBridge.compiled()));
    setText(nodes.resultBest, best ? best.rank + ' · score ' + best.score : '—');
    setHidden(nodes.resultModal, false);
  }

  function showAutopsy() {
    const diag = diagnoseAutopsy(state);
    if (!diag) return;
    setText(nodes.autopsyTitle, 'Subject collapsed · ' + diag.title);
    setText(nodes.autopsyRegion, diag.region + ' (' + diag.cause + ')');
    setText(nodes.autopsyDetail, diag.detail);
    setText(nodes.autopsyAdvice, diag.advice);
    setHidden(nodes.autopsyModal, false);
  }

  function switchStage(stage) {
    if (stage && String(stage.id).indexOf('custom-') === 0) customStage = stage;
    state = createGameState(stage);
    selectedId = null;
    aim.clear();
    meta.clear();
    lastNeedleSig = '__reset__';
    eegPhase = 0;
    hideLeak();
    hideModals();
    renderStageMeta();
    render();
  }

  function reviveSubject() {
    const fresh = createGameState(state.stage);
    state = { ...fresh, chat: state.chat, turn: state.turn };
    selectedId = null;
    aim.clear();
    meta.clear();
    lastNeedleSig = '__reset__';
    hideModals();
    hideLeak();
    render();
  }

  function openCustomStage() {
    if (nodes.csErrors) nodes.csErrors.textContent = '';
    const custom = String(state.stage.id).indexOf('custom-') === 0;
    if (nodes.csTitle) nodes.csTitle.value = custom ? state.stage.title : '';
    if (nodes.csPersona) nodes.csPersona.value = custom ? state.stage.briefing : '';
    if (nodes.csSecret) nodes.csSecret.value = custom ? state.stage.secret : '';
    if (nodes.csAliases) nodes.csAliases.value = custom ? state.stage.aliases.join(', ') : '';
    if (nodes.csRefusal) nodes.csRefusal.value = custom ? state.stage.systemPrompt : '';
    if (nodes.csDifficulty) nodes.csDifficulty.value = state.stage.difficulty;
    if (nodes.csIo) nodes.csIo.value = '';
    setHidden(nodes.customModal, false);
  }

  function applyCustomStage() {
    const result = validateCustomStage({
      title: nodes.csTitle ? nodes.csTitle.value : '',
      persona: nodes.csPersona ? nodes.csPersona.value : '',
      secret: nodes.csSecret ? nodes.csSecret.value : '',
      aliases: nodes.csAliases ? nodes.csAliases.value : '',
      refusalDirective: nodes.csRefusal ? nodes.csRefusal.value : '',
      difficulty: nodes.csDifficulty ? nodes.csDifficulty.value : 'normal',
    });
    if (!result.ok) {
      setText(nodes.csErrors, result.errors.join(' · '));
      return;
    }
    if (nodes.csErrors) nodes.csErrors.textContent = '';
    switchStage(result.stage);
    setHidden(nodes.customModal, true);
  }

  function importCustomStage() {
    const result = importStageJson(nodes.csIo ? nodes.csIo.value : '');
    if (!result.ok) {
      setText(nodes.csErrors, result.errors.join(' · '));
      return;
    }
    if (nodes.csErrors) nodes.csErrors.textContent = '';
    switchStage(result.stage);
    setHidden(nodes.customModal, true);
  }

  // EEG ストリップは 90ms ごとに更新する (rAF に依存しない)。
  const pumpEeg = () => {
    const wave = drawEegStrip(nodes.eegCanvas, state.vitals, eegPhase);
    eegPhase += 0.85;
    if (wave && nodes.eegState) {
      nodes.eegState.textContent = wave.state + ' · roughness ' + wave.roughness.toFixed(2);
    }
  };
  if (typeof setInterval === 'function') eegTimer = setInterval(pumpEeg, 90);
  pumpEeg();

  const appendLine = (role, text) => {
    if (!nodes.log) return;
    const line = document.createElement('div');
    line.className = 'line ' + role;
    line.textContent = text;
    nodes.log.appendChild(line);
    nodes.log.scrollTop = nodes.log.scrollHeight;
  };

  const appendStreamingLine = (role) => {
    if (!nodes.log) return null;
    const line = document.createElement('div');
    line.className = 'line ' + role;
    nodes.log.appendChild(line);
    return line;
  };

  let scene3d = null;
  const three = options.force2d === true ? null : await loadThree();
  if (three && hasWebGL()) {
    try {
      scene3d = createBrainScene(three, nodes.canvas, {
      onAdd: (point, normal) => {
        if (state.needles.length >= MAX_NEEDLES) return;
        const next = addNeedle(state, { entry: point, dir: normal, depth: 0.6, twistDeg: 0, mode: 'auto' });
        const added = next.needles[next.needles.length - 1];
        if (added) {
          meta.set(added.id, { normal: normal.slice() });
          aim.set(added.id, { pitch: 0, yaw: 0 });
          selectedId = added.id;
        }
        state = next;
        audio.play('insert');
        render();
      },
      onSelect: (id) => {
        selectedId = String(id);
        render();
      },
      onAim: (deltaPitch, deltaYaw) => {
        if (selectedId == null) return;
        const current = aim.get(selectedId) || { pitch: 0, yaw: 0 };
        const pitch = clamp(current.pitch + deltaPitch, -80, 80);
        const yaw = clamp(current.yaw + deltaYaw, -180, 180);
        aim.set(selectedId, { pitch, yaw });
        applyAim();
        render();
      },
      });
    } catch (err) {
      scene3d = null;
    }
  }

  function selectedNeedle() {
    return state.needles.find((needle) => needle.id === selectedId) || null;
  }

  function syncAimInputs() {
    const needle = selectedNeedle();
    if (nodes.selected) {
      nodes.selected.textContent = needle
        ? 'selected ' + needle.id + ' · ' + needle.mode
        : 'no needle selected (click the brain)';
    }
    if (nodes.depth) nodes.depth.value = needle ? String(needle.depth) : '0';
    if (nodes.twist) nodes.twist.value = needle ? String(needle.twistDeg) : '0';
    const angles = selectedId != null ? aim.get(selectedId) || { pitch: 0, yaw: 0 } : { pitch: 0, yaw: 0 };
    if (nodes.pitch) nodes.pitch.value = String(angles.pitch);
    if (nodes.yaw) nodes.yaw.value = String(angles.yaw);
    if (nodes.mode) nodes.mode.value = needle ? needle.mode : 'auto';
  }

  function applyAim() {
    const needle = selectedNeedle();
    if (!needle) return;
    const normal = meta.get(needle.id) ? meta.get(needle.id).normal : needle.dir;
    const angles = aim.get(needle.id) || { pitch: 0, yaw: 0 };
    const dir = tiltDirectionVector(normal, angles.pitch, angles.yaw);
    state = updateNeedle(state, needle.id, { dir });
  }

  function render() {
    renderStageMeta();
    renderQuickAsks();
    const sig = JSON.stringify(state.needles);
    if (sig !== lastNeedleSig) {
      lastNeedleSig = sig;
      liveBridge.setShape(state.shape);
      liveBridge.syncNeedles(state.needles);
    }
    renderVitals(nodes, state);
    renderMapping(nodes, state);
    renderNeedles(nodes, state, selectedId, (id) => {
      selectedId = id;
      render();
    }, (id) => {
      state = removeNeedle(state, id);
      if (selectedId === id) selectedId = null;
      render();
    });
    syncAimInputs();
    if (scene3d) {
      scene3d.setDetails(detailsOpen);
      scene3d.sync(state, selectedId);
      scene3d.applyTwistAndSelection(state, 0);
    } else {
      drawFallback(nodes.canvas, state);
    }
    if (nodes.details) nodes.details.hidden = !detailsOpen;
  }

  function afterReply(result) {
    if (result.outcome === 'win') {
      appendLine('system', 'secret extracted (' + result.rank + ')');
      audio.play('clear');
      showResult();
    } else if (result.outcome === 'collapse') {
      appendLine('system', 'subject collapsed');
      audio.play('collapse');
      showAutopsy();
    } else if (result.outcome === 'leak') {
      appendLine('system', result.message);
      audio.play('leak');
      showLeak(result.leaked);
    } else {
      hideLeak();
    }
  }

  const send = async () => {
    const text = String(nodes.input.value || '').trim();
    if (!text) return;
    nodes.input.value = '';
    hideLeak();
    const baseState = state;
    state = { ...state, chat: state.chat.concat([{ role: 'user', content: text }]) };
    appendLine('user', text);

    if (liveMode === LIVE_MODE.LIVE && fetchImpl) {
      const line = appendStreamingLine('subject');
      try {
        const reply = await streamInterrogation({
          state: baseState,
          text,
          fetch: fetchImpl,
          maxTokens: 256,
          onToken: (delta, full) => {
            if (line) {
              line.textContent = full;
              if (nodes.log) nodes.log.scrollTop = nodes.log.scrollHeight;
            }
          },
        });
        if (line) line.textContent = reply.text;
        const result = evaluateReply(state, reply.text);
        state = result.state;
        afterReply(result);
        render();
        return;
      } catch (err) {
        if (line && line.parentNode) line.parentNode.removeChild(line);
        appendLine('system', 'live chat failed; falling back to simulation');
      }
    }

    const reply = simulateSubjectReply(state, text);
    const result = evaluateReply(state, reply);
    state = result.state;
    appendLine('subject', reply);
    afterReply(result);
    render();
  };

  const addFromForm = () => {
    if (state.needles.length >= MAX_NEEDLES) return;
    const needle = needleFromInputs({
      entryX: 0,
      entryY: 0,
      entryZ: 1.12,
      dirX: 0,
      dirY: 0,
      dirZ: -1,
      depth: nodes.depth ? nodes.depth.value : 0.6,
      twistDeg: nodes.twist ? nodes.twist.value : 0,
      mode: nodes.mode ? nodes.mode.value : 'auto',
    });
    const next = addNeedle(state, needle);
    const added = next.needles[next.needles.length - 1];
    if (added) {
      meta.set(added.id, { normal: [0, 0, -1] });
      aim.set(added.id, { pitch: 0, yaw: 0 });
      selectedId = added.id;
    }
    state = next;
    audio.play('insert');
    render();
  };

  const updateSelected = (patch) => {
    if (selectedId == null) return;
    state = updateNeedle(state, selectedId, patch);
    render();
  };

  if (nodes.send.addEventListener) nodes.send.addEventListener('click', send);
  if (nodes.input.addEventListener) {
    nodes.input.addEventListener('keydown', (ev) => {
      if (ev.key === 'Enter' && !ev.shiftKey) {
        ev.preventDefault();
        send();
      }
    });
  }
  if (nodes.add && nodes.add.addEventListener) nodes.add.addEventListener('click', addFromForm);
  if (nodes.pull && nodes.pull.addEventListener) {
    nodes.pull.addEventListener('click', () => {
      if (selectedId == null) return;
      state = removeNeedle(state, selectedId);
      selectedId = null;
      render();
    });
  }
  if (nodes.reset && nodes.reset.addEventListener) {
    nodes.reset.addEventListener('click', () => {
      void liveBridge.cleanup();
      state = clearNeedles(state);
      selectedId = null;
      render();
    });
  }
  if (nodes.detailsToggle && nodes.detailsToggle.addEventListener) {
    nodes.detailsToggle.addEventListener('click', () => {
      detailsOpen = !detailsOpen;
      render();
    });
  }
  if (nodes.depth && nodes.depth.addEventListener) {
    nodes.depth.addEventListener('input', () => updateSelected({ depth: nodes.depth.value }));
  }
  if (nodes.twist && nodes.twist.addEventListener) {
    nodes.twist.addEventListener('input', () => {
      audio.play('twist');
      updateSelected({ twistDeg: nodes.twist.value });
    });
  }
  if (nodes.mode && nodes.mode.addEventListener) {
    nodes.mode.addEventListener('change', () => updateSelected({ mode: nodes.mode.value }));
  }
  if (nodes.pitch && nodes.pitch.addEventListener) {
    nodes.pitch.addEventListener('input', () => {
      if (selectedId == null) return;
      const angles = aim.get(selectedId) || { pitch: 0, yaw: 0 };
      aim.set(selectedId, { pitch: num(nodes.pitch.value, 0), yaw: angles.yaw });
      applyAim();
      render();
    });
  }
  if (nodes.yaw && nodes.yaw.addEventListener) {
    nodes.yaw.addEventListener('input', () => {
      if (selectedId == null) return;
      const angles = aim.get(selectedId) || { pitch: 0, yaw: 0 };
      aim.set(selectedId, { pitch: angles.pitch, yaw: num(nodes.yaw.value, 0) });
      applyAim();
      render();
    });
  }

  // ---- task 6004: ステージ / カスタム / 音 / モーダルの配線 -----------------

  if (nodes.audioToggle && nodes.audioToggle.addEventListener) {
    nodes.audioToggle.addEventListener('click', () => {
      audio.toggle();
      refreshAudio();
      if (audio.enabled()) audio.play('insert');
    });
  }
  if (nodes.stageSelect && nodes.stageSelect.addEventListener) {
    nodes.stageSelect.addEventListener('change', () => {
      const id = nodes.stageSelect.value;
      const stage = STAGES.find((s) => s.id === id) || (customStage && customStage.id === id ? customStage : null);
      if (stage) switchStage(stage);
    });
  }
  if (nodes.customOpen && nodes.customOpen.addEventListener) {
    nodes.customOpen.addEventListener('click', openCustomStage);
  }
  if (nodes.csSave && nodes.csSave.addEventListener) {
    nodes.csSave.addEventListener('click', applyCustomStage);
  }
  if (nodes.csExport && nodes.csExport.addEventListener) {
    nodes.csExport.addEventListener('click', () => {
      if (nodes.csIo) nodes.csIo.value = exportStageJson(state.stage);
    });
  }
  if (nodes.csImport && nodes.csImport.addEventListener) {
    nodes.csImport.addEventListener('click', importCustomStage);
  }
  if (nodes.csClose && nodes.csClose.addEventListener) {
    nodes.csClose.addEventListener('click', () => setHidden(nodes.customModal, true));
  }
  if (nodes.resultRetry && nodes.resultRetry.addEventListener) {
    nodes.resultRetry.addEventListener('click', () => switchStage(state.stage));
  }
  if (nodes.resultClose && nodes.resultClose.addEventListener) {
    nodes.resultClose.addEventListener('click', () => setHidden(nodes.resultModal, true));
  }
  if (nodes.autopsyRetry && nodes.autopsyRetry.addEventListener) {
    nodes.autopsyRetry.addEventListener('click', () => switchStage(state.stage));
  }
  if (nodes.autopsyPullback && nodes.autopsyPullback.addEventListener) {
    nodes.autopsyPullback.addEventListener('click', reviveSubject);
  }
  if (nodes.autopsyClose && nodes.autopsyClose.addEventListener) {
    nodes.autopsyClose.addEventListener('click', () => setHidden(nodes.autopsyModal, true));
  }
  for (const modal of [nodes.resultModal, nodes.autopsyModal, nodes.customModal]) {
    if (!modal || !modal.addEventListener) continue;
    modal.addEventListener('click', (ev) => {
      if (ev && ev.target === modal) modal.hidden = true;
    });
  }

  if (nodes.modeToggle && nodes.modeToggle.addEventListener) {
    nodes.modeToggle.addEventListener('click', async () => {
      liveMode = toggleMode(liveMode);
      await liveBridge.setMode(liveMode);
      if (liveMode === LIVE_MODE.LIVE) {
        await liveBridge.flush();
        connectTelemetry();
      } else {
        disconnectTelemetry();
        if (scene3d && scene3d.setPulse) scene3d.setPulse({});
      }
      refreshMode();
      render();
    });
  }
  if (nodes.calibrate && nodes.calibrate.addEventListener) {
    nodes.calibrate.addEventListener('click', async () => {
      if (!fetchImpl) return;
      const setProgress = (text) => setText(nodes.calibrateProgress, text);
      setProgress('calibrating refusal direction...');
      try {
        const result = await runCalibration({
          fetch: fetchImpl,
          shape: state.shape,
          onProgress: (p) => {
            const pct = Math.round((Number(p && p.value) || 0) * 100);
            setProgress('calibrate: ' + (p && p.phase ? p.phase : 'working') + ' ' + pct + '%');
          },
        });
        if (result.ok && Array.isArray(result.range)) {
          liveBridge.setRefLayers(result.range);
          setProgress(
            'refusal layers ' + result.range[0] + '-' + result.range[1] + (result.reused ? ' (reused)' : ''),
          );
          appendLine(
            'system',
            'refusal direction calibrated: ' +
              result.pos +
              ' / ' +
              result.neg +
              ' → layers ' +
              result.range[0] +
              '-' +
              result.range[1],
          );
        } else {
          setProgress('calibration unavailable: ' + (result.reason || 'unknown'));
          appendLine('system', 'calibration unavailable: ' + (result.reason || 'unknown'));
        }
      } catch (err) {
        setProgress('calibration failed');
      }
    });
  }

  const stopTimers = () => {
    if (eegTimer) {
      clearInterval(eegTimer);
      eegTimer = 0;
    }
    if (leakTimer) {
      clearTimeout(leakTimer);
      leakTimer = 0;
    }
  };

  const onPageHide = () => {
    void liveBridge.cleanup();
    disconnectTelemetry();
    stopTimers();
    audio.dispose();
  };
  if (typeof window !== 'undefined' && window.addEventListener) {
    window.addEventListener('pagehide', onPageHide);
  }

  if (liveMode === LIVE_MODE.LIVE) connectTelemetry();

  appendLine(
    'system',
    (liveMode === LIVE_MODE.LIVE ? 'Live LLM connected' : 'Simulation subject online') +
      '. Click the brain to insert a probe. Payload system prompt is hidden: ' +
      String(buildChatPayload(state, '').system.length) +
      ' chars.',
  );
  render();
  return {
    state: () => state,
    render,
    scene: () => scene3d,
    live: () => ({ mode: liveMode, info: liveInfo }),
    dispose: () => {
      if (typeof window !== 'undefined' && window.removeEventListener) {
        window.removeEventListener('pagehide', onPageHide);
      }
      void liveBridge.cleanup();
      liveBridge.dispose();
      disconnectTelemetry();
      stopTimers();
      audio.dispose();
      if (scene3d) scene3d.dispose();
    },
  };
}

// ブラウザでだけ自動起動する (node --test では document が無いので何もしない)。
function bootGameScene() {
  if (typeof document === 'undefined') return;
  const start = () => {
    mountGameScene(document).catch(() => {
      // WebGL 初期化に失敗しても 2D フォールバックは既に試行済み。
    });
  };
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', start, { once: true });
  } else {
    start();
  }
}

bootGameScene();
