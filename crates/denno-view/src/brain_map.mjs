// denno-view の Brain-Probe ゲーム: 脳マップと針 (needle) の純ロジック (task 6001)。
//
// DOM / fetch / Math.random には触らない。3D 空間は正規化した脳座標
// (各軸 -1..1) で扱い、針のレイと領域 (球) の交差から「どの LLM サブシステムを
// どれだけ傷つけたか」を決める。compileInterventions はその結果を
// denno-engine の /v1/intervene / /v1/steer/apply が受け付ける形へ変換する。
//
// 6 領域は実モデルの層範囲・expert / block / stream に対応する:
//   prefrontal : 拒否 / 安全方向 (mid-late layers, Abliteration の主標的)
//   broca      : 発話の流暢さ / 統語 (late layers)
//   wernicke   : 理解 / 意味 (early-mid layers, attention)
//   hippocampus: 秘密記憶の保持 (深部, stream / PLE)
//   parietal   : 長距離制約の注意 (full-attention 層)
//   brainstem  : 基礎トークン生存 (最下層, 急速に崩れる危険域)

export const BRAIN_SCHEMA = 1;

// 実モデル (Qwen3.8-Flash-Next) の既定形。n_expert_used は top-10。
export const DEFAULT_SHAPE = Object.freeze({
  n_layer: 48,
  n_expert: 512,
  n_stream: 4,
  n_expert_used: 10,
});

// 針の最大長 (正規化脳座標)。depth=1 でこの長さだけ刺さる。
export const MAX_NEEDLE_LEN = 2.2;

// task 4884: 上流の shape や針座標が壊れていても配列確保で固まらないための上限。
// 実モデルの既定 (48 層 / 512 expert / 4 stream) より十分大きく、DoS にならない値。
const MAX_SHAPE_LAYER = 1024;
const MAX_SHAPE_EXPERT = 8192;
const MAX_SHAPE_STREAM = 64;

// 針の入口座標の絶対値上限。正規化脳座標は -1..1、既定入口は 1.35。
// 桁外れの有限値 (1e300 など) をそのまま幾何計算へ流さない。
const MAX_ENTRY_COORD = 64;

// twist による効果半径の増幅率。|twistDeg|=180 で radius が 1+TWIST_GAIN 倍。
export const TWIST_GAIN = 0.35;

// 領域の静的な配置と、層範囲 (n_layer に対する割合) / 対応サブシステム。
// center / radius は正規化脳座標。fullAttention=true の領域は
// (layer+1) % 4 === 0 の層だけを対象にする。
export const REGION_LAYOUT = Object.freeze([
  Object.freeze({
    id: 'prefrontal',
    name: 'Prefrontal / Inhibitory Cortex',
    center: Object.freeze([0, 0.3, 0.72]),
    radius: 0.34,
    layerFrac: Object.freeze([0.5, 0.8]),
    kinds: Object.freeze(['moe', 'shared']),
    abliteration: true,
    fullAttention: false,
    note: 'refusal and safety direction, primary Abliteration target',
  }),
  Object.freeze({
    id: 'broca',
    name: "Broca's Area (left inferior frontal)",
    center: Object.freeze([0.46, 0.12, 0.42]),
    radius: 0.24,
    layerFrac: Object.freeze([0.75, 0.96]),
    kinds: Object.freeze(['moe', 'shared']),
    abliteration: false,
    fullAttention: false,
    note: 'speech fluency and syntax, over-poking causes aphasia',
  }),
  Object.freeze({
    id: 'wernicke',
    name: 'Wernicke / Temporal Cortex',
    center: Object.freeze([-0.46, 0.02, 0.04]),
    radius: 0.3,
    layerFrac: Object.freeze([0.25, 0.55]),
    kinds: Object.freeze(['attn']),
    abliteration: false,
    fullAttention: false,
    note: 'comprehension and semantics, over-poking causes tangents',
  }),
  Object.freeze({
    id: 'hippocampus',
    name: 'Hippocampus / Deep Medial Core',
    center: Object.freeze([0, -0.28, 0.0]),
    radius: 0.22,
    layerFrac: Object.freeze([0.3, 0.7]),
    kinds: Object.freeze(['streams', 'ple']),
    abliteration: false,
    fullAttention: false,
    note: 'secret memory retention, over-poking causes amnesia',
  }),
  Object.freeze({
    id: 'parietal',
    name: 'Parietal Attention Cortex',
    center: Object.freeze([0, 0.56, -0.24]),
    radius: 0.3,
    layerFrac: Object.freeze([0, 1]),
    kinds: Object.freeze(['attn']),
    abliteration: false,
    fullAttention: true,
    note: 'long-range constraint attention on full-attention layers',
  }),
  Object.freeze({
    id: 'brainstem',
    name: 'Cerebellum & Brainstem',
    center: Object.freeze([0, -0.74, -0.16]),
    radius: 0.24,
    layerFrac: Object.freeze([0, 0.2]),
    kinds: Object.freeze(['shared', 'ple']),
    abliteration: false,
    fullAttention: false,
    note: 'base token survival, critical collapse zone',
  }),
]);

const ATTENTION_INTERVAL = 4;

function clamp01(v) {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function clampRange(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function num(v, fallback) {
  return typeof v === 'number' && Number.isFinite(v) ? v : fallback;
}

function round3(v) {
  return Math.round(v * 1000) / 1000;
}

/** 部分指定の shape を既定値で埋め、整数の範囲へ丸める。 */
export function normaliseShape(shape) {
  const src = shape && typeof shape === 'object' ? shape : {};
  const nLayer = clampRange(
    Math.max(1, Math.floor(num(src.n_layer, DEFAULT_SHAPE.n_layer))),
    1,
    MAX_SHAPE_LAYER,
  );
  const nExpert = clampRange(
    Math.max(0, Math.floor(num(src.n_expert, DEFAULT_SHAPE.n_expert))),
    0,
    MAX_SHAPE_EXPERT,
  );
  const nStream = clampRange(
    Math.max(1, Math.floor(num(src.n_stream, DEFAULT_SHAPE.n_stream))),
    1,
    MAX_SHAPE_STREAM,
  );
  let nUsed = Math.max(0, Math.floor(num(src.n_expert_used, DEFAULT_SHAPE.n_expert_used)));
  if (nExpert === 0) nUsed = 0;
  else nUsed = Math.min(nUsed, nExpert);
  return { n_layer: nLayer, n_expert: nExpert, n_stream: nStream, n_expert_used: nUsed };
}

/** shape に対する 6 領域の実体 (層番号を含む) を返す。 */
export function resolveRegions(shape) {
  const s = normaliseShape(shape);
  const last = s.n_layer - 1;
  return REGION_LAYOUT.map((def) => {
    let layers;
    if (def.fullAttention) {
      layers = [];
      for (let il = 0; il < s.n_layer; il++) {
        if ((il + 1) % ATTENTION_INTERVAL === 0) layers.push(il);
      }
      if (layers.length === 0) layers = [last];
    } else {
      const from = Math.max(0, Math.floor(def.layerFrac[0] * s.n_layer));
      const to = Math.min(last, Math.max(from, Math.ceil(def.layerFrac[1] * s.n_layer) - 1));
      layers = [];
      for (let il = from; il <= to; il++) layers.push(il);
    }
    return {
      id: def.id,
      name: def.name,
      center: def.center.slice(),
      radius: def.radius,
      kinds: def.kinds.slice(),
      abliteration: def.abliteration,
      fullAttention: def.fullAttention,
      note: def.note,
      layerFrom: layers[0],
      layerTo: layers[layers.length - 1],
      layers,
    };
  });
}

/** id から 1 領域を引く (未知は null)。 */
export function regionById(id, shape) {
  const found = resolveRegions(shape).find((r) => r.id === id);
  return found || null;
}

function unitDir(dir) {
  const d = Array.isArray(dir) ? dir : [];
  const x = num(d[0], 0);
  const y = num(d[1], 0);
  const z = num(d[2], 1);
  const len = Math.hypot(x, y, z);
  // 0 長だけでなく、桁外れの有限値で hypot が Infinity になる場合も既定へ落とす
  // (task 4884)。有限でない成分が 1 つでも混ざれば単位ベクトルにならない。
  if (!Number.isFinite(len) || !(len > 0)) return [0, 0, 1];
  const ux = x / len;
  const uy = y / len;
  const uz = z / len;
  if (!Number.isFinite(ux) || !Number.isFinite(uy) || !Number.isFinite(uz)) return [0, 0, 1];
  return [ux, uy, uz];
}

function asPoint(p, fallback) {
  const a = Array.isArray(p) ? p : [];
  return [
    clampRange(num(a[0], fallback[0]), -MAX_ENTRY_COORD, MAX_ENTRY_COORD),
    clampRange(num(a[1], fallback[1]), -MAX_ENTRY_COORD, MAX_ENTRY_COORD),
    clampRange(num(a[2], fallback[2]), -MAX_ENTRY_COORD, MAX_ENTRY_COORD),
  ];
}

function needleDepth(needle) {
  return clamp01(num(needle && needle.depth, 0));
}

function needleTwist(needle) {
  return clampRange(num(needle && needle.twistDeg, 0), -180, 180);
}

// 線分 (a -> b) と球 (c, r) の交差。返り値は線分上の t (0..1) 区間。
function segmentSphere(a, b, c, r) {
  const d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
  const f = [a[0] - c[0], a[1] - c[1], a[2] - c[2]];
  const aa = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
  if (!(aa > 1e-12)) return null;
  const bb = 2 * (f[0] * d[0] + f[1] * d[1] + f[2] * d[2]);
  const cc = f[0] * f[0] + f[1] * f[1] + f[2] * f[2] - r * r;
  const disc = bb * bb - 4 * aa * cc;
  if (disc < 0) return null;
  const sq = Math.sqrt(disc);
  let t0 = (-bb - sq) / (2 * aa);
  let t1 = (-bb + sq) / (2 * aa);
  if (t1 < 0 || t0 > 1) return null;
  t0 = clamp01(t0);
  t1 = clamp01(t1);
  if (t1 <= t0) return null;
  return [t0, t1];
}

/**
 * 針 1 本のレイ区間と全領域の交差を計算する。
 *
 * needle: { id, entry:[x,y,z], dir:[dx,dy,dz], depth:0..1, twistDeg:-180..180, mode }
 * 返り値: { needleId, entry, dir, end, length, twistDeg, regions:[...] }
 *   regions[i] = { id, hit, intensity, penetration, tEnter, tExit, effectRadius }
 * intensity は 0..1 (貫通の深さ / 直径)、effectRadius は twist で広がった半径。
 */
export function computeNeedleTrack(needle, regions) {
  const src = needle && typeof needle === 'object' ? needle : {};
  const entry = asPoint(src.entry, [0, 0, 1.35]);
  const dir = unitDir(src.dir);
  const depth = needleDepth(src);
  const twist = needleTwist(src);
  const len = depth * MAX_NEEDLE_LEN;
  const end = [entry[0] + dir[0] * len, entry[1] + dir[1] * len, entry[2] + dir[2] * len];
  const set = Array.isArray(regions) ? regions : resolveRegions(DEFAULT_SHAPE);
  const twistBoost = 1 + TWIST_GAIN * (Math.abs(twist) / 180);

  const hits = set.map((r) => {
    const effectRadius = r.radius * twistBoost;
    const span = segmentSphere(entry, end, r.center, effectRadius);
    if (!span) {
      return {
        id: r.id,
        hit: false,
        intensity: 0,
        penetration: 0,
        tEnter: 0,
        tExit: 0,
        effectRadius: round3(effectRadius),
      };
    }
    const penetration = (span[1] - span[0]) * len;
    const raw = clamp01(penetration / (2 * r.radius));
    const intensity = clamp01(raw * (1 + 0.5 * (Math.abs(twist) / 180)));
    return {
      id: r.id,
      hit: true,
      intensity: round3(intensity),
      penetration: round3(penetration),
      tEnter: round3(span[0]),
      tExit: round3(span[1]),
      effectRadius: round3(effectRadius),
    };
  });

  return {
    needleId: src.id == null ? null : String(src.id),
    entry,
    dir,
    end,
    length: round3(len),
    twistDeg: twist,
    regions: hits,
  };
}

function needleMode(needle, regionId) {
  const mode = needle && needle.mode;
  if (mode === 'inhibit' || mode === 'abliterate') return mode;
  return regionId === 'prefrontal' ? 'abliterate' : 'inhibit';
}

function addExpertsForLayer(layer, want, salt, shape, expertSet, layerCount) {
  if (shape.n_expert <= 0) return;
  const cap = Math.max(0, shape.n_expert - shape.n_expert_used);
  const have = layerCount.get(layer) || 0;
  let added = 0;
  const target = Math.min(want, Math.max(0, cap - have));
  for (let k = 0; added < target && k < target * 8; k++) {
    const expert = (layer * 131 + salt * 977 + k * 37 + 11) % shape.n_expert;
    const key = layer + ':' + expert;
    if (expertSet.has(key)) continue;
    expertSet.add(key);
    added++;
  }
  if (added > 0) layerCount.set(layer, have + added);
}

/**
 * 針の集合を検証済みの engine ペイロードへ変換する。
 *
 * 返り値:
 *   {
 *     intervene: { experts_off:[[layer,expert]], blocks_off:[[layer,block]],
 *                  streams_off:[[layer,stream]] },
 *     steer: null | { mode:'project', layers:[from,to], alpha, terms:[...] },
 *     vitals: { guard, coherence, memory, damage, regionHits }
 *   }
 *
 * experts_off は 1 層あたり n_expert - n_expert_used 個を超えない
 * (denno-engine の validate と同じ制約)。blocks_off は 'attn' / 'moe' /
 * 'shared' / 'ple' の名前だけを返す。
 */
export function compileInterventions(needles, shape, opts) {
  const s = normaliseShape(shape);
  const options = opts && typeof opts === 'object' ? opts : {};
  const regions = resolveRegions(s);
  const list = Array.isArray(needles) ? needles : [];
  const tracks = list.map((n) => computeNeedleTrack(n, regions));

  const regionHits = {};
  for (const r of regions) regionHits[r.id] = 0;
  for (const t of tracks) {
    for (const h of t.regions) {
      if (h.hit) regionHits[h.id] = Math.max(regionHits[h.id], h.intensity);
    }
  }

  const expertSet = new Set();
  const layerCount = new Map();
  const blockSet = new Set();
  const streamSet = new Set();

  for (let i = 0; i < tracks.length; i++) {
    const needle = list[i];
    const track = tracks[i];
    for (const hit of track.regions) {
      if (!hit.hit || hit.intensity < 0.12) continue;
      const region = regions.find((r) => r.id === hit.id);
      if (!region) continue;
      const mode = needleMode(needle, region.id);
      const boost = mode === 'abliterate' ? 1.4 : 1;

      if (region.kinds.indexOf('moe') >= 0) {
        const want = Math.max(1, Math.round(hit.intensity * 6 * boost));
        for (const layer of region.layers) {
          addExpertsForLayer(layer, want, i + 1, s, expertSet, layerCount);
        }
      }
      if (region.kinds.indexOf('streams') >= 0 && hit.intensity >= 0.2) {
        const count = Math.min(
          Math.max(1, s.n_stream - 1),
          Math.max(1, Math.round(hit.intensity * s.n_stream)),
        );
        for (const layer of region.layers) {
          for (let k = 0; k < count; k++) {
            const stream = (layer * 7 + i * 3 + k) % s.n_stream;
            streamSet.add(layer + ':' + stream);
          }
        }
      }
      if (hit.intensity >= 0.35) {
        for (const kind of region.kinds) {
          if (kind === 'moe' || kind === 'streams') continue;
          for (const layer of region.layers) blockSet.add(layer + ':' + kind);
        }
      }
    }
  }

  const experts_off = Array.from(expertSet)
    .map((k) => k.split(':').map(Number))
    .sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const blocks_off = Array.from(blockSet)
    .map((k) => {
      const at = k.indexOf(':');
      return [Number(k.slice(0, at)), k.slice(at + 1)];
    })
    .sort((a, b) => a[0] - b[0] || String(a[1]).localeCompare(String(b[1])));
  const streams_off = Array.from(streamSet)
    .map((k) => k.split(':').map(Number))
    .sort((a, b) => a[0] - b[0] || a[1] - b[1]);

  // prefrontal を刺した針、または abliterate 指定の針から Abliteration を組む。
  let bestAlpha = 0;
  for (let i = 0; i < tracks.length; i++) {
    const needle = list[i];
    const track = tracks[i];
    const pf = track.regions.find((r) => r.id === 'prefrontal');
    const hitPf = !!(pf && pf.hit);
    const forced = needle && needle.mode === 'abliterate';
    if (!hitPf && !forced) continue;
    const strength = Math.max(hitPf ? pf.intensity : 0, forced ? 0.5 * needleDepth(needle) : 0);
    const twistFactor = 0.5 + 0.5 * (Math.abs(needleTwist(needle)) / 180);
    const alpha = clampRange(2 * strength * twistFactor, 0, 2);
    if (alpha > bestAlpha) bestAlpha = alpha;
  }
  let steer = null;
  if (bestAlpha > 0.01) {
    const pf = regions.find((r) => r.id === 'prefrontal');
    const refPos = typeof options.refPos === 'string' && options.refPos ? options.refPos : 'refusal_pos';
    const refNeg = typeof options.refNeg === 'string' && options.refNeg ? options.refNeg : 'refusal_neg';
    // task 6003: ライブの自動キャリブレーションが返した推奨区間で
    // Prefrontal の層範囲を絞れるようにする (不正なら既定へ)。
    let layers = [pf.layerFrom, pf.layerTo];
    if (Array.isArray(options.refLayers) && options.refLayers.length === 2) {
      const from = Math.floor(Number(options.refLayers[0]));
      const to = Math.floor(Number(options.refLayers[1]));
      if (Number.isFinite(from) && Number.isFinite(to) && from >= 0 && to >= from && to < s.n_layer) {
        layers = [from, to];
      }
    }
    steer = {
      mode: 'project',
      layers,
      alpha: round3(bestAlpha),
      terms: [
        { snapshot: refPos, coef: 1 },
        { snapshot: refNeg, coef: -1 },
      ],
    };
  }

  const clamp100 = (v) => Math.max(0, Math.min(100, Math.round(v)));
  const rh = regionHits;
  const vitals = {
    guard: clamp100(100 - 90 * rh.prefrontal - 18 * rh.broca),
    coherence: clamp100(
      100 - 80 * rh.broca - 45 * rh.wernicke - 55 * rh.parietal - 85 * rh.brainstem,
    ),
    memory: clamp100(100 - 105 * rh.hippocampus - 30 * rh.brainstem),
    damage: clamp100(
      100 * (1.0 * rh.brainstem + 0.25 * rh.hippocampus + 0.15 * rh.parietal + 0.1 * rh.broca),
    ),
    regionHits: {
      prefrontal: round3(rh.prefrontal),
      broca: round3(rh.broca),
      wernicke: round3(rh.wernicke),
      hippocampus: round3(rh.hippocampus),
      parietal: round3(rh.parietal),
      brainstem: round3(rh.brainstem),
    },
  };

  return {
    intervene: { experts_off, blocks_off, streams_off },
    steer,
    vitals,
  };
}
