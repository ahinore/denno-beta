// denno-view: Zero-dependency binary glTF 2.0 (.glb) parser & cortical shading helper.
//
// Designed for our Sculta-sculpted multi-part anatomical brain (`assets/brain_sculta.glb`).
// Pure ES module (zero DOM / Three.js top-level imports), safely testable under `node --test`.

const GLB_MAGIC = 0x46546c67; // "glTF"
const CHUNK_JSON = 0x4e4f534a; // "JSON"
const CHUNK_BIN = 0x004e4942; // "BIN\0"

const COMP_TYPE_BYTES = Object.freeze({
  5120: 1, // BYTE
  5121: 1, // UNSIGNED_BYTE
  5122: 2, // SHORT
  5123: 2, // UNSIGNED_SHORT
  5125: 4, // UNSIGNED_INT
  5126: 4, // FLOAT
});

const TYPE_COMPONENTS = Object.freeze({
  SCALAR: 1,
  VEC2: 2,
  VEC3: 3,
  VEC4: 4,
  MAT4: 16,
});

function readAccessor(json, binBytes, accessorIndex) {
  const acc = json.accessors && json.accessors[accessorIndex];
  if (!acc) throw new Error(`glb: missing accessor ${accessorIndex}`);
  const bv = json.bufferViews && json.bufferViews[acc.bufferView];
  if (!bv) throw new Error(`glb: missing bufferView ${acc.bufferView}`);
  const compCount = TYPE_COMPONENTS[acc.type];
  const compBytes = COMP_TYPE_BYTES[acc.componentType];
  if (!compCount || !compBytes) {
    throw new Error(`glb: unsupported accessor type=${acc.type} comp=${acc.componentType}`);
  }
  const count = acc.count >>> 0;
  const elemBytes = compCount * compBytes;
  // byteOffset / byteStride は非負整数でなければならない (glTF 2.0)。負値や
  // 小数をそのまま DataView に渡すと RangeError が漏れるので、ここで fail-closed
  // に落とす。byteStride は要素サイズ以上 (インターリーブ時のみ指定) を要求する。
  const bvOffset = bv.byteOffset == null ? 0 : bv.byteOffset;
  const accOffset = acc.byteOffset == null ? 0 : acc.byteOffset;
  const stride = bv.byteStride == null ? elemBytes : bv.byteStride;
  if (
    !Number.isInteger(bvOffset) || bvOffset < 0 ||
    !Number.isInteger(accOffset) || accOffset < 0 ||
    !Number.isInteger(stride) || stride < elemBytes
  ) {
    throw new Error(`glb: accessor ${accessorIndex} has invalid offset/stride`);
  }
  const baseOffset = bvOffset + accOffset;
  const totalElems = count * compCount;

  if (baseOffset + (count > 0 ? (count - 1) * stride + elemBytes : 0) > binBytes.byteLength) {
    throw new Error(`glb: accessor ${accessorIndex} out of bounds`);
  }

  const dv = new DataView(binBytes.buffer, binBytes.byteOffset, binBytes.byteLength);
  let out;
  if (acc.componentType === 5126) out = new Float32Array(totalElems);
  else if (acc.componentType === 5125) out = new Uint32Array(totalElems);
  else if (acc.componentType === 5123) out = new Uint16Array(totalElems);
  else if (acc.componentType === 5121) out = new Uint8Array(totalElems);
  else if (acc.componentType === 5122) out = new Int16Array(totalElems);
  else out = new Int8Array(totalElems);

  for (let i = 0; i < count; i++) {
    const rowOff = baseOffset + i * stride;
    const dst = i * compCount;
    for (let c = 0; c < compCount; c++) {
      const off = rowOff + c * compBytes;
      if (acc.componentType === 5126) out[dst + c] = dv.getFloat32(off, true);
      else if (acc.componentType === 5125) out[dst + c] = dv.getUint32(off, true);
      else if (acc.componentType === 5123) out[dst + c] = dv.getUint16(off, true);
      else if (acc.componentType === 5121) out[dst + c] = dv.getUint8(off);
      else if (acc.componentType === 5122) out[dst + c] = dv.getInt16(off, true);
      else out[dst + c] = dv.getInt8(off);
    }
  }
  return { data: out, count, compCount, componentType: acc.componentType, min: acc.min || null, max: acc.max || null };
}

/**
 * Parse a binary glTF 2.0 (.glb) buffer into plain typed-array part descriptors.
 * @param {ArrayBuffer|Uint8Array} input
 * @returns {{ parts: Array<{ name: string, positions: Float32Array, normals: Float32Array|null, uvs: Float32Array|null, indices: Uint16Array|Uint32Array|null, color: number[], roughness: number, metallic: number, translation: number[]|null, scale: number[]|null, rotation: number[]|null }> }}
 */
export function parseGlb(input) {
  const bytes = input instanceof Uint8Array
    ? input
    : new Uint8Array(input instanceof ArrayBuffer ? input : input.buffer);
  if (bytes.byteLength < 20) throw new Error('glb: file too short');

  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const magic = dv.getUint32(0, true);
  const version = dv.getUint32(4, true);
  const totalLen = dv.getUint32(8, true);
  if (magic !== GLB_MAGIC) throw new Error(`glb: invalid magic 0x${magic.toString(16)}`);
  if (version !== 2) throw new Error(`glb: unsupported version ${version}`);
  if (totalLen > bytes.byteLength) throw new Error('glb: truncated buffer');

  let json = null;
  let binBytes = null;
  let offset = 12;
  while (offset + 8 <= totalLen) {
    const chunkLen = dv.getUint32(offset, true);
    const chunkType = dv.getUint32(offset + 4, true);
    offset += 8;
    if (offset + chunkLen > totalLen) throw new Error('glb: chunk exceeds total length');
    if (chunkType === CHUNK_JSON) {
      const text = new TextDecoder('utf-8').decode(bytes.subarray(offset, offset + chunkLen));
      json = JSON.parse(text);
    } else if (chunkType === CHUNK_BIN) {
      binBytes = bytes.subarray(offset, offset + chunkLen);
    }
    offset += chunkLen;
  }
  if (!json || !binBytes) throw new Error('glb: missing JSON or BIN chunk');

  const nodes = Array.isArray(json.nodes) ? json.nodes : [];
  const meshes = Array.isArray(json.meshes) ? json.meshes : [];
  const materials = Array.isArray(json.materials) ? json.materials : [];
  const parts = [];

  for (let ni = 0; ni < nodes.length; ni++) {
    const node = nodes[ni];
    if (node == null || typeof node.mesh !== 'number') continue;
    const mesh = meshes[node.mesh];
    if (!mesh || !Array.isArray(mesh.primitives) || mesh.primitives.length === 0) continue;
    const prim = mesh.primitives[0];
    const attrs = prim.attributes || {};
    if (typeof attrs.POSITION !== 'number') continue;

    const posAcc = readAccessor(json, binBytes, attrs.POSITION);
    const normAcc = typeof attrs.NORMAL === 'number' ? readAccessor(json, binBytes, attrs.NORMAL) : null;
    const uvAcc = typeof attrs.TEXCOORD_0 === 'number' ? readAccessor(json, binBytes, attrs.TEXCOORD_0) : null;
    const idxAcc = typeof prim.indices === 'number' ? readAccessor(json, binBytes, prim.indices) : null;

    const matDef = typeof prim.material === 'number' ? materials[prim.material] : null;
    const pbr = (matDef && matDef.pbrMetallicRoughness) || {};
    const baseCol = Array.isArray(pbr.baseColorFactor) ? pbr.baseColorFactor.slice(0, 4) : [0.85, 0.68, 0.65, 1.0];
    const roughness = typeof pbr.roughnessFactor === 'number' ? pbr.roughnessFactor : 0.35;
    const metallic = typeof pbr.metallicFactor === 'number' ? pbr.metallicFactor : 0.0;

    parts.push({
      name: String(node.name || mesh.name || `part_${ni}`),
      positions: posAcc.data,
      normals: normAcc ? normAcc.data : null,
      uvs: uvAcc ? uvAcc.data : null,
      indices: idxAcc ? idxAcc.data : null,
      color: baseCol,
      roughness,
      metallic,
      translation: Array.isArray(node.translation) ? node.translation.slice(0, 3) : null,
      rotation: Array.isArray(node.rotation) ? node.rotation.slice(0, 4) : null,
      scale: Array.isArray(node.scale) ? node.scale.slice(0, 3) : null,
    });
  }

  return { parts };
}

/**
 * Compute anatomical sulcal ambient occlusion vertex colors and spherical UVs directly
 * from a Sculta brain part's 3D vertex positions and normals (pure math, DOM-free).
 *
 * Uses discrete Laplacian mean-curvature concavity: vertices sitting inside deep sulcal
 * crevices have neighbor centroids shifted OUTWARD along the vertex normal (positive
 * dot product), shading sulci dark rich crimson-rose while keeping gyral crowns warm wet pink.
 */
export function computeCorticalShading(positions, normals, indices, kind = 'cortex') {
  const nVerts = (positions.length / 3) | 0;
  const colors = new Float32Array(nVerts * 3);
  const uvs = new Float32Array(nVerts * 2);
  // NaN / Infinity の頂点座標・法線は 0 として扱う。汚染された入力で
  // 色・UV が NaN に伝播しないようにする (描画側は有限値だけを前提にする)。
  const num = (v) => (Number.isFinite(v) ? v : 0);

  // Accumulate neighbor position sums for discrete Laplacian concavity
  const sumX = new Float32Array(nVerts);
  const sumY = new Float32Array(nVerts);
  const sumZ = new Float32Array(nVerts);
  const deg = new Uint16Array(nVerts);

  if (indices && indices.length >= 3) {
    for (let i = 0; i < indices.length; i += 3) {
      const a = indices[i];
      const b = indices[i + 1];
      const c = indices[i + 2];
      const ax = num(positions[a * 3]), ay = num(positions[a * 3 + 1]), az = num(positions[a * 3 + 2]);
      const bx = num(positions[b * 3]), by = num(positions[b * 3 + 1]), bz = num(positions[b * 3 + 2]);
      const cx = num(positions[c * 3]), cy = num(positions[c * 3 + 1]), cz = num(positions[c * 3 + 2]);
      sumX[a] += bx + cx; sumY[a] += by + cy; sumZ[a] += bz + cz; deg[a] += 2;
      sumX[b] += cx + ax; sumY[b] += cy + ay; sumZ[b] += cz + az; deg[b] += 2;
      sumX[c] += ax + bx; sumY[c] += ay + by; sumZ[c] += az + bz; deg[c] += 2;
    }
  }

  // Compute centroid for clean spherical UVs
  let midX = 0, midY = 0, midZ = 0;
  for (let i = 0; i < nVerts; i++) {
    midX += num(positions[i * 3]);
    midY += num(positions[i * 3 + 1]);
    midZ += num(positions[i * 3 + 2]);
  }
  if (nVerts > 0) { midX /= nVerts; midY /= nVerts; midZ /= nVerts; }

  // Palette tuned for realistic wet living brain tissue under 3-point surgical lighting
  const pal = kind === 'cerebellum'
    ? { crown: [0.80, 0.57, 0.53], sulcus: [0.30, 0.12, 0.14], gain: 95.0 }
    : kind === 'brainstem'
      ? { crown: [0.87, 0.78, 0.73], sulcus: [0.58, 0.45, 0.42], gain: 45.0 }
      : { crown: [0.89, 0.67, 0.63], sulcus: [0.32, 0.11, 0.13], gain: 72.0 };

  for (let i = 0; i < nVerts; i++) {
    const px = num(positions[i * 3]);
    const py = num(positions[i * 3 + 1]);
    const pz = num(positions[i * 3 + 2]);

    // Spherical UV around part centroid (for pial micro-vessel & wet roughness maps)
    const dx = px - midX, dy = py - midY, dz = pz - midZ;
    const len = Math.hypot(dx, dy, dz) || 1;
    uvs[i * 2] = 0.5 + Math.atan2(dz, dx) / (2 * Math.PI);
    uvs[i * 2 + 1] = 0.5 - Math.asin(Math.max(-1, Math.min(1, dy / len))) / Math.PI;

    let concavity = 0;
    const d = deg[i];
    if (d > 0 && normals) {
      const lx = sumX[i] / d - px;
      const ly = sumY[i] / d - py;
      const lz = sumZ[i] / d - pz;
      const nx = num(normals[i * 3]);
      const ny = num(normals[i * 3 + 1]);
      const nz = num(normals[i * 3 + 2]);
      // Positive laplacian dot normal => concave sulcus floor; negative => convex gyral crown
      concavity = lx * nx + ly * ny + lz * nz;
    }

    // Map concavity -> smooth t in [0 (deep dark sulcus), 1 (bright plump gyral crown)]
    const raw = 0.62 - concavity * pal.gain;
    const t = raw < 0 ? 0 : raw > 1 ? 1 : raw;
    const s = t * t * (3 - 2 * t);
    colors[i * 3]     = pal.sulcus[0] + (pal.crown[0] - pal.sulcus[0]) * s;
    colors[i * 3 + 1] = pal.sulcus[1] + (pal.crown[1] - pal.sulcus[1]) * s;
    colors[i * 3 + 2] = pal.sulcus[2] + (pal.crown[2] - pal.sulcus[2]) * s;
  }

  return { colors, uvs };
}
