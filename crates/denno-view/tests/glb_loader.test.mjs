import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import test from 'node:test';
import assert from 'node:assert/strict';
import { parseGlb, computeCorticalShading } from '../src/glb_loader.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const GLB_PATH = path.resolve(__dirname, '../src/assets/brain_sculta.glb');

const EXPECTED_PARTS = [
  'amygdala',
  'brainstem',
  'cerebellum_left',
  'cerebellum_right',
  'cerebellum_vermis',
  'cerebrum_left',
  'cerebrum_right',
  'corpus_callosum',
  'hippocampus',
  'pituitary',
  'thalamus',
];

test('brain_sculta.glb parses cleanly into all 11 named anatomical parts', () => {
  const bytes = fs.readFileSync(GLB_PATH);
  assert.ok(bytes.byteLength > 100_000, 'GLB should contain sculpted geometry');
  const { parts } = parseGlb(bytes);
  const names = parts.map((p) => p.name).sort();
  assert.deepEqual(names, EXPECTED_PARTS);

  for (const part of parts) {
    assert.ok(part.positions instanceof Float32Array && part.positions.length >= 90);
    assert.ok(part.normals instanceof Float32Array && part.normals.length === part.positions.length);
    assert.ok(part.indices && part.indices.length >= 90);
    for (let i = 0; i < Math.min(30, part.positions.length); i++) {
      assert.ok(Number.isFinite(part.positions[i]), `finite position in ${part.name}`);
    }
  }
});

test('computeCorticalShading produces bounded sulcal AO colors and UVs', () => {
  const bytes = fs.readFileSync(GLB_PATH);
  const { parts } = parseGlb(bytes);
  const left = parts.find((p) => p.name === 'cerebrum_left');
  const sh = computeCorticalShading(left.positions, left.normals, left.indices, 'cortex');
  assert.equal(sh.colors.length, left.positions.length);
  assert.equal(sh.uvs.length, (left.positions.length / 3) * 2);
  let minR = 1, maxR = 0;
  for (let i = 0; i < sh.colors.length; i += 3) {
    const r = sh.colors[i];
    assert.ok(r >= 0 && r <= 1 && Number.isFinite(r));
    if (r < minR) minR = r;
    if (r > maxR) maxR = r;
  }
  assert.ok(maxR - minR > 0.25, 'expected clear contrast between gyral crowns and sulcal crevices');
});

test('parseGlb rejects truncated or invalid buffers cleanly', () => {
  assert.throws(() => parseGlb(new Uint8Array(8)), /too short/);
  const bad = new Uint8Array(32);
  assert.throws(() => parseGlb(bad), /invalid magic/);
});
