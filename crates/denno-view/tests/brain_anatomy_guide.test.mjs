// task 6008: 3D 脳の各形状と LLM 機能の対訳ガイドの純データ / 純関数検証。
//
//   - Sculta 3D モデルの 11 パーツ ID がすべて解決する (実 .glb の part.name と一致)
//   - brain_map の 6 機能領域 ID がすべて解決する
//   - 各エントリが非空の日本語 / 英語 / 形状 / 解剖 / LLM / 針効果を持つ
//   - resolveGuideForHit が解剖パーツ優先・領域フォールバックで動く
//   - DOM / fetch / 外部 URL に触らない (node --test で安全に import できる)
//
// `node --test crates/denno-view/tests/*.test.mjs` で走る。

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  ANATOMY_GUIDE_SCHEMA,
  ANATOMY_IDS,
  REGION_IDS,
  getAnatomyGuide,
  listAnatomyGuides,
  listZoneGuides,
  listAllGuides,
  resolveGuideForHit,
} from '../src/brain_anatomy_guide.mjs';
import { parseGlb } from '../src/glb_loader.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const SRC = path.join(HERE, '../src/brain_anatomy_guide.mjs');

const JA = /[\u3040-\u30ff\u3400-\u9fff]/;
const HEX = /^#[0-9a-f]{6}$/i;
const GROUPS = new Set(['surface', 'deep', 'subcortical']);

// Sculta 3D モデルの実パーツ名 (11 個の水密メッシュ)。
const SCULTA_PARTS = [
  'cerebrum_left',
  'cerebrum_right',
  'cerebellum_left',
  'cerebellum_right',
  'cerebellum_vermis',
  'brainstem',
  'corpus_callosum',
  'thalamus',
  'hippocampus',
  'amygdala',
  'pituitary',
];

test('スキーマ定数と 11 パーツ / 6 領域の ID 一覧が揃っている', () => {
  assert.equal(ANATOMY_GUIDE_SCHEMA, 1);
  assert.deepEqual([...ANATOMY_IDS], SCULTA_PARTS);
  assert.deepEqual([...REGION_IDS], [
    'prefrontal',
    'broca',
    'wernicke',
    'hippocampus',
    'parietal',
    'brainstem',
  ]);
});

test('実 brain_sculta.glb の全パーツ名がガイドを持つ', () => {
  const buf = fs.readFileSync(path.join(HERE, '../src/assets/brain_sculta.glb'));
  const { parts } = parseGlb(buf);
  assert.equal(parts.length, SCULTA_PARTS.length, 'glb のパーツ数が 11 でない');
  for (const part of parts) {
    const guide = getAnatomyGuide(part.name);
    assert.ok(guide, 'glb パーツのガイドが無い: ' + part.name);
    assert.equal(guide.kind, 'anatomy', part.name + ' が anatomy でない');
  }
});

test('11 個の Sculta パーツはすべて非空の日本語 / 英語 / 説明を持つ', () => {
  const guides = listAnatomyGuides();
  assert.equal(guides.length, 11);
  assert.equal(new Set(guides.map((g) => g.id)).size, 11, 'ID が重複している');
  for (const id of SCULTA_PARTS) {
    const g = getAnatomyGuide(id);
    assert.ok(g, 'ガイドが無い: ' + id);
    assert.equal(g.id, id);
    assert.equal(g.kind, 'anatomy');
    assert.ok(GROUPS.has(g.group), id + ' の group が不正: ' + g.group);
    assert.ok(JA.test(g.jaName), id + ' の jaName に日本語が無い');
    assert.ok(g.enName.length > 0 && /[A-Za-z]/.test(g.enName), id + ' の enName が空');
    for (const field of ['shapeCue', 'anatomyRole', 'llmRole', 'probeEffect']) {
      assert.ok(typeof g[field] === 'string' && g[field].trim().length >= 8, id + '.' + field + ' が短すぎる');
      assert.ok(JA.test(g[field]), id + '.' + field + ' に日本語が無い');
    }
    assert.match(g.accentColor, HEX, id + ' の accentColor が不正');
  }
});

test('6 個の機能領域はすべて解決し、日本語 / 英語 / LLM 役割を持つ', () => {
  const zones = listZoneGuides();
  assert.equal(zones.length, 6);
  for (const id of REGION_IDS) {
    const g = resolveGuideForHit(null, id);
    assert.ok(g, '領域ガイドが無い: ' + id);
    assert.equal(g.id, id);
    assert.equal(g.kind, 'zone', id + ' が zone でない');
    assert.ok(GROUPS.has(g.group), id + ' の group が不正');
    assert.ok(JA.test(g.jaName), id + ' の jaName に日本語が無い');
    assert.ok(g.enName.length > 0);
    for (const field of ['shapeCue', 'anatomyRole', 'llmRole', 'probeEffect']) {
      assert.ok(g[field].trim().length >= 8, id + '.' + field + ' が短すぎる');
    }
    assert.match(g.accentColor, HEX);
  }
});

test('listAllGuides は 17 件 (11 解剖 + 6 領域) を返す', () => {
  assert.equal(listAllGuides().length, 17);
  assert.equal(listAllGuides().filter((g) => g.kind === 'anatomy').length, 11);
  assert.equal(listAllGuides().filter((g) => g.kind === 'zone').length, 6);
});

test('getAnatomyGuide は未知 ID / null を null にする', () => {
  for (const id of [null, undefined, '', 'nope', 'CEREBRUM_LEFT', 42]) {
    assert.equal(getAnatomyGuide(id), null, 'id=' + String(id));
  }
});

test('resolveGuideForHit は解剖パーツを優先し、領域へフォールバックする', () => {
  assert.equal(resolveGuideForHit('cerebrum_left', 'broca').id, 'cerebrum_left');
  assert.equal(resolveGuideForHit('hippocampus', 'prefrontal').kind, 'anatomy');
  assert.equal(resolveGuideForHit(null, 'broca').id, 'broca');
  // 同名でも、解剖パーツを指定しなければ領域側 (zone) を返す。
  assert.equal(resolveGuideForHit(null, 'hippocampus').kind, 'zone');
  assert.equal(resolveGuideForHit(null, 'brainstem').kind, 'zone');
  assert.equal(resolveGuideForHit('', 'wernicke').id, 'wernicke');
  assert.equal(resolveGuideForHit('unknown', 'parietal').id, 'parietal');
  assert.equal(resolveGuideForHit('unknown', 'unknown'), null);
  assert.equal(resolveGuideForHit(null, null), null);
});

test('モジュールは DOM / fetch / 外部 URL に触らない (純粋)', () => {
  const src = fs.readFileSync(SRC, 'utf8');
  assert.ok(!/\bdocument\b/.test(src), 'document を参照している');
  assert.ok(!/\bwindow\b/.test(src), 'window を参照している');
  assert.ok(!/\bfetch\s*\(/.test(src), 'fetch を呼んでいる');
  assert.ok(!/https?:\/\//.test(src), '外部 URL を含む');
  assert.ok(!/\bimport\s+.*from\s+['"]three/.test(src), 'Three.js を import している');
});

test('表在 / 深部のグループ分けが期待どおり', () => {
  const surface = listAnatomyGuides().filter((g) => g.group === 'surface').map((g) => g.id);
  const deep = listAnatomyGuides().filter((g) => g.group !== 'surface').map((g) => g.id);
  for (const id of ['cerebrum_left', 'cerebrum_right', 'cerebellum_left', 'cerebellum_right',
    'cerebellum_vermis', 'brainstem', 'pituitary']) {
    assert.ok(surface.includes(id), id + ' が表在に無い');
  }
  for (const id of ['corpus_callosum', 'thalamus', 'hippocampus', 'amygdala']) {
    assert.ok(deep.includes(id), id + ' が深部に無い');
  }
});

test('/game の画面がガイド DOM とモジュール import を配線している', () => {
  const html = fs.readFileSync(path.join(HERE, '../src/game.html'), 'utf8');
  const scene = fs.readFileSync(path.join(HERE, '../src/game_scene.mjs'), 'utf8');
  for (const id of [
    'anatomy-guide', 'anatomy-card', 'anatomy-card-title', 'anatomy-card-shape',
    'anatomy-card-anatomy', 'anatomy-card-llm', 'anatomy-card-probe',
    'anatomy-tooltip', 'anatomy-tooltip-ja', 'anatomy-tooltip-en', 'anatomy-tooltip-llm',
    'inspect-toggle',
  ]) {
    assert.ok(new RegExp(`id\\s*=\\s*["']${id}["']`).test(html), 'game.html に #' + id + ' が無い');
  }
  // ツールチップはビューポート内、ガイドは Details パネル内。
  const viewport = /<div class="viewport">([\s\S]*?)<div class="vitals">/.exec(html);
  assert.ok(viewport && viewport[1].includes('id="anatomy-tooltip"'), 'ツールチップがビューポート外');
  const details = /<div id="details-panel"([^>]*)>([\s\S]*?)<div class="legend">/.exec(html);
  assert.ok(details && details[2].includes('id="anatomy-guide"'), '構造ガイドが Details パネル外');
  // 画面側はガイドの純関数を import して使う。
  assert.match(scene, /from\s+['"]\.\/brain_anatomy_guide\.mjs['"]/);
  for (const fn of ['getAnatomyGuide', 'listAnatomyGuides', 'resolveGuideForHit']) {
    assert.ok(scene.includes(fn), 'game_scene.mjs が ' + fn + ' を使っていない');
  }
});
