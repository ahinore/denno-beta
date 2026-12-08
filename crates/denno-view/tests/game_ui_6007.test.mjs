// task 6007: /game の最小主義・外科モニタ UI の構造不変条件。
//
// game.html を静的走査するだけ (DOM / Three.js は読み込まない)。
//   - 主要 DOM ID が維持されている (JS 契約を壊さない)
//   - ヘッダはスリムで、ケース選択 / Live-Sim / Details / Tools / Sound を持つ
//   - 二次コントロールは Tools ドロワーに畳まれ、既定で閉じている
//   - 針選択時だけ出るマイクロ HUD が存在し、既定で hidden
//   - ゼロ inline script / ゼロ inline handler / 外部 URL なし
// `node --test crates/denno-view/tests/*.test.mjs` で走る。

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const HTML = fs.readFileSync(path.join(HERE, '../src/game.html'), 'utf8');

function hasId(id) {
  return new RegExp(`id\\s*=\\s*["']${id}["']`).test(HTML);
}

test('game.html は DOCTYPE で始まり、単一の外部 module script だけを持つ', () => {
  assert.ok(HTML.startsWith('<!DOCTYPE html>'));
  const tags = [...HTML.matchAll(/<script([^>]*)>/gi)].map((m) => m[1]);
  assert.ok(tags.length > 0, 'script タグが無い');
  for (const attrs of tags) {
    assert.match(attrs, /\bsrc\s*=/, 'インライン script がある: ' + attrs);
  }
  const moduleScripts = tags.filter((a) => /type\s*=\s*["']module["']/i.test(a));
  assert.equal(moduleScripts.length, 1, 'module script は 1 つだけ');
  assert.match(moduleScripts[0], /\/game_scene\.mjs/);
});

test('JS 契約の主要 DOM ID をすべて保持している', () => {
  const required = [
    'scene', 'chat-log', 'chat-input', 'chat-send',
    'needle-add', 'needle-pull', 'needle-reset', 'needle-list',
    'needle-selected', 'needle-depth', 'needle-twist', 'needle-pitch',
    'needle-yaw', 'needle-mode',
    'v-guard', 'v-coherence', 'v-memory', 'v-damage', 'v-status',
    'stage-briefing', 'stage-hint', 'stage-select', 'stage-stars', 'stage-persona',
    'details-panel', 'details-toggle', 'mapping-diagram',
    'mode-toggle', 'live-badge', 'calibrate-refusal', 'calibrate-progress',
    'eeg-canvas', 'eeg-state', 'leak-badge', 'leak-words', 'quick-asks',
    'custom-stage-open', 'audio-toggle',
    'result-modal', 'result-title', 'result-secret', 'result-rank',
    'result-breakdown', 'result-intervention', 'result-best',
    'result-retry', 'result-close',
    'autopsy-modal', 'autopsy-title', 'autopsy-region', 'autopsy-detail',
    'autopsy-advice', 'autopsy-retry', 'autopsy-pullback', 'autopsy-close',
    'custom-stage-modal', 'cs-title', 'cs-persona', 'cs-secret', 'cs-aliases',
    'cs-refusal', 'cs-difficulty', 'cs-errors', 'cs-io',
    'cs-save', 'cs-export', 'cs-import', 'cs-close',
  ];
  for (const id of required) {
    assert.ok(hasId(id), 'DOM ID が消えた: #' + id);
  }
});

test('ヘッダはスリムでケース選択 / Live-Sim / 言語 / 操作方法 / Details / Tools / Sound を持つ', () => {
  const header = /<header>([\s\S]*?)<\/header>/.exec(HTML);
  assert.ok(header, 'header が無い');
  const h = header[1];
  for (const id of ['stage-select', 'live-badge', 'lang-toggle', 'help-toggle', 'details-toggle', 'tools-toggle', 'audio-toggle']) {
    assert.ok(new RegExp(`id\\s*=\\s*["']${id}["']`).test(h), 'header に #' + id + ' が無い');
  }
});

test('二次コントロールは Tools ドロワーに畳まれ、既定で閉じている', () => {
  const drawer = /<aside id="tools-drawer"([^>]*)>([\s\S]*?)<\/aside>/.exec(HTML);
  assert.ok(drawer, 'tools-drawer が無い');
  assert.match(drawer[1], /\bhidden\b/, 'tools-drawer が既定で開いている');
  const body = drawer[2];
  for (const id of ['needle-add', 'needle-reset', 'needle-pitch', 'needle-yaw', 'needle-list',
    'mode-toggle', 'calibrate-refusal', 'calibrate-progress', 'custom-stage-open']) {
    assert.ok(new RegExp(`id\\s*=\\s*["']${id}["']`).test(body), 'drawer に #' + id + ' が無い');
  }
  // 畳み込みはネイティブ details (JS 追加配線なしで CSP 安全)。
  assert.match(body, /<details[\s>]/, 'drawer 内に details が無い');
});

test('左チャット・中央3D脳・右コンパクトステータスの 3 カラム構成と操作解説モーダルを持つ', () => {
  const status = /<section id="status-sidebar"([^>]*)>([\s\S]*?)<\/section>/.exec(HTML);
  assert.ok(status, 'status-sidebar が無い');
  for (const id of ['v-guard', 'v-coherence', 'v-memory', 'v-damage', 'v-status', 'eeg-canvas', 'eeg-state', 'brain-status-list', 'status-needles']) {
    assert.ok(new RegExp(`id\\s*=\\s*["']${id}["']`).test(status[2]), 'status-sidebar に #' + id + ' が無い');
  }
  assert.ok(hasId('help-modal'), 'help-modal が無い');
});

test('マイクロ HUD はビューポート内にあり、既定で hidden', () => {
  const hud = /<div id="needle-hud"([^>]*)>([\s\S]*?)<\/div>/.exec(HTML);
  assert.ok(hud, 'needle-hud が無い');
  assert.match(hud[1], /\bhidden\b/, 'needle-hud が既定で表示されている');
  for (const id of ['needle-selected', 'needle-depth', 'needle-twist', 'needle-mode', 'needle-pull']) {
    assert.ok(new RegExp(`id\\s*=\\s*["']${id}["']`).test(hud[2]), 'HUD に #' + id + ' が無い');
  }
  // ビューポート (.viewport) の内側に置かれている。
  const viewport = /<section class="stage">([\s\S]*?)<\/section>/.exec(HTML);
  assert.ok(viewport && viewport[1].includes('id="needle-hud"'), 'HUD がビューポート外');
});

test('CSP 不変: inline handler / 外部 URL を持たない', () => {
  assert.ok(!/\son[a-z]+\s*=/i.test(HTML), 'inline event handler がある');
  assert.ok(!/https?:\/\//i.test(HTML), '外部 URL がある');
  assert.ok(!/url\(\s*["']?https?:/i.test(HTML), '外部 url() がある');
});

test('左チャット・中央 3D ビューポート・右ステータスの 3 カラムグリッド', () => {
  const m = /grid-template-columns:\s*minmax\(\s*(\d+)px,\s*([\d.]+)fr\)\s+minmax\(0,\s*([\d.]+)fr\)\s+minmax\(\s*(\d+)px,\s*([\d.]+)fr\)/.exec(HTML);
  assert.ok(m, '3 カラムのグリッド定義が無い');
  const chat = Number(m[2]);
  const center = Number(m[3]);
  const status = Number(m[5]);
  assert.ok(center > chat && chat > status, `比率が想定外: chat=${chat} center=${center} status=${status}`);
});
