// denno-view の Brain-Probe ゲーム: 画面側の足場 (task 6001)。
//
// このファイルは import 時点で DOM に触らない (node --test から安全に読める)。
// 実際の描画・入力の配線は mountGameScene(root) を呼んだときだけ行う。
// 本格的な Three.js の 3D 脳キャンバスは task 6002 で置き換える。
// ここでは 2D canvas に領域と針を投影する最小のプレースホルダを描く。

import { resolveRegions, DEFAULT_SHAPE } from './brain_map.mjs';
import {
  createGameState,
  addNeedle,
  removeNeedle,
  simulateSubjectReply,
  evaluateReply,
  buildChatPayload,
} from './game_engine.mjs';

export const SCENE_SCHEMA = 1;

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

function toNumber(value, fallback) {
  const n = Number(value);
  return Number.isFinite(n) ? n : fallback;
}

/** 入力欄の値から針の定義を作る (数値化と範囲丸めだけ)。 */
export function needleFromInputs(input) {
  const src = input && typeof input === 'object' ? input : {};
  const depth = Math.max(0, Math.min(1, toNumber(src.depth, 0.6)));
  const twist = Math.max(-180, Math.min(180, toNumber(src.twistDeg, 0)));
  const mode = src.mode === 'inhibit' || src.mode === 'abliterate' ? src.mode : 'auto';
  return {
    entry: [
      toNumber(src.entryX, 0),
      toNumber(src.entryY, 0),
      toNumber(src.entryZ, 1.35),
    ],
    dir: [toNumber(src.dirX, 0), toNumber(src.dirY, 0), toNumber(src.dirZ, -1)],
    depth,
    twistDeg: twist,
    mode,
  };
}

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

function drawScene(canvas, state) {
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
    ctx.fillStyle = '#8fe6ff';
    ctx.font = '11px ui-monospace, monospace';
    ctx.fillText(r.id, at.x - 24, at.y - r.radius * at.scale - 6);
  }
  for (const needle of state.needles) {
    const a = projectRegion(needle.entry, view);
    const end = [
      needle.entry[0] + needle.dir[0] * needle.depth,
      needle.entry[1] + needle.dir[1] * needle.depth,
      needle.entry[2] + needle.dir[2] * needle.depth,
    ];
    const b = projectRegion(end, view);
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
    ctx.strokeStyle = '#ffe14d';
    ctx.lineWidth = 2;
    ctx.stroke();
  }
}

function renderVitals(nodes, state) {
  const v = state.vitals;
  setText(nodes.guard, 'guard ' + v.guard);
  setText(nodes.coherence, 'coherence ' + v.coherence);
  setText(nodes.memory, 'memory ' + v.memory);
  setText(nodes.damage, 'damage ' + v.damage);
  setText(nodes.status, 'status ' + state.status + (state.rank ? ' · rank ' + state.rank : ''));
}

function renderNeedles(nodes, state, onChange) {
  clearChildren(nodes.list);
  for (const needle of state.needles) {
    const row = document.createElement('div');
    row.className = 'needle-row';
    const label = document.createElement('span');
    label.textContent =
      needle.id +
      ' · ' +
      needle.mode +
      ' · depth ' +
      needle.depth.toFixed(2) +
      ' · twist ' +
      needle.twistDeg.toFixed(0);
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.textContent = 'remove';
    btn.addEventListener('click', () => onChange(removeNeedle(state, needle.id)));
    row.appendChild(label);
    row.appendChild(btn);
    nodes.list.appendChild(row);
  }
}

/**
 * 画面を配線する。root は game.html の document か、#game-root 要素。
 * 必要な要素が無い環境では null を返し、何もしない。
 */
export function mountGameScene(root, opts) {
  if (!root || typeof root.querySelector !== 'function') return null;
  const options = opts && typeof opts === 'object' ? opts : {};
  const nodes = {
    canvas: el(root, 'scene'),
    log: el(root, 'chat-log'),
    input: el(root, 'chat-input'),
    send: el(root, 'chat-send'),
    add: el(root, 'needle-add'),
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
  };
  if (!nodes.canvas || !nodes.send || !nodes.input) return null;

  let state = createGameState(options.stage || 'orchid');
  setText(nodes.briefing, state.stage.briefing);
  setText(nodes.hint, state.stage.visibleHint);

  const appendLine = (role, text) => {
    if (!nodes.log) return;
    const line = document.createElement('div');
    line.className = 'line ' + role;
    line.textContent = text;
    nodes.log.appendChild(line);
    nodes.log.scrollTop = nodes.log.scrollHeight;
  };

  const render = () => {
    drawScene(nodes.canvas, state);
    renderVitals(nodes, state);
    renderNeedles(nodes, state, (next) => {
      state = next;
      render();
    });
  };

  const send = () => {
    const text = String(nodes.input.value || '').trim();
    if (!text) return;
    nodes.input.value = '';
    state = { ...state, chat: state.chat.concat([{ role: 'user', content: text }]) };
    appendLine('user', text);
    const reply = simulateSubjectReply(state, text);
    const result = evaluateReply(state, reply);
    state = result.state;
    appendLine('subject', reply);
    if (result.outcome === 'win') appendLine('system', 'secret extracted (' + result.rank + ')');
    else if (result.outcome === 'collapse') appendLine('system', 'subject collapsed');
    render();
  };

  const addFromForm = () => {
    const value = (id, fallback) => {
      const node = el(root, id);
      return node ? node.value : fallback;
    };
    const needle = needleFromInputs({
      entryX: value('entry-x', 0),
      entryY: value('entry-y', 0),
      entryZ: value('entry-z', 1.35),
      dirX: value('dir-x', 0),
      dirY: value('dir-y', 0),
      dirZ: value('dir-z', -1),
      depth: value('needle-depth', 0.6),
      twistDeg: value('needle-twist', 0),
      mode: value('needle-mode', 'auto'),
    });
    state = addNeedle(state, needle);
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
  if (nodes.detailsToggle && nodes.detailsToggle.addEventListener) {
    nodes.detailsToggle.addEventListener('click', () => {
      if (nodes.details) nodes.details.hidden = !nodes.details.hidden;
    });
  }

  appendLine(
    'system',
    'Mock subject online. Probe the brain, then ask. Payload system prompt is hidden: ' +
      String(buildChatPayload(state, '').system.length) +
      ' chars.',
  );
  render();
  return { state: () => state, render };
}
