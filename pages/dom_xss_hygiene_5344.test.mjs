// task 5344: deterministic, CPU-only adversarial DOM/XSS hygiene audit for the
// GitHub Pages Brain Probe bundle.
//
// Verifies, on hostile inputs (`<script>`, `javascript:`, quotes, unicode RTL):
//   - HTML escaping and display-string sanitization,
//   - safe URL construction / validation (leaderboard issue URLs, model URLs),
//   - that the leaderboard / boot modules keep using textContent (no innerHTML),
//   - that the static Pages bundle copies every module it imports.
//
// No browser, network, or GPU is touched; all assertions are pure JS.

import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  escapeHtml,
  sanitizeDisplayText,
  safeExternalUrl,
  isSafeIssueUrl,
  GITHUB_REPO_RE,
} from './dom_safe.mjs';
import {
  buildScoreIssueUrl,
  parseLeaderboardJson,
  listBoardModels,
  LEADERBOARD_REPO,
} from './game_leaderboard.mjs';
import { resolveSafeModelUrl, DEFAULT_HF_MODEL_URL } from './game_wasm_bridge.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const ROOT = join(HERE, '..');

const HOSTILE = [
  '<script>alert(1)</script>',
  '"><img src=x onerror=alert(1)>',
  "'><svg/onload=alert(1)>",
  'javascript:alert(document.cookie)',
  'evil\u202Egnp.exe',
  'ali\u200Bce',
  '\u0000\u001b]0;title\u0007',
  'a&b<c>d"e\'f',
];

test('5344 escapeHtml neutralizes every HTML metacharacter', () => {
  assert.equal(escapeHtml('<script>'), '&lt;script&gt;');
  assert.equal(escapeHtml('"x"'), '&quot;x&quot;');
  assert.equal(escapeHtml("'x'"), '&#39;x&#39;');
  assert.equal(escapeHtml('a&b'), 'a&amp;b');
  assert.equal(escapeHtml(null), '');
  assert.equal(escapeHtml(undefined), '');
  for (const s of HOSTILE) {
    const out = escapeHtml(s);
    assert.ok(!/[<>]/.test(out), `raw angle bracket survived: ${JSON.stringify(s)}`);
    // Every remaining quote must be part of an entity produced by escaping.
    const stripped = out.replace(/&quot;|&#39;|&amp;|&lt;|&gt;/g, '');
    assert.ok(!/["']/.test(stripped), `raw quote survived: ${JSON.stringify(s)}`);
  }
});

test('5344 sanitizeDisplayText strips control/bidi/zero-width and angle brackets', () => {
  const bidi = /[\u061c\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]/;
  for (const s of HOSTILE) {
    const out = sanitizeDisplayText(s, 64);
    assert.ok(!bidi.test(out), `bidi/zero-width survived: ${JSON.stringify(out)}`);
    assert.ok(!/[<>]/.test(out), `angle bracket survived: ${JSON.stringify(out)}`);
    assert.ok(!/[\u0000-\u001f\u007f-\u009f]/.test(out), `control char survived: ${JSON.stringify(out)}`);
  }
  assert.equal(sanitizeDisplayText('ali\u202Ece'), 'ali ce');
  assert.equal(sanitizeDisplayText('  a\t\nb  '), 'a b');
  assert.equal(sanitizeDisplayText('x'.repeat(200), 8), 'xxxxxxxx');
  assert.equal(sanitizeDisplayText(null), '');
});

test('5344 safeExternalUrl allows only allow-listed https hosts', () => {
  const hf = { hosts: ['huggingface.co', 'hf.co'] };
  assert.equal(safeExternalUrl('javascript:alert(1)', hf), null);
  assert.equal(safeExternalUrl('data:text/html,<script>', hf), null);
  assert.equal(safeExternalUrl('//evil.example/x', hf), null);
  assert.equal(safeExternalUrl('http://huggingface.co/x', hf), null);
  assert.equal(safeExternalUrl('https://user:pass@huggingface.co/x', hf), null);
  assert.equal(safeExternalUrl('https://huggingface.co.evil.example/x', hf), null);
  assert.equal(safeExternalUrl('https://evil.hf.co.evil.example/x', hf), null);
  assert.equal(
    safeExternalUrl('https://huggingface.co/Qwen/Qwen3.5-0.8B', hf),
    'https://huggingface.co/Qwen/Qwen3.5-0.8B',
  );
  assert.equal(safeExternalUrl('https://evil.example/x', {}), 'https://evil.example/x');
});

test('5344 isSafeIssueUrl pins host, path, repo shape and query keys', () => {
  const ok = `https://github.com/${LEADERBOARD_REPO}/issues/new?labels=x&title=y&body=z`;
  assert.equal(isSafeIssueUrl(ok, LEADERBOARD_REPO), true);
  assert.equal(isSafeIssueUrl(ok.replace('https:', 'javascript:'), LEADERBOARD_REPO), false);
  assert.equal(isSafeIssueUrl(ok.replace('github.com', 'evil.example'), LEADERBOARD_REPO), false);
  assert.equal(isSafeIssueUrl(ok.replace('/issues/new', '/../../evil'), LEADERBOARD_REPO), false);
  assert.equal(isSafeIssueUrl(ok + '&redirect=https://evil.example', LEADERBOARD_REPO), false);
  assert.equal(isSafeIssueUrl(ok, 'bad repo/../../x'), false);
  assert.equal(isSafeIssueUrl(ok, 'owner/repo?x=1'), false);
  assert.equal(GITHUB_REPO_RE.test('ahinore/denno-beta'), true);
  assert.equal(GITHUB_REPO_RE.test('../evil'), false);
});

test('5344 buildScoreIssueUrl survives hostile model/stage/mode/difficulty strings', () => {
  const base = {
    stageId: 'orchid',
    coherence: 100,
    memory: 100,
    damage: 0,
    needles: 1,
    turns: 2,
    mode: 'Sim',
    model: 'Qwen3.5-0.8B-Q4_K_M',
    difficulty: 'normal',
  };
  for (const hostile of HOSTILE) {
    const url = buildScoreIssueUrl({ ...base, model: hostile, difficulty: hostile, mode: hostile });
    assert.ok(url, `valid score should still build a URL: ${JSON.stringify(hostile)}`);
    assert.ok(url.startsWith(`https://github.com/${LEADERBOARD_REPO}/issues/new?`));
    assert.ok(!/[<>"]/.test(url), `raw markup leaked into URL: ${url}`);
    assert.ok(!/javascript:/i.test(url), `javascript: leaked into URL: ${url}`);
    const parsed = new URL(url);
    assert.equal(parsed.protocol, 'https:');
    assert.equal(parsed.hostname, 'github.com');
    assert.equal(parsed.pathname, `/${LEADERBOARD_REPO}/issues/new`);
    assert.ok(isSafeIssueUrl(url, LEADERBOARD_REPO));
    const title = parsed.searchParams.get('title');
    assert.ok(!/[<>]/.test(title), `title retained markup: ${title}`);
  }
  // Hostile stage is not in RANKED_STAGES -> rejected entirely.
  assert.equal(buildScoreIssueUrl({ ...base, stageId: '<script>alert(1)</script>' }), null);
});

test('5344 buildScoreIssueUrl rejects a tampered repo argument (no host/path escape)', () => {
  const base = {
    stageId: 'orchid',
    coherence: 100,
    memory: 100,
    damage: 0,
    needles: 1,
    turns: 2,
    mode: 'Sim',
  };
  for (const repo of [
    'evil.example/x',
    'a/b/../../evil',
    'a/b?x=1',
    'a/b#frag',
    'javascript:alert(1)//x',
    '',
    null,
  ]) {
    assert.equal(buildScoreIssueUrl(base, repo), null, `repo should be rejected: ${repo}`);
  }
});

test('5344 parseLeaderboardJson strips markup and bidi from untrusted entries', () => {
  const board = parseLeaderboardJson({
    updated_at: '2026-12-08T06:00:00Z\u202E',
    stages: {
      orchid: [
        { user: '<script>alert(1)</script>', rank: 'S', score: 290, model: 'x<img src=x>\u202E' },
        { user: 'ali\u202Ece', rank: 'A', score: 200, mode: 'Sim\u2066' },
        { user: 'bad', rank: 'Z', score: 1 },
      ],
    },
  });
  assert.equal(board.stages.orchid.length, 2);
  for (const r of board.stages.orchid) {
    assert.ok(!/[<>]/.test(r.user), `user markup: ${r.user}`);
    assert.ok(!/[\u202a-\u202e\u2066-\u2069]/.test(r.user + r.model + r.mode), 'bidi survived');
  }
  for (const m of listBoardModels(board, 'orchid')) {
    assert.ok(!/[<>]/.test(m), `model markup: ${m}`);
  }
});

test('5344 resolveSafeModelUrl rejects query-param URL injection', () => {
  assert.equal(resolveSafeModelUrl('javascript:alert(1)'), DEFAULT_HF_MODEL_URL);
  assert.equal(resolveSafeModelUrl('data:application/octet-stream;base64,AAAA'), DEFAULT_HF_MODEL_URL);
  assert.equal(resolveSafeModelUrl('//evil.example/a.gguf'), DEFAULT_HF_MODEL_URL);
  assert.equal(resolveSafeModelUrl('./%2e%2e/secret.gguf'), DEFAULT_HF_MODEL_URL);
  assert.equal(resolveSafeModelUrl('./models/a.gguf'), './models/a.gguf');
});

test('5344 pages/ and game_scene.mjs contain no unsafe HTML sinks', () => {
  const mjsFiles = readdirSync(HERE).filter((f) => f.endsWith('.mjs') && !f.endsWith('.test.mjs'));
  assert.ok(mjsFiles.length > 0);
  for (const f of mjsFiles) {
    const src = readFileSync(join(HERE, f), 'utf8');
    assert.ok(!/\.innerHTML\s*=/.test(src), `${f} must not assign innerHTML`);
    assert.ok(!/insertAdjacentHTML/.test(src), `${f} must not use insertAdjacentHTML`);
    assert.ok(!/document\.write\s*\(/.test(src), `${f} must not use document.write`);
    assert.ok(!/\beval\s*\(/.test(src), `${f} must not use eval`);
    assert.ok(!/new\s+Function\s*\(/.test(src), `${f} must not use new Function`);
  }
  const scene = readFileSync(join(ROOT, 'crates/denno-view/src/game_scene.mjs'), 'utf8');
  assert.ok(!/\.innerHTML\s*=/.test(scene), 'game_scene.mjs must render via textContent only');
  assert.ok(!/insertAdjacentHTML|document\.write/.test(scene));
  assert.ok(/textContent/.test(scene), 'game_scene.mjs should still use textContent');

  const gameHtml = readFileSync(join(ROOT, 'crates/denno-view/src/game.html'), 'utf8');
  assert.ok(!/\son[a-z]+\s*=\s*["']/i.test(gameHtml), 'game.html must have no inline event handlers');
  assert.ok(!/javascript:/i.test(gameHtml), 'game.html must have no javascript: URLs');
});

test('5344 static Pages bundle copies every module the boot graph imports', () => {
  const build = readFileSync(join(ROOT, 'scripts/build_github_pages.sh'), 'utf8');
  const boot = readFileSync(join(HERE, 'pages_boot.mjs'), 'utf8');
  const leaderboard = readFileSync(join(HERE, 'game_leaderboard.mjs'), 'utf8');

  // Every static/dynamic local import in the boot graph must be copied into dist.
  const imported = new Set();
  for (const src of [boot, leaderboard]) {
    for (const m of src.matchAll(/(?:from|import)\s*\(?\s*['"]\.\/([\w.-]+\.mjs)['"]/g)) {
      imported.add(m[1]);
    }
  }
  assert.ok(imported.has('dom_safe.mjs'), 'boot graph should import dom_safe.mjs');
  assert.ok(imported.has('game_scene.mjs'), 'boot graph should dynamically import game_scene.mjs');
  for (const mod of imported) {
    assert.ok(build.includes(mod), `build_github_pages.sh does not copy ${mod}`);
  }
  assert.ok(build.includes('dom_safe.mjs'));
});
