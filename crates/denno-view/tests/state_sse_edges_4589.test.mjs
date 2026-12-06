// task 4589: denno-view の JS 側 SSE 状態機械の端ケース (Rust 側
// view_state_sse_edges_4589.rs と対になる Node テスト)。
//
// Rust テストは「view が上流 SSE をバイト透過すること」を見る。こちらは
// ブラウザ (/chat) がそのバイト列をどう解釈するか、つまり
//   - 空の `data:` 行 / 複数 `data:` 行 / コメントのみの keepalive
//   - UTF-8 を 1 バイトずつ断片化したときの TextDecoder(stream) + パーサ
//   - イベント途中の EOF (区切り無し) と壊れた JSON
//   - 空状態からの開始と、大量イベントを流した後のバッファ有界性
// を固定する。DOM には触らない。
import test from 'node:test';
import assert from 'node:assert/strict';

import { applyChatEvent, createSseParser, parseSseBlock } from '../src/chat.mjs';

// ブラウザの chat.html と同じ読み方: TextDecoder(stream:true) → parser.push。
// デコーダは 1 個を使い回す (毎回作るとマルチバイトの途中で U+FFFD になる)。
function makeBytePusher(parser) {
  const dec = new TextDecoder();
  return (bytes) => parser.push(dec.decode(bytes, { stream: true }));
}

test('SSE: 空の data 行だけのブロックはイベントにならない', () => {
  const p = createSseParser();
  assert.deepEqual(p.push('data:\n\n'), []);
  assert.deepEqual(p.push('data: \n\n'), []);
  assert.deepEqual(p.push('data:\r\n\r\n'), []);
  assert.equal(p.pending(), '');
  // 空 data 行が 2 本なら data は "\n" (空文字ではない) なのでイベントになる。
  assert.deepEqual(p.push('data:\ndata:\n\n'), [{ event: 'message', data: '\n' }]);
  assert.equal(p.pending(), '');
});

test('SSE: 空 data 行と実 data 行が同居すると改行込みの data になる', () => {
  // 仕様どおり、空行は空文字として連結される (先頭に \n が付く)。
  const p = createSseParser();
  assert.deepEqual(p.push('data:\ndata: x\n\n'), [{ event: 'message', data: '\nx' }]);
});

test('SSE: 複数 data 行は \\n で連結される', () => {
  const p = createSseParser();
  assert.deepEqual(p.push('event: note\ndata: alpha\ndata: beta\ndata: gamma\n\n'), [
    { event: 'note', data: 'alpha\nbeta\ngamma' },
  ]);
  // 行をまたいだ JSON も連結後に妥当なら通る。
  const ev = parseSseBlock('data: {"a":\ndata: 1}');
  assert.deepEqual(ev, { event: 'message', data: '{"a":\n1}' });
  assert.deepEqual(applyChatEvent({}, ev), null, '未知 type は null (例外にしない)');
});

test('SSE: コメントのみの keepalive はイベントにならない', () => {
  const p = createSseParser();
  assert.deepEqual(p.push(': keepalive\n\n'), []);
  assert.deepEqual(p.push(':keepalive\r\n\r\n'), []);
  assert.deepEqual(p.push(': a\n: b\n\n'), []);
  assert.deepEqual(p.push(':\n\n'), []);
  assert.equal(p.pending(), '');
});

test('SSE: UTF-8 を 1 バイトずつ流しても日本語が壊れない', () => {
  const stream = 'event: delta\ndata: {"text":"日本語テキスト"}\n\n';
  const bytes = new TextEncoder().encode(stream);

  const p = createSseParser();
  const push = makeBytePusher(p);
  const got = [];
  for (let i = 0; i < bytes.length; i += 1) {
    got.push(...push(bytes.subarray(i, i + 1)));
  }
  got.push(...p.flush());
  assert.equal(got.length, 1);
  assert.equal(got[0].event, 'delta');
  const j = JSON.parse(got[0].data);
  assert.equal(j.text, '日本語テキスト');
  assert.equal(p.pending(), '');
});

test('SSE: マルチバイト文字の全分割位置でイベントが 1 個のまま', () => {
  const stream = 'data: {"text":"あいう"}\r\n\r\n';
  const bytes = new TextEncoder().encode(stream);
  for (let cut = 0; cut <= bytes.length; cut += 1) {
    const p = createSseParser();
    const push = makeBytePusher(p);
    const got = [
      ...push(bytes.subarray(0, cut)),
      ...push(bytes.subarray(cut)),
      ...p.flush(),
    ];
    assert.equal(got.length, 1, `分割位置 ${cut}`);
    assert.equal(JSON.parse(got[0].data).text, 'あいう', `分割位置 ${cut}`);
  }
});

test('SSE: イベント途中の EOF は flush で 1 回だけ出て、壊れた JSON は捨てる', () => {
  const p = createSseParser();
  assert.deepEqual(p.push('event: delta\ndata: {"type":"content_bl'), []);
  const out = p.flush();
  assert.deepEqual(out, [{ event: 'delta', data: '{"type":"content_bl' }]);
  assert.equal(p.pending(), '');
  assert.deepEqual(p.flush(), []);
  // 途中で切れた JSON は applyChatEvent が null を返す (throw しない)。
  assert.equal(applyChatEvent({}, out[0]), null);
});

test('SSE: 空状態からの開始と、flush 後の再使用', () => {
  const p = createSseParser();
  assert.deepEqual(p.push(''), []);
  assert.deepEqual(p.push(null), []);
  assert.deepEqual(p.push(undefined), []);
  assert.equal(p.pending(), '');
  assert.deepEqual(p.flush(), []);

  // flush 後も同じパーサをそのまま使える (状態がリセットされている)。
  assert.deepEqual(p.push('data: again\n\n'), [{ event: 'message', data: 'again' }]);
  assert.equal(p.pending(), '');
});

test('SSE: 大量イベントのバースト後も未完成バッファが増えない', () => {
  const p = createSseParser();
  const N = 20000;
  let seen = 0;
  // 7 イベントずつまとめて流す (チャンク境界をまたぐ)。
  for (let i = 0; i < N; i += 7) {
    let chunk = '';
    for (let j = i; j < Math.min(i + 7, N); j += 1) {
      chunk += `event: frame\ndata: {"seq":${j + 1}}\n\n`;
    }
    for (const ev of p.push(chunk)) {
      seen += 1;
      assert.equal(ev.event, 'frame');
      assert.equal(JSON.parse(ev.data).seq, seen);
    }
    // 完成したイベントは即座に捨てられ、バッファは空のまま。
    assert.equal(p.pending(), '');
  }
  assert.equal(seen, N);
  assert.deepEqual(p.flush(), []);
});

test('SSE: CRLF と LF が混在しても空 data / 複数 data の扱いが変わらない', () => {
  const p = createSseParser();
  const out = p.push('data:\r\n\r\ndata: a\n\ndata: b\ndata: c\r\n\r\n');
  assert.deepEqual(out, [
    { event: 'message', data: 'a' },
    { event: 'message', data: 'b\nc' },
  ]);
  assert.equal(p.pending(), '');
});
