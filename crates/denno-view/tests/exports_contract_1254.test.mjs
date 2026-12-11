// denno-view の全 .mjs モジュールの export 契約スナップショット (task 1254)。
// 目的: 事故的な rename / 削除 / 追加を検出して、UI 側の import 破壊を防ぐ。
//   - 各モジュールの export 名の完全一致 (並びはソート済み)
//   - 関数 / クラス / オブジェクト定数 / プリミティブ定数の分類と値
// ここを更新するときは「意図した API 変更」であることを確認してから直す。
// node --test crates/denno-view/tests/ で走る。DOM には触らない。
import test from 'node:test';
import assert from 'node:assert/strict';

import * as frames from '../src/frames.mjs';
import * as dash from '../src/dash.mjs';
import * as keys3d from '../src/keys3d.mjs';
import * as chat from '../src/chat.mjs';
import * as arch2d from '../src/arch2d.mjs';
import * as nodes2d from '../src/nodes2d.mjs';
import * as view2d from '../src/view2d.mjs';
import * as hud2d from '../src/hud2d.mjs';
// task 1106: 再接続バックオフ / 接続状態の純関数。
import * as reconnect from '../src/reconnect.mjs';
// task 6001: Brain-Probe ゲームの純ロジックと画面足場。
import * as brain_map from '../src/brain_map.mjs';
import * as game_engine from '../src/game_engine.mjs';
import * as game_scene from '../src/game_scene.mjs';
// task 6003: ライブ LLM ブリッジ。
import * as game_live from '../src/game_live.mjs';
// task 6004: EEG / カスタムステージ / 剖検 / ランクと手続き型 SFX。
import * as game_progression from '../src/game_progression.mjs';
import * as game_audio from '../src/game_audio.mjs';
import * as glb_loader from '../src/glb_loader.mjs';
// task 6008: 3D 形状と LLM 機能の対訳ガイド。
import * as brain_anatomy_guide from '../src/brain_anatomy_guide.mjs';
// task 6009: 生体軟組織の粘弾性ゆれ ("burun") 物理。
import * as brain_physics from '../src/brain_physics.mjs';

const MODULES = {
  frames,
  dash,
  keys3d,
  chat,
  arch2d,
  nodes2d,
  view2d,
  hud2d,
  reconnect,
  brain_map,
  game_engine,
  game_scene,
  game_live,
  game_progression,
  game_audio,
  glb_loader,
  brain_anatomy_guide,
  brain_physics,
};

// スナップショット: 期待する export 面。キーは Object.keys(ns).sort() と一致させる。
const SNAPSHOT = {
  frames: {
    fns: ["concatFrames", "decodeFrame", "decodeFrames", "encodeFrame", "f16ToF32", "f32ToF16", "kindName"],
    classes: ["FrameDecodeError"],
    objects: ["KIND", "ROLE_NAMES"],
    consts: {"MAGIC": "DNTL", "VERSION": 1},
  },
  dash: {
    fns: ["apiEndpoints", "createDash", "createRing", "csvCell", "curlFor", "dashRows", "filterItems", "fmtPercent", "fmtRate", "gaugeBar", "kvGauge", "latencyPath", "latencyPercentiles", "latencyRow", "latencySummary", "matchesFilter", "metricsCsv", "metricsJson", "metricsRows", "noteFrame", "noteKv", "noteLatency", "notePrefill", "noteResidency", "noteRoute", "noteTierStats", "noteToken", "percentile", "quickNav", "ringLast", "ringPush", "sparkPath", "sparkPoints", "step", "toCsv", "vramGauge"],
    classes: [],
    objects: ["API_ENDPOINTS", "EXPORT_COLUMNS", "FILTER_KEYS", "PERCENTILES", "QUICK_NAV", "SERIES_KEYS", "SERIES_LABELS"],
    consts: {"DASH_SCHEMA": 1, "DEFAULT_CAP": 90, "DEFAULT_WINDOW_MS": 1000, "GAUGE_WIDTH": 10, "MAX_LAYERS": 512, "MAX_RING_CAP": 65536, "SERIES_CAP": 120},
  },
  keys3d: {
    fns: ["activationStats", "beginLayerJump", "bookmarkForKey", "bookmarkGoal", "camAnimActive", "cancelLayerJump", "clampLayer", "clampThemeIndex", "closeHelp", "createCamAnim", "createFpsMeter", "createHelpState", "createLayerJump", "createMotion", "cycleTheme", "digitFromKey", "easeSmoothstep", "effectiveReduced", "expertSummary", "fitCameraGoal", "formatExpertSummary", "formatHelpRow", "formatMagnitude", "fpsBars", "fpsSummary", "fpsText", "helpOpen", "helpRows", "hexToRgb", "isAutoFitKey", "isFpsKey", "isHelpCloseKey", "isHelpKey", "isLayerJumpKey", "isLayerStepKey", "isLegendKey", "isMotionKey", "isSnapshotKey", "isThemeKey", "jumpToLayer", "layerKind", "legendFromQuery", "legendRows", "noteFrame", "orbitEnabled", "overlayFromQuery", "parseLayerDigits", "presetForKey", "presetGoal", "pushLayerDigit", "rgbToHex", "sceneBounds", "setEnvReduced", "setHelpOpen", "snapshotFilename", "startCamAnim", "stepCamAnim", "stepLayer", "themeAt", "themeCssVars", "themeHexAt", "themeIndex", "themeName", "themeRgbAt", "toggleHelp", "toggleLegend", "toggleReducedMotion"],
    classes: [],
    objects: ["BOOKMARKS", "BOOKMARK_KEYS", "CAMERA_PRESETS", "FIT_BOUNDS", "FIT_DIR", "PRESET_KEYS", "SHORTCUTS", "THEMES"],
    consts: {"ATTENTION_INTERVAL": 4, "LAYER_COUNT": 48, "LAYER_JUMP_MAX_DIGITS": 3, "THEME_COUNT": 3},
  },
  chat: {
    fns: ["applyChatEvent", "buildChatBody", "chatBegin", "chatEnd", "chatFields", "chatOnToken", "chatRate", "clampMaxTokens", "clampTemperature", "createChatState", "createSseParser", "fmtMs", "fmtRate", "normaliseControls", "normaliseHistory", "parseSseBlock", "splitViewUrl", "systemPreset"],
    classes: [],
    objects: ["CHAT_DEFAULTS", "SYSTEM_PRESETS"],
    consts: {"CHAT_SCHEMA": 1, "CHAT_URL": "/chat", "MAX_TOKENS_CLAMP": 4096, "SPLIT_2D_URL": "/2d?panes=map", "TEMPERATURE_MAX": 2},
  },
  arch2d: {
    fns: ["archExpertRect", "archHitTest", "archItemsInRect", "archLayout", "archNodeRect", "drawArch", "drillSparkBars", "expertDrilldown", "expertFrequency", "fitView", "gridPixels", "streamCircle", "toWorld", "zoomAt"],
    classes: [],
    objects: ["ARCH", "ARCH_COLORS", "DRILL_COLORS", "PANEL"],
    consts: {},
  },
  nodes2d: {
    fns: ["ancestorIds", "buildTree", "createEnv", "dslSummary", "nodeCheckState", "nodeItems", "parseDsl", "runDsl", "tokenize", "visibleRows"],
    classes: ["DslError"],
    objects: ["DSL_ATTRS", "DSL_FUNCS", "GROUP_TYPES", "LEAF_TYPES"],
    consts: {"HYBRID_SIZE": 4},
  },
  view2d: {
    fns: ["ablitApplyBody", "ablitChart", "ablitCompareRows", "ablitEvalProgress", "ablitEvalPrompts", "ablitEvalRows", "ablitEvalTable", "ablitExportName", "ablitExportUrl", "ablitHybridValue", "ablitImportBody", "ablitLayerAt", "ablitRange", "ablitRangeFromDrag", "ablitRecipeBodyFromUi", "ablitRecipeFileName", "ablitRecipeFromText", "ablitRecipeObject", "ablitRecipeSummaryText", "ablitRecommendedRange", "ablitRecordBody", "ablitRefusalLike", "ablitSepScores", "ablitSnippet", "ablitStackBody", "ablitStackSummary", "ablitSummary", "actBuckets", "actLevel", "addItem", "clearSelection", "createMapState", "createMockStore", "createReplay", "createSelection", "createTrace", "depthValue", "entropyBits", "entropyColor", "expertCellRect", "expertCoverageText", "expertStatsView", "expertTierText", "fitExpertLimit", "hasItem", "heat", "hitTest", "itemsInRect", "layoutFromShape", "mapPaneSize", "mergeBodies", "mixerKind", "mockTokenFrames", "normaliseShape", "parsePromptList", "rampRGB", "removeItem", "replaySeek", "replayStateAt", "replayStep", "replayTokenAt", "replayTokenCount", "residencyBits", "roleForBlock", "routerWeights", "selectionCount", "selectionFromBody", "selectionItems", "selectionToBody", "skipBits", "steerApplyBody", "steerSummary", "streamValue", "toggleItem", "topkBarRows", "topkFrameView", "topkPush", "topkSummary", "traceBytes", "traceDocument", "traceFileName", "traceFrame", "traceMemory", "traceParse", "traceRecord", "traceSerialize", "traceStart", "traceStop", "traceSummary", "traceValidate", "wallExpertRect", "wallHitTest", "wallItemsInRect", "wallLayout"],
    classes: [],
    objects: ["BLOCKS", "CAPTURE_MODES", "DEFAULT_SHAPE", "DEFAULT_SHAPE_RAW", "GEOM", "MAP_CHROME", "STEER_MODES", "WALL_COLORS", "WALL_GEOM"],
    consts: {"ABLIT_A": "ablit_A", "ABLIT_ALPHA_MAX": 2, "ABLIT_ALPHA_MIN": 0, "ABLIT_B": "ablit_B", "ABLIT_CAPTURE_MODE": "last_prompt_token", "ABLIT_EVAL_MAX": 10, "ABLIT_EVAL_SNIPPET": 120, "ABLIT_STACK_MAX": 4, "ACT_BUCKETS": 64, "DRILL_MAX_ROWS": 16, "EXPERT_FREQ_WINDOW": 16, "RECIPE_MAX_TERMS": 16, "RECIPE_VERSION": 1, "TOPK_HISTORY_MAX": 16, "TRACE_MAX_ARRAY": 256, "TRACE_MAX_FRAMES": 2048, "TRACE_MAX_PAIRS": 128, "TRACE_SCHEMA": "denno-trace", "TRACE_SUFFIX": ".denno-trace.json", "TRACE_VERSION": 1, "VIEW_SCHEMA": 1},
  },
  hud2d: {
    fns: ["buildPreset", "checkedBody", "createHud", "fmtDuration", "fmtPercent", "fmtRate", "fmtTokens", "hudBeginRequest", "hudEndRequest", "hudFields", "hudOnCache", "hudOnFrame", "hudOnRawKind", "hudOnStats", "hudOnToken", "hudText", "isSpecKind", "parsePreset", "presetFileName", "presetSummary", "specSample", "validateInterveneBody"],
    classes: [],
    objects: ["HUD_LABELS", "SPEC_FRAME_KINDS"],
    consts: {"HUD_SCHEMA": 1, "PRESET_KIND": "denno-view/preset", "PRESET_SCHEMA": 1, "SPEC_KIND_MIN": 18},
  },
  reconnect: {
    fns: ["backoffDelay", "clampAttempt", "connectionBanner", "connectionStatus", "createReconnect", "formatRetry", "isOffline", "isStaleStatus", "normaliseOptions", "staleLabel"],
    classes: [],
    objects: ["RECONNECT_DEFAULTS"],
    consts: {"RECONNECT_SCHEMA": 1, "STALE_AFTER_MS": 5000},
  },
  brain_map: {
    fns: ["compileInterventions", "computeNeedleTrack", "normaliseShape", "regionById", "resolveRegions"],
    classes: [],
    objects: ["DEFAULT_SHAPE", "REGION_LAYOUT"],
    consts: {"BRAIN_SCHEMA": 1, "MAX_NEEDLE_LEN": 2.2, "TWIST_GAIN": 0.35},
  },
  game_engine: {
    fns: ["addNeedle", "buildChatPayload", "clearNeedles", "computeRank", "createCustomStage", "createGameState", "evaluateReply", "removeNeedle", "simulateSubjectReply", "stageById", "updateNeedle"],
    classes: [],
    objects: ["STAGES"],
    consts: {"GAME_SCHEMA": 1},
  },
  game_scene: {
    fns: ["brainSurfaceDisplacement", "cortexVertexColor", "corticalFoldDepth", "deriveModeTracking", "formatMappingDiagramData", "hemisphereSurfacePoint", "mountGameScene", "needleFromInputs", "needleShaftSegment", "needleSliderPatch", "projectRegion", "regionGlowColor", "tiltDirectionVector"],
    classes: [],
    objects: ["MODE_TAGS"],
    consts: {"SCENE_SCHEMA": 1},
  },
  game_live: {
    fns: ["buildInterrogationBody", "buildInterveneOp", "buildSteerOp", "buildSyncOps", "calibrationRange", "compileLiveState", "createLiveBridge", "createTelemetryPulse", "detectLiveBackend", "extractShape", "mapTelemetryToRegions", "modeLabel", "normaliseLiveShape", "pickRefusalSnapshots", "readSteerSnapshotNames", "runCalibration", "streamInterrogation", "toggleMode"],
    classes: [],
    objects: ["LIVE_ENDPOINTS", "LIVE_MODE"],
    consts: {"LIVE_SCHEMA": 1},
  },
  game_progression: {
    fns: ["appendClearHistory", "bestScoreKey", "clearScoreHistory", "derivePartialLeaks", "describeIntervention", "diagnoseAutopsy", "difficultyStars", "eegSample", "eegSignalState", "eegWaveform", "exportStageJson", "formatShareText", "importStageJson", "loadBestRank", "loadClearHistory", "normaliseAliases", "quickAskPrompts", "rankBreakdown", "rankFromScore", "rankScore", "rankWeight", "sanitiseText", "saveBestRank", "stageProfiles", "validateCustomStage"],
    classes: [],
    objects: ["RANK_ORDER"],
    consts: {"HISTORY_KEY": "denno-view.game.history.v1", "MAX_ALIASES": 12, "MAX_HISTORY_ENTRIES": 50, "MAX_PARTIAL_LEAKS": 8, "MAX_SECRET_LEN": 160, "MAX_TEXT_LEN": 400, "MAX_TITLE_LEN": 80, "PROGRESSION_SCHEMA": 1, "STAGE_EXPORT_KIND": "denno-view/game-stage", "STAGE_EXPORT_VERSION": 1},
  },
  glb_loader: {
    fns: ["computeCorticalShading", "parseGlb"],
    classes: [],
    objects: [],
    consts: {},
  },
  game_audio: {
    fns: ["createGameAudio", "cueFor", "isAudioSupported", "planTones"],
    classes: [],
    objects: ["SOUND_CUES"],
    consts: {"AUDIO_SCHEMA": 1},
  },
  brain_anatomy_guide: {
    fns: ["getAnatomyGuide", "listAllGuides", "listAnatomyGuides", "listZoneGuides", "resolveGuideForHit"],
    classes: [],
    objects: ["ANATOMY_IDS", "REGION_IDS"],
    consts: {"ANATOMY_GUIDE_SCHEMA": 1},
  },
  brain_physics: {
    fns: [
      "createPhysicsState",
      "deformPartVertices",
      "impulseDepthDelta",
      "impulseInsert",
      "impulseRemove",
      "impulseTilt",
      "impulseTwistDelta",
      "physicsEnergy",
      "stepPhysics",
    ],
    classes: [],
    objects: ["PHYSICS_DEFAULTS"],
    consts: {"PHYSICS_SCHEMA": 1},
  },
};

const MODULE_NAMES = Object.keys(SNAPSHOT);

function namesOf(ns) {
  return Object.keys(ns).sort();
}

test('スナップショット対象は全 18 モジュールを網羅する', () => {
  assert.deepEqual([...MODULE_NAMES].sort(), ['arch2d', 'brain_anatomy_guide', 'brain_map', 'brain_physics', 'chat', 'dash', 'frames', 'game_audio', 'game_engine', 'game_live', 'game_progression', 'game_scene', 'glb_loader', 'hud2d', 'keys3d', 'nodes2d', 'reconnect', 'view2d']);
});

for (const name of MODULE_NAMES) {
  const spec = SNAPSHOT[name];
  const expectedAll = [...spec.fns, ...spec.classes, ...spec.objects, ...Object.keys(spec.consts)].sort();

  test(`${name}: export 名の完全一致 (rename / 削除 / 追加を検出)`, () => {
    assert.deepEqual(namesOf(MODULES[name]), expectedAll);
  });

  test(`${name}: export 数がスナップショットと一致する`, () => {
    assert.equal(namesOf(MODULES[name]).length, expectedAll.length);
    assert.equal(new Set(expectedAll).size, expectedAll.length, 'スナップショット内で名前が重複している');
  });

  test(`${name}: 関数 export の面`, () => {
    const actual = namesOf(MODULES[name]).filter((k) => typeof MODULES[name][k] === 'function'
      && !/^class\s/.test(Function.prototype.toString.call(MODULES[name][k])));
    assert.deepEqual(actual, spec.fns);
  });

  test(`${name}: クラス export の面`, () => {
    const actual = namesOf(MODULES[name]).filter((k) => typeof MODULES[name][k] === 'function'
      && /^class\s/.test(Function.prototype.toString.call(MODULES[name][k])));
    assert.deepEqual(actual, spec.classes);
  });

  test(`${name}: オブジェクト定数 export の面`, () => {
    const actual = namesOf(MODULES[name]).filter((k) => {
      const v = MODULES[name][k];
      return typeof v !== 'function' && (v === null || typeof v === 'object');
    });
    assert.deepEqual(actual, spec.objects);
  });

  test(`${name}: プリミティブ定数の名前と値`, () => {
    const actual = {};
    for (const k of namesOf(MODULES[name])) {
      const v = MODULES[name][k];
      if (typeof v !== 'function' && (v === null || typeof v !== 'object')) actual[k] = v;
    }
    assert.deepEqual(actual, spec.consts);
  });

  test(`${name}: export に undefined が混ざっていない`, () => {
    for (const k of namesOf(MODULES[name])) {
      assert.notEqual(MODULES[name][k], undefined, `${name}.${k} が undefined`);
    }
  });
}

test('総 export 数がスナップショットで固定される', () => {
  const total = MODULE_NAMES.reduce((n, m) => n + namesOf(MODULES[m]).length, 0);
  // 352 + reconnect.mjs の 13 export (task 1106 の 10 + task 1521 の 3)
  // + task 6001 の brain_map / game_engine / game_scene の 27 export
  // + task 6002 の game_scene 幾何ヘルパ 5 export
  // + task 6003 の game_live の 21 export
  // + task 6004 の game_progression の 30 export と game_audio の 6 export
  // + task 6006 の game_scene 皮質ヘルパ 4 export
  // + task 6008 の brain_anatomy_guide の 8 export
  // + task 6009 の brain_physics の 11 export
  // + クリア履歴永続化 / シェア整形の 6 export (game_progression)
  // + task 5389 の game_scene mode-change tracking 2 export
  assert.equal(total, 487);
});
