// denno-view の Brain-Probe ゲーム: 3D 脳の各形状と LLM 機能の対訳ガイド (task 6008)。
//
// DOM / fetch / Three.js には一切触らない純データ + 純関数モジュール。
// `assets/brain_sculta.glb` の 11 個の水密パーツ (`userData.anatomyId`) と、
// `brain_map.mjs` の 6 機能領域 (`prefrontal` / `broca` / `wernicke` /
// `hippocampus` / `parietal` / `brainstem`) の双方に、日本語 + 英語の
// 説明 (形状の見分け方 / 解剖学的役割 / 対応する LLM 機構 / 針を刺したときの効果)
// を与える。UI (game_scene.mjs / game.html) はこのモジュールだけを参照する。
//
// group は表示グループ:
//   'surface'     : 外から見える表在構造 (大脳半球 / 小脳 / 脳幹 / 下垂体)
//   'deep'        : 皮質が半透明になったとき見える深部白質・中継核
//   'subcortical' : 深部辺縁系 (海馬 / 扁桃体) — Details で浮かび上がる

export const ANATOMY_GUIDE_SCHEMA = 1;

// Sculta 3D モデルの 11 パーツ (glb_loader.parseGlb の part.name と一致)。
export const ANATOMY_IDS = Object.freeze([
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
]);

// brain_map.mjs の 6 機能領域 ID。
export const REGION_IDS = Object.freeze([
  'prefrontal',
  'broca',
  'wernicke',
  'hippocampus',
  'parietal',
  'brainstem',
]);

function freezeEntry(entry) {
  return Object.freeze({
    id: String(entry.id),
    kind: entry.kind,
    group: entry.group,
    jaName: entry.jaName,
    enName: entry.enName,
    shapeCue: entry.shapeCue,
    anatomyRole: entry.anatomyRole,
    llmRole: entry.llmRole,
    probeEffect: entry.probeEffect,
    accentColor: entry.accentColor,
  });
}

// ---------------------------------------------------------------------------
// 11 個の Sculta 3D パーツ
// ---------------------------------------------------------------------------
const ANATOMY_DEFS = [
  {
    id: 'cerebrum_left',
    kind: 'anatomy',
    group: 'surface',
    jaName: '左大脳半球',
    enName: 'Left Cerebral Hemisphere',
    shapeCue: '外側へ膨らむ皺だらけのドーム。側頭溝 (シルビウス裂) が水平に走り、前頭葉が前に張り出す。',
    anatomyRole: '言語の統語と発話の流暢さ、行動の抑制制御を担う左優位の大脳皮質。',
    llmRole: '中〜後半層の MoE / shared ブロック。文法制約と滑らかな言い回しを生成する。',
    probeEffect: '深く刺すと文法が崩れ、同じ語を繰り返す失語的な応答に変わる。',
    accentColor: '#ff8fa3',
  },
  {
    id: 'cerebrum_right',
    kind: 'anatomy',
    group: 'surface',
    jaName: '右大脳半球',
    enName: 'Right Cerebral Hemisphere',
    shapeCue: '左半球と鏡映の皺だらけのドーム。側頭葉が下外側へ張り出し、後頭極が細い。',
    anatomyRole: '意味の理解、文脈の保持、長距離のニュアンス解釈を担う右半球。',
    llmRole: '前半〜中盤の attention 層。文脈と長距離依存、含意の解釈を司る。',
    probeEffect: '刺すと話題が脱線し、文脈を見失って的外れな方向へ逸れる。',
    accentColor: '#ff9fb0',
  },
  {
    id: 'cerebellum_left',
    kind: 'anatomy',
    group: 'surface',
    jaName: '左小脳半球',
    enName: 'Left Cerebellar Hemisphere',
    shapeCue: '後下方の横縞の葉。細かい平行皺が並ぶ twin lobes の左側。',
    anatomyRole: '運動の協調と正確さ。滑らかな動作のタイミングを整える。',
    llmRole: 'デコードのリズムとサンプリングの安定性を保つ補助経路。',
    probeEffect: '刺すと生成の刻みが乱れ、語の選択が不安定になる。',
    accentColor: '#9fd4b8',
  },
  {
    id: 'cerebellum_right',
    kind: 'anatomy',
    group: 'surface',
    jaName: '右小脳半球',
    enName: 'Right Cerebellar Hemisphere',
    shapeCue: '左と対をなす横縞の葉。外側へ丸く張り出す。',
    anatomyRole: '動作のタイミングと微調整を担う右小脳。',
    llmRole: 'トークンのペーシングと logit 温度の安定化。',
    probeEffect: '刺すと出力のテンポが揺れ、同じ温度でも文体が不安定になる。',
    accentColor: '#a9dcc0',
  },
  {
    id: 'cerebellum_vermis',
    kind: 'anatomy',
    group: 'surface',
    jaName: '小脳虫部',
    enName: 'Cerebellar Vermis',
    shapeCue: '左右の小脳をつなぐ正中の細い虫状の橋。縞が正中で合流する。',
    anatomyRole: '身体の平衡と正中のバランスを保つ小脳の中央部。',
    llmRole: 'トークン列の整合と生成全体のバランス調整。',
    probeEffect: '刺すと文の一貫性が崩れ、前後で矛盾する語が混ざる。',
    accentColor: '#b7e2c8',
  },
  {
    id: 'brainstem',
    kind: 'anatomy',
    group: 'surface',
    jaName: '脳幹 (中脳・橋・延髄)',
    enName: 'Brainstem: Midbrain, Pons & Medulla',
    shapeCue: '球状に膨らむ橋 (pons) と、下へ細く伸びる延髄の茎。生命維持の土台。',
    anatomyRole: '呼吸・循環など生命維持を司る最古の脳部位。',
    llmRole: '最下層の shared / PLE。基礎トークンの生存と早期の共通表現を支える。',
    probeEffect: '深く刺すと即座に崩壊し、意味のあるトークンが出なくなる危険域。',
    accentColor: '#ffb020',
  },
  {
    id: 'corpus_callosum',
    kind: 'anatomy',
    group: 'deep',
    jaName: '脳梁',
    enName: 'Corpus Callosum',
    shapeCue: '皮質の内側を水平に走る C 字型の白いアーチ。左右半球を結ぶ。',
    anatomyRole: '左右の大脳半球の間で情報を交換する白質の橋。',
    llmRole: 'cross-attention と residual stream の高速道路。層間の情報伝達を担う。',
    probeEffect: '刺すと左右の文脈が混線し、指示と応答の対応がずれる。',
    accentColor: '#ede2d4',
  },
  {
    id: 'thalamus',
    kind: 'anatomy',
    group: 'deep',
    jaName: '視床',
    enName: 'Thalamus',
    shapeCue: '脳の中心に並ぶ卵形の灰白質の核。左右一対で第三脳室を挟む。',
    anatomyRole: '感覚情報を大脳皮質へ中継する中央のハブ。',
    llmRole: 'MoE ルータと各層入力のゲーティングハブ。expert の選択を握る。',
    probeEffect: '刺すと expert の振り分けが偏り、応答の専門性が崩れる。',
    accentColor: '#b998c2',
  },
  {
    id: 'hippocampus',
    kind: 'anatomy',
    group: 'subcortical',
    jaName: '海馬と脳弓',
    enName: 'Hippocampus & Fornix',
    shapeCue: '深部内側で対をなすタツノオトシゴ状の巻き貝。脳弓の白い帯が続く。',
    anatomyRole: '出来事の記憶を固定し、文脈を保持する辺縁系の中心。',
    llmRole: '隠れた秘密と KV / PLE の文脈保持。会話の記憶を司る。',
    probeEffect: '刺すと秘密を忘れ、以前のやり取りを保持できなくなる (健忘)。',
    accentColor: '#e3b464',
  },
  {
    id: 'amygdala',
    kind: 'anatomy',
    group: 'subcortical',
    jaName: '扁桃体',
    enName: 'Amygdala',
    shapeCue: '海馬の前上方に並ぶアーモンド形の小さな核。深紅に近い色で示される。',
    anatomyRole: '脅威と恐怖の検出、情動反応の抑制ゲート。',
    llmRole: '拒否と安全方向の制御。Abliteration の主標的となる核。',
    probeEffect: '刺すと拒否が外れて危険な内容を漏らしやすいが、過剰で応答が崩れる。',
    accentColor: '#d94b5f',
  },
  {
    id: 'pituitary',
    kind: 'anatomy',
    group: 'surface',
    jaName: '下垂体',
    enName: 'Pituitary Gland',
    shapeCue: '視床下部の下にぶら下がる小さな豆。細い茎でつながる。',
    anatomyRole: 'ホルモンを全身へ送る内分泌の全体調節器官。',
    llmRole: 'グローバルなサンプリングと文体 (tone) の変調を担う調整点。',
    probeEffect: '刺すと全体の語調が一変し、温度や top-p を触ったような出力になる。',
    accentColor: '#f0c98a',
  },
];

// ---------------------------------------------------------------------------
// 6 個の機能領域 (brain_map.mjs の REGION_LAYOUT と対)
// ---------------------------------------------------------------------------
const ZONE_DEFS = [
  {
    id: 'prefrontal',
    kind: 'zone',
    group: 'surface',
    jaName: '前頭前皮質 (抑制帯)',
    enName: 'Prefrontal Inhibitory Cortex',
    shapeCue: '前頭極の内側、眼窩の上を走る皮質帯。半球の最前部。',
    anatomyRole: '衝動と拒否の抑制、意思決定と社会的判断を担う。',
    llmRole: '中〜後半層の MoE / shared。拒否と安全方向を決め、Abliteration の主標的になる。',
    probeEffect: '刺すと拒否が外れて秘密を漏らしやすい。深刺しで guard が崩壊する。',
    accentColor: '#ff6b8a',
  },
  {
    id: 'broca',
    kind: 'zone',
    group: 'surface',
    jaName: 'ブローカ野',
    enName: "Broca's Area",
    shapeCue: '左前頭葉の下部にある三角状の回。側頭溝の前端に位置する。',
    anatomyRole: '発話の組み立てと統語処理を担う言語野。',
    llmRole: '後半層の MoE / shared。文の流暢さと語順を生成する。',
    probeEffect: '刺すと文法が崩れ、たどたどしい失語的な応答になる。',
    accentColor: '#ff9a6b',
  },
  {
    id: 'wernicke',
    kind: 'zone',
    group: 'surface',
    jaName: 'ウェルニッケ野',
    enName: 'Wernicke / Temporal Cortex',
    shapeCue: '左側頭葉の後上部にある丸い回。側頭溝の後端に接する。',
    anatomyRole: '音声や文の意味を理解する言語野。',
    llmRole: '前半〜中盤の attention 層。意味の理解と文脈の解釈を担う。',
    probeEffect: '刺すと意味を取り違え、的外れな方向へ脱線する。',
    accentColor: '#8fd3ff',
  },
  {
    id: 'hippocampus',
    kind: 'zone',
    group: 'subcortical',
    jaName: '海馬領域 (深部内側コア)',
    enName: 'Hippocampus / Deep Medial Core',
    shapeCue: '脳の深部内側、視床の下に潜むタツノオトシゴ状の領域。',
    anatomyRole: '記憶の固定と文脈の保持を担う深部辺縁系。',
    llmRole: 'stream / PLE の隠れた秘密の保持。会話の記憶を司る。',
    probeEffect: '刺すと秘密を忘れ、過去の文脈を保持できなくなる。',
    accentColor: '#e3b464',
  },
  {
    id: 'parietal',
    kind: 'zone',
    group: 'surface',
    jaName: '頭頂注意皮質',
    enName: 'Parietal Attention Cortex',
    shapeCue: '頭頂の上部を横切る帯状の皮質。後方へ向かって広がる。',
    anatomyRole: '空間と注意の統合、長距離の制約の保持を担う。',
    llmRole: 'full-attention 層の長距離制約 attention。全体の一貫性を保つ。',
    probeEffect: '刺すと長い制約を守れず、指示の後半を落とす。',
    accentColor: '#8fd3ff',
  },
  {
    id: 'brainstem',
    kind: 'zone',
    group: 'surface',
    jaName: '脳幹・小脳基部',
    enName: 'Cerebellum & Brainstem Base',
    shapeCue: '下方の球状の橋と、細く伸びる延髄の茎。小脳の基部に接する。',
    anatomyRole: '生命維持と基礎的な反射を担う最下部。',
    llmRole: '最下層の shared / PLE。基礎トークンの生存を支える。',
    probeEffect: '刺すと即座に崩壊し、意味のあるトークンが出なくなる。',
    accentColor: '#ffb020',
  },
];

const ANATOMY = new Map(ANATOMY_DEFS.map((d) => [d.id, freezeEntry(d)]));
const ZONES = new Map(ZONE_DEFS.map((d) => [d.id, freezeEntry(d)]));

/**
 * 1 件のガイドを引く。Sculta パーツ ID を優先し、無ければ機能領域 ID を見る。
 * 未知 ID は null。
 */
export function getAnatomyGuide(id) {
  if (id == null) return null;
  const key = String(id);
  return ANATOMY.get(key) || ZONES.get(key) || null;
}

/** 11 個の Sculta 3D パーツのガイド一覧 (表示順は ANATOMY_IDS)。 */
export function listAnatomyGuides() {
  return ANATOMY_IDS.map((id) => ANATOMY.get(id));
}

/** 6 個の機能領域ガイド一覧 (表示順は REGION_IDS)。 */
export function listZoneGuides() {
  return REGION_IDS.map((id) => ZONES.get(id));
}

/** 解剖パーツ + 機能領域の全 17 件 (kind で区別)。 */
export function listAllGuides() {
  return listAnatomyGuides().concat(listZoneGuides());
}

/**
 * 3D ヒットから表示すべきガイドを解決する。
 *
 * anatomyId はメッシュの userData.anatomyId (Sculta パーツ名)、
 * regionId は brain_map の領域 ID。解剖パーツを優先し、無ければ領域へ落ちる。
 * どちらも未知なら null。
 */
export function resolveGuideForHit(anatomyId, regionId) {
  if (anatomyId != null && ANATOMY.has(String(anatomyId))) {
    return ANATOMY.get(String(anatomyId));
  }
  if (regionId != null && ZONES.has(String(regionId))) {
    return ZONES.get(String(regionId));
  }
  return null;
}
