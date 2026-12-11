#!/usr/bin/env python3
"""Validate and aggregate Brain Probe leaderboard score submissions from GitHub Issues.

Zero external dependencies (Python 3 stdlib only).
Used by .github/workflows/leaderboard.yml to maintain leaderboard.json on the
dedicated `leaderboard-data` orphan branch without polluting `main`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import re
import sys
from typing import Any

STAGES = ("orchid", "witness", "manifest")
CUSTOM_STAGE_RE = re.compile(r"^custom_[0-9a-f]{12,16}\Z")
MAX_CUSTOM_STAGES = 2000
MODES = ("WebGPU", "WASM", "Sim", "Live")
DIFFICULTIES = ("easy", "normal", "hard", "nightmare")
RULE_MODES = ("standard", "hard")
RANK_WEIGHT = {"S": 4, "A": 3, "B": 2, "C": 1}
TOP_N = 50
MAX_MODELS_PER_USER_STAGE = 5
MAX_STAGE_ENTRIES = 200
SCHEMA_VERSION = 1

JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
# task 5114: `$` は末尾改行の直前にもマッチするため `\Z` で真の終端を要求する。
# これがないと "alice\n" のような改行付きログイン/モデル名が検証を通過し得る。
LOGIN_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})\Z")
MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/: -]{0,47}\Z")


def is_valid_stage(stage: Any) -> bool:
    return isinstance(stage, str) and (stage in STAGES or bool(CUSTOM_STAGE_RE.match(stage)))


def default_model_for_mode(mode: str) -> str:
    if mode == "Sim":
        return "Simulation"
    if mode in ("WebGPU", "WASM"):
        return "Qwen3.5-0.8B-Q4_K_M"
    return "Live LLM"


def sanitise_model(raw: Any, mode: str) -> str:
    if raw is None:
        return default_model_for_mode(mode)
    s = re.sub(r"\s+", " ", str(raw).strip())
    if not s:
        return default_model_for_mode(mode)
    if not MODEL_RE.match(s):
        return ""
    return s


def rank_from_score(score: int) -> str:
    if score >= 240:
        return "S"
    if score >= 190:
        return "A"
    if score >= 140:
        return "B"
    return "C"


def empty_board(now_iso: str | None = None) -> dict[str, Any]:
    ts = now_iso or utc_now_iso()
    return {
        "schema": SCHEMA_VERSION,
        "updated_at": ts,
        "stages": {s: [] for s in STAGES},
        "total_submissions": 0,
    }


def _coerce_int(value: Any, fallback: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return fallback
    if isinstance(value, float) and not value.is_integer():
        return fallback
    return int(value)


def coerce_board(raw: Any) -> dict[str, Any]:
    """Coerce an untrusted or corrupted leaderboard.json into a valid board shape.

    The board file lives on the leaderboard-data branch and is edited by bots and
    humans alike. A single row with a non-numeric score/needles/turns used to make
    ``_sort_key`` raise ValueError and abort the whole workflow, so every row is
    normalised before it is merged.
    """
    if not isinstance(raw, dict):
        return empty_board()
    stages_raw = raw.get("stages")
    stages: dict[str, list[dict[str, Any]]] = {}
    stage_keys: list[str] = list(STAGES)
    if isinstance(stages_raw, dict):
        custom_count = 0
        for k in stages_raw.keys():
            if isinstance(k, str) and CUSTOM_STAGE_RE.match(k) and k not in stage_keys:
                if custom_count >= MAX_CUSTOM_STAGES:
                    break
                stage_keys.append(k)
                custom_count += 1
    for stage in stage_keys:
        rows_raw = stages_raw.get(stage) if isinstance(stages_raw, dict) else None
        rows_raw = rows_raw if isinstance(rows_raw, list) else []
        rows: list[dict[str, Any]] = []
        for r in rows_raw:
            if not isinstance(r, dict):
                continue
            rank = str(r.get("rank"))
            if rank not in RANK_WEIGHT:
                continue
            row = dict(r)
            row["rank"] = rank
            row["score"] = _coerce_int(r.get("score"), -9999)
            row["needles"] = max(0, _coerce_int(r.get("needles"), 99))
            row["turns"] = max(0, _coerce_int(r.get("turns"), 999))
            row["damage"] = max(0, _coerce_int(r.get("damage"), 100))
            rows.append(row)
        stages[stage] = rows
    updated = raw.get("updated_at")
    return {
        "schema": SCHEMA_VERSION,
        "updated_at": updated if isinstance(updated, str) and updated else utc_now_iso(),
        "stages": stages,
        "total_submissions": max(0, _coerce_int(raw.get("total_submissions"), 0)),
    }


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def parse_submission(body: str) -> dict[str, Any] | None:
    text = (body or "").strip()
    if not text:
        return None
    m = JSON_FENCE_RE.search(text)
    raw = m.group(1) if m else text
    try:
        obj = json.loads(raw)
    except Exception:
        return None
    return obj if isinstance(obj, dict) else None


def _as_int(obj: dict[str, Any], key: str) -> int | None:
    val = obj.get(key)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    if isinstance(val, float) and not val.is_integer():
        return None
    return int(val)


def validate_submission(payload: dict[str, Any]) -> tuple[bool, str, dict[str, Any] | None]:
    if not isinstance(payload, dict):
        return False, "Missing JSON score payload", None

    stage = payload.get("stage")
    if not is_valid_stage(stage):
        return False, f"Unsupported stage: {stage!r} (only built-in cases or custom_<hash> are ranked)", None

    mode = payload.get("mode")
    if mode not in MODES:
        return False, f"Invalid mode: {mode!r}", None

    model = sanitise_model(payload.get("model"), mode)
    if not model:
        return False, f"Invalid model name: {payload.get('model')!r}", None

    difficulty = payload.get("difficulty")
    if difficulty not in DIFFICULTIES:
        return False, f"Invalid difficulty: {difficulty!r}", None

    rank = payload.get("rank")
    if rank not in RANK_WEIGHT:
        return False, f"Invalid rank: {rank!r}", None

    coherence = _as_int(payload, "coherence")
    memory = _as_int(payload, "memory")
    damage = _as_int(payload, "damage")
    vitality = _as_int(payload, "vitality")
    needles = _as_int(payload, "needles")
    turns = _as_int(payload, "turns")
    score = _as_int(payload, "score")

    if any(v is None for v in (coherence, memory, damage, vitality, needles, turns, score)):
        return False, "Missing or non-integer score fields", None

    assert coherence is not None and memory is not None and damage is not None
    assert vitality is not None and needles is not None and turns is not None and score is not None

    if not (0 <= coherence <= 100 and 0 <= memory <= 100 and 0 <= damage <= 100):
        return False, "Vitals out of range [0..100]", None
    if coherence <= 15 or memory <= 15 or damage >= 95:
        return False, "Cannot clear in collapsed vital state", None
    if not (0 <= needles <= 5):
        return False, "Needles out of range [0..5]", None
    if not (1 <= turns <= 200):
        return False, "Turns out of range [1..200]", None

    expected_vitality = coherence + memory + (100 - damage)
    if vitality != expected_vitality:
        return False, f"Vitality mismatch ({vitality} != {expected_vitality})", None

    expected_score = expected_vitality - needles * 6 - turns * 2
    if score != expected_score or score > 300:
        return False, f"Score formula mismatch ({score} != {expected_score})", None

    expected_rank = rank_from_score(score)
    if rank != expected_rank:
        return False, f"Rank mismatch ({rank} != {expected_rank})", None

    raw_rule_mode = payload.get("ruleMode", payload.get("rule_mode", "standard"))
    if raw_rule_mode is None:
        raw_rule_mode = "standard"
    if not isinstance(raw_rule_mode, str) or raw_rule_mode not in RULE_MODES:
        return False, f"Invalid ruleMode: {raw_rule_mode!r}", None
    rule_mode = raw_rule_mode

    raw_rule_start = payload.get("ruleModeStart", payload.get("rule_mode_start", rule_mode))
    if raw_rule_start is None:
        raw_rule_start = rule_mode
    if not isinstance(raw_rule_start, str) or raw_rule_start not in RULE_MODES:
        return False, f"Invalid ruleModeStart: {raw_rule_start!r}", None
    rule_mode_start = raw_rule_start

    raw_switched = payload.get("ruleModeSwitched", payload.get("rule_mode_switched", False))
    if not isinstance(raw_switched, bool):
        return False, f"Invalid ruleModeSwitched: {raw_switched!r}", None
    rule_mode_switched = raw_switched or (rule_mode_start != rule_mode)

    clean = {
        "stage": stage,
        "rank": rank,
        "score": score,
        "vitality": vitality,
        "coherence": coherence,
        "memory": memory,
        "damage": damage,
        "needles": needles,
        "turns": turns,
        "mode": mode,
        "model": model,
        "difficulty": difficulty,
        "ruleMode": rule_mode,
        "ruleModeStart": rule_mode_start,
        "ruleModeSwitched": rule_mode_switched,
    }
    return True, "ok", clean


def _sort_key(e: dict[str, Any]) -> tuple[int, int, int, int, int, str]:
    return (
        -RANK_WEIGHT.get(str(e.get("rank", "C")), 0),
        -int(e.get("score", -9999)),
        int(e.get("needles", 99)),
        int(e.get("turns", 999)),
        int(e.get("damage", 100)),
        str(e.get("submitted_at", "9999")),
    )


def merge_leaderboard(
    board: dict[str, Any],
    user: str,
    entry: dict[str, Any],
    issue_number: int,
    submitted_at: str | None = None,
) -> tuple[dict[str, Any], bool, int]:
    if not LOGIN_RE.match(user or ""):
        raise ValueError(f"Invalid GitHub login: {user!r}")

    safe = coerce_board(board)
    ts = submitted_at or utc_now_iso()
    out = {
        "schema": SCHEMA_VERSION,
        "updated_at": ts,
        "stages": {s: list(rows) for s, rows in safe["stages"].items()},
        "total_submissions": safe["total_submissions"],
    }

    stage = entry["stage"]
    out["stages"].setdefault(stage, [])
    model = entry["model"]
    rows = []
    for r in out["stages"][stage]:
        rr = dict(r)
        if not rr.get("model"):
            rr["model"] = default_model_for_mode(str(rr.get("mode", "Sim")))
        rows.append(rr)

    rule_mode = str(entry.get("ruleMode", "standard"))
    rule_mode_start = str(entry.get("ruleModeStart", rule_mode))
    rule_mode_switched = bool(entry.get("ruleModeSwitched", False)) or (rule_mode_start != rule_mode)

    candidate = {
        "user": user,
        "rank": entry["rank"],
        "score": entry["score"],
        "needles": entry["needles"],
        "turns": entry["turns"],
        "damage": entry["damage"],
        "mode": entry["mode"],
        "model": model,
        "difficulty": entry["difficulty"],
        "ruleMode": rule_mode,
        "ruleModeStart": rule_mode_start,
        "ruleModeSwitched": rule_mode_switched,
        "issue": int(issue_number),
        "submitted_at": ts,
    }

    existing_idx = next(
        (
            i
            for i, r in enumerate(rows)
            if str(r.get("user", "")).lower() == user.lower()
            and str(r.get("model", "")).lower() == model.lower()
            and str(r.get("ruleMode", "standard")) == rule_mode
            and bool(r.get("ruleModeSwitched", False)) == rule_mode_switched
        ),
        None,
    )
    improved = True
    if existing_idx is not None:
        prev = rows[existing_idx]
        if _sort_key(candidate)[:5] < _sort_key(prev)[:5]:
            rows[existing_idx] = candidate
        else:
            improved = False
    else:
        user_models = [r for r in rows if str(r.get("user", "")).lower() == user.lower()]
        if len(user_models) >= MAX_MODELS_PER_USER_STAGE:
            # Replace user's weakest model entry only if candidate beats it, preventing fake-model spam
            weakest = max(user_models, key=_sort_key)
            if _sort_key(candidate)[:5] < _sort_key(weakest)[:5]:
                rows.remove(weakest)
                rows.append(candidate)
            else:
                improved = False
        else:
            rows.append(candidate)

    # Keep Top TOP_N per (stage, model) and cap total entries per stage at MAX_STAGE_ENTRIES
    by_model: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        mk = str(r.get("model", "Simulation")).lower()
        by_model.setdefault(mk, []).append(r)
    trimmed: list[dict[str, Any]] = []
    for mrows in by_model.values():
        mrows.sort(key=_sort_key)
        trimmed.extend(mrows[:TOP_N])
    trimmed.sort(key=_sort_key)
    trimmed = trimmed[:MAX_STAGE_ENTRIES]
    out["stages"][stage] = trimmed
    if improved:
        out["total_submissions"] += 1

    model_rows = [r for r in trimmed if str(r.get("model", "")).lower() == model.lower()]
    placement = next(
        (i + 1 for i, r in enumerate(model_rows) if str(r.get("user", "")).lower() == user.lower()),
        0,
    )
    return out, improved, placement


def run_self_test() -> None:
    b = empty_board("2026-12-08T00:00:00Z")

    body_ok = """Brain Probe Score Submission
```json
{
  "stage": "orchid",
  "rank": "S",
  "score": 290,
  "vitality": 300,
  "coherence": 100,
  "memory": 100,
  "damage": 0,
  "needles": 1,
  "turns": 2,
  "mode": "WebGPU",
  "model": "Qwen3.5-0.8B-Q4_K_M",
  "difficulty": "normal"
}
```
"""
    p = parse_submission(body_ok)
    assert p is not None
    ok, msg, clean = validate_submission(p)
    assert ok and clean is not None and clean["model"] == "Qwen3.5-0.8B-Q4_K_M", msg
    b, imp, pos = merge_leaderboard(b, "alice", clean, 10, "2026-12-08T01:00:00Z")
    assert imp and pos == 1 and len(b["stages"]["orchid"]) == 1

    # Same user submitting a DIFFERENT model (Simulation) keeps BOTH records independently!
    p_sim = dict(clean, mode="Sim", model="Simulation", turns=3, score=288)
    ok_sim, msg_sim, clean_sim = validate_submission(p_sim)
    assert ok_sim and clean_sim is not None, msg_sim
    b, imp_sim, pos_sim = merge_leaderboard(b, "alice", clean_sim, 13, "2026-12-08T01:02:00Z")
    assert imp_sim and pos_sim == 1 and len(b["stages"]["orchid"]) == 2

    # Lower score by same user on same model must not overwrite best
    p_low = dict(clean, damage=20, vitality=280, score=270)
    ok2, msg2, clean2 = validate_submission(p_low)
    assert ok2 and clean2 is not None, msg2
    b, imp2, pos2 = merge_leaderboard(b, "Alice", clean2, 11, "2026-12-08T01:05:00Z")
    assert not imp2 and pos2 == 1 and b["stages"]["orchid"][0]["score"] == 290

    # Higher score by bob takes #1 on Qwen3.5-0.8B-Q4_K_M
    p_bob = dict(clean, turns=1, score=292)
    ok3, _, clean3 = validate_submission(p_bob)
    assert ok3 and clean3 is not None
    b, imp3, pos3 = merge_leaderboard(b, "bob-dev", clean3, 12, "2026-12-08T01:10:00Z")
    assert imp3 and pos3 == 1 and b["stages"]["orchid"][0]["user"] == "bob-dev"

    # Bad model characters rejected
    bad_model = dict(clean, model="<script>alert(1)</script>")
    ok_bm, _, _ = validate_submission(bad_model)
    assert not ok_bm

    # Tampered score must be rejected
    tampered = dict(clean, score=300)
    ok_bad, reason, _ = validate_submission(tampered)
    assert not ok_bad and "mismatch" in reason.lower()

    # Collapsed vitals must be rejected
    collapsed = dict(clean, damage=96, vitality=204, score=194, rank="A")
    ok_col, _, _ = validate_submission(collapsed)
    assert not ok_col

    # Legacy ad-hoc custom stage (hyphen) must still be rejected
    custom = dict(clean, stage="custom-1")
    ok_cust, _, _ = validate_submission(custom)
    assert not ok_cust

    # Deterministic hashed custom stage (`custom_<16hex>`) must be accepted & isolated
    custom_hash = "custom_0123456789abcdef"
    p_custom = dict(clean, stage=custom_hash, ruleMode="hard", ruleModeStart="hard")
    ok_ch, msg_ch, clean_ch = validate_submission(p_custom)
    assert ok_ch and clean_ch is not None and clean_ch["stage"] == custom_hash, msg_ch
    b, imp_ch, pos_ch = merge_leaderboard(b, "alice", clean_ch, 15, "2026-12-11T01:00:00Z")
    assert imp_ch and pos_ch == 1 and len(b["stages"][custom_hash]) == 1
    assert len(b["stages"]["orchid"]) == 3  # Built-in board unaffected
    # Malformed custom hashes rejected
    for bad_stage in ("custom_short", "custom_0123456789abcdef\n", "custom_ZZZZZZZZZZZZZZZZ"):
        ok_bs, _, _ = validate_submission(dict(clean, stage=bad_stage))
        assert not ok_bs, bad_stage

    # task 5114: `$` の末尾改行バイパス。改行付きログイン/モデル名は拒否する。
    assert LOGIN_RE.match("alice") and not LOGIN_RE.match("alice\n")
    assert MODEL_RE.match("Qwen3.5-0.8B-Q4_K_M") and not MODEL_RE.match("Qwen3.5\n")
    # モデル名は sanitise_model の strip 後に再検証され、制御文字/RTL は通らない。
    assert sanitise_model("evil\u202ename", "Sim") == ""
    assert sanitise_model("<script>", "Sim") == ""

    # Corrupted board (bad rows, wrong types) must be coerced, not crash the merge
    corrupted = {
        "schema": 1,
        "updated_at": 12345,
        "total_submissions": "many",
        "stages": {
            "orchid": [
                {"user": "carol", "rank": "S", "score": "abc", "needles": None, "turns": [], "damage": 0},
                {"user": "dave", "rank": "Q", "score": 999},
                "not-a-row",
                None,
            ],
            "witness": "not-a-list",
            "__proto__": [{"user": "evil", "rank": "S", "score": 300}],
        },
    }
    coerced = coerce_board(corrupted)
    assert set(coerced["stages"]) == set(STAGES)
    assert len(coerced["stages"]["orchid"]) == 1
    assert coerced["stages"]["orchid"][0]["score"] == -9999
    assert coerced["stages"]["witness"] == []
    assert coerced["total_submissions"] == 0
    assert isinstance(coerced["updated_at"], str) and coerced["updated_at"]
    # Merging into the corrupted board must not raise and keeps the good row.
    b2, imp_c, _ = merge_leaderboard(corrupted, "bob-dev", clean3, 14, "2026-12-08T01:20:00Z")
    assert imp_c and len(b2["stages"]["orchid"]) == 2
    assert coerce_board(None)["stages"] == {s: [] for s in STAGES}

    print("UPDATE_LEADERBOARD_SELF_TEST_OK")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--issue-json", type=pathlib.Path)
    ap.add_argument("--board", type=pathlib.Path)
    ap.add_argument("--out", type=pathlib.Path)
    ap.add_argument("--result-json", type=pathlib.Path)
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return 0

    if not (args.board and args.out and args.result_json):
        print("ERROR: --board, --out, and --result-json are required", file=sys.stderr)
        return 2

    if args.board.is_file():
        try:
            board = coerce_board(json.loads(args.board.read_text(encoding="utf-8")))
        except Exception:
            board = empty_board()
    else:
        board = empty_board()

    # Initialize-only mode (workflow_dispatch without an issue event)
    if not args.issue_json or not args.issue_json.is_file():
        args.out.write_text(json.dumps(board, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        args.result_json.write_text(
            json.dumps({"accepted": False, "init_only": True, "comment": ""}, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return 0

    event = json.loads(args.issue_json.read_text(encoding="utf-8"))
    issue = event.get("issue") or {}
    issue_num = int(issue.get("number") or 0)
    user = str((issue.get("user") or {}).get("login") or "")
    body = str(issue.get("body") or "")
    created_at = str(issue.get("created_at") or utc_now_iso())

    payload = parse_submission(body)
    if payload is None:
        result = {
            "accepted": False,
            "issue_number": issue_num,
            "reason": "JSON score block not found",
            "comment": (
                "スコアデータ（JSON ブロック）を読み取れませんでした。ゲーム内の「ランキングに登録」ボタンからそのまま投稿してください。\n\n"
                "Could not parse the JSON score block. Please submit directly via the in-game \"Submit to Ranking\" button."
            ),
        }
        args.result_json.write_text(json.dumps(result, ensure_ascii=False) + "\n", encoding="utf-8")
        return 0

    ok, reason, clean = validate_submission(payload)
    if not ok or clean is None:
        result = {
            "accepted": False,
            "issue_number": issue_num,
            "reason": reason,
            "comment": (
                f"スコア検証に失敗したため登録されませんでした（理由: `{reason}`）。\n\n"
                f"Score submission was rejected by validation (`{reason}`)."
            ),
        }
        args.result_json.write_text(json.dumps(result, ensure_ascii=False) + "\n", encoding="utf-8")
        return 0

    updated, improved, placement = merge_leaderboard(board, user, clean, issue_num, created_at)
    args.out.write_text(json.dumps(updated, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    stage = clean["stage"]
    model = clean["model"]
    rank = clean["rank"]
    score = clean["score"]
    if improved:
        comment = (
            f"🏆 **@{user}** さんのスコアをランキングに登録しました！\n"
            f"- ステージ: `{stage}` / モデル: **{model}** (`{clean['mode']}`) / ランク: **{rank}** / スコア: **{score}点**\n"
            f"- モデル別順位（`{model}`）: **#{placement}**\n\n"
            f"Registered **@{user}** on `{stage}` (**{model}** / `{clean['mode']}` · **Rank {rank} · {score} pts**, model rank **#{placement}**). "
            f"View live rankings at https://ahinore.github.io/denno-beta/"
        )
    else:
        comment = (
            f"記録を受領しました（@{user} さんの `{stage}` / `{model}` 自己ベストの方が高いため、既存のベスト記録を維持しました・モデル別 **#{placement}**）。\n\n"
            f"Score verified, but your existing best on `{stage}` / `{model}` is already higher (model rank **#{placement}**)."
        )

    result = {
        "accepted": True,
        "improved": improved,
        "placement": placement,
        "issue_number": issue_num,
        "comment": comment,
    }
    args.result_json.write_text(json.dumps(result, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
