#!/usr/bin/env python3
"""Verify this saved comparison with Python's standard library only.

Run this file from any directory. It reads this bundle and the adjacent original
benchmark bundle, then writes verification.json only after every check passes.
No audio, model weights, ASR inference, or metric recomputation is required.
Audio identity is checked against the recorded SHA-256 values, not audio files.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
OLD = "../cohere-transcribe-2-20261210/"
SYSTEM = "speech-cpp-v0.15.0-cohere"
INPUTS: dict[str, str] = {}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"Verification failed: {message}")


def read(name: str, *, jsonl: bool = False):
    raw = (HERE / name).read_bytes()
    INPUTS[name] = hashlib.sha256(raw).hexdigest()
    return [json.loads(line) for line in raw.splitlines()] if jsonl else json.loads(raw)


def indexed(rows: list[dict], label: str) -> dict[str, dict]:
    result = {r["id"]: r for r in rows}
    require(len(result) == len(rows), f"duplicate IDs in {label}")
    return result


def triples(units: list[dict]) -> list[list]:
    return [[u["text"], u["start"], u["end"]] for u in units]


def verify() -> dict:
    manifest = read("manifest.json")
    old_manifest = read(OLD + "manifest.json")
    require(manifest["samples"] == old_manifest["samples"], "manifest samples differ")
    samples = indexed(manifest["samples"], "manifest")
    old = indexed(read(OLD + "cohere.predictions.json")["records"], "old predictions")
    new = indexed(read("predictions.json")["records"], "new predictions")
    scores = read("scores.json")
    old_score = indexed(scores["systems"]["cohere"]["records"], "old scored records")
    new_score = indexed(scores["systems"][SYSTEM]["records"], "new scored records")
    lines = read("native.stdout.jsonl", jsonl=True)
    native = {Path(r["file"]).stem: r for r in lines}
    require(len(lines) == len(native) == 40, "native stdout has duplicate/missing IDs")
    require(len(samples) == 40 and samples.keys() == old.keys() == new.keys()
            == old_score.keys() == new_score.keys() == native.keys(), "sample ID sets differ")
    ids = sorted(samples)
    for sid in ids:
        m, a, b, n = samples[sid], old[sid], new[sid], native[sid]
        require(a["audio_sha256"] == b["audio_sha256"] == m["audio_info"]["sha256"], f"audio hash: {sid}")
        require(a["asr_text"].encode("utf-8") == b["asr_text"].encode("utf-8")
                == n["text"].encode("utf-8"), f"ASR text bytes: {sid}")
        require(b["text"] == b["asr_text"] and b["status"] == b["asr_status"] == "ok", f"new status/text: {sid}")
        require(triples(b["units"]) == triples(n["tokens"]), f"native/predicted tokens: {sid}")
        require("".join(u["text"] for u in b["units"]) == b["text"], f"display text coverage: {sid}")
        saved_native = read(b["artifact"])
        require(saved_native == n and INPUTS[b["artifact"]] == b["artifact_sha256"], f"saved native artifact: {sid}")
        for scored, prediction in [(old_score[sid], a), (new_score[sid], b)]:
            require(scored["provided_asr_text"] == prediction["asr_text"], f"scored ASR text: {sid}")
            require(scored["reference_text"] == m["reference_text"], f"scored reference: {sid}")
            require(scored["target"]["reference_start"] == m["target"]["start"]
                    and scored["target"]["reference_end"] == m["target"]["end"], f"target reference times: {sid}")

    fine = [i for i in ids if old_score[i]["target"]["fine_boundaries_available"]
            and new_score[i]["target"]["fine_boundaries_available"]]
    onset = [i for i in ids if old_score[i]["utterance_onset"]["available"]
             and new_score[i]["utterance_onset"]["available"]]
    pair = next(p for p in scores["pairs"] if set(p["systems"]) == {"cohere", SYSTEM})
    require(len(fine) == 18 and fine == sorted(pair["fine_boundary_ids"]), "common target IDs/count")
    require(len(onset) == 16 and onset == sorted(pair["utterance_onset_ids"]), "common onset IDs/count")
    require(all(old_score[i]["target"] == new_score[i]["target"] for i in fine), "common target values differ")
    require(all(old_score[i]["utterance_onset"] == new_score[i]["utterance_onset"] for i in onset), "common onset values differ")
    onset_counts = {"cohere": sum(r["utterance_onset"]["available"] for r in old_score.values()),
                    SYSTEM: sum(r["utterance_onset"]["available"] for r in new_score.values())}
    require(onset_counts == {"cohere": 16, SYSTEM: 20}, "unpaired onset availability counts")
    cer = scores["systems"]["cohere"]["asr_cer"]["normalized"]
    require(cer == scores["systems"][SYSTEM]["asr_cer"]["normalized"], "ASR CER values differ")
    require(cer["errors"] == 26 and cer["reference_characters"] == 331, "ASR CER denominator/numerator")

    failures = indexed(read(OLD + "native-alignment-failures.json")["records"], "old failures")
    require(len(failures) == 8 and set(failures) == {i for i in ids if old[i]["status"] == "error"}, "old failure IDs/count")
    failure_details = {}
    for sid, record in sorted(failures.items()):
        words, units, rate = record["word_timestamps"], new[sid]["units"], record["sample_rate"]
        require(record["native_text"] == new[sid]["asr_text"], f"failure native text: {sid}")
        require(record["source_audio_sha256"] == samples[sid]["audio_info"]["sha256"], f"failure audio hash: {sid}")
        require([[w["start_sample"] / rate, w["end_sample"] / rate] for w in words]
                == [[u["start"], u["end"]] for u in units], f"failure interval sequence: {sid}")
        failure_details[sid] = {"missing_from_old_timed_text": record["missing_from_timed_text"],
            "intervals_exactly_equal": True, "old_word_and_new_token": [
                {"old_word": w["word"], "new_token": u["text"], "start": u["start"], "end": u["end"]}
                for w, u in zip(words, units)]}

    same, differences = [], {}
    for sid in ids:
        if old[sid]["status"] != "ok":
            continue
        a, b = triples(old[sid]["units"]), triples(new[sid]["units"])
        if a == b:
            same.append(sid)
        else:
            differences[sid] = {"old_tokens": a, "new_tokens": b}
    require(len(same) == 29 and set(differences) == {"JP_S002_25", "JP_S005_35", "JP_S008_17"}, "old successful token comparison")

    examples = {}
    expected = {
        "JP_S004_52": ("箸", "を", "箸を", 0.48, 0.56),
        "JP_S006_08": ("箸", "が", "箸が", 0.48, 0.56),
        "JP_S007_49": ("飴", " この", "この飴", 0.16, 0.4),
        "JP_S010_49": ("飴", "の", "の飴", 0.24, 0.4),
    }
    for sid, (character, old_word, token, start, end) in expected.items():
        matches = [u for u in failure_details[sid]["old_word_and_new_token"] if u["new_token"] == token]
        require(len(matches) == 1 and matches[0] == {"old_word": old_word, "new_token": token, "start": start, "end": end}, f"example token: {sid}")
        target = new_score[sid]["target"]
        require(target["text"] == character and target["recognized"]
                and target["unavailable_reason"] == "target_boundary_inside_unit", f"example target boundary: {sid}")
        examples[sid] = {**matches[0], "reference_target": samples[sid]["target"],
            "target_boundaries_available": False, "reason": target["unavailable_reason"]}
    require(samples["JP_S006_08"]["target"] == {"text": "箸", "start": 0.16, "end": 0.44}, "箸 example reference")
    require(samples["JP_S007_49"]["target"] == {"text": "飴", "start": 0.47, "end": 0.67}, "飴 example reference")

    return {
        "schema_version": 1, "status": "passed",
        "scope": "Saved JSON only; no inference or metric recomputation. Audio SHA-256 values are compared as recorded; audio files are not read.",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "input_sha256": dict(sorted(INPUTS.items())),
        "sample_ids_equal_count": 40, "manifest_samples_exactly_equal": True,
        "recorded_audio_sha256_equal_count": 40, "asr_text_utf8_bytes_equal_count": 40,
        "native_stdout_saved_artifact_predictions_equal_count": 40,
        "normalized_asr_cer": cer,
        "common_target_count": 18, "common_target_all_values_equal": True,
        "common_targets": {i: old_score[i]["target"] for i in fine},
        "common_onset_count": 16, "common_onset_all_values_equal": True,
        "common_onsets": {i: old_score[i]["utterance_onset"] for i in onset},
        "onset_available_counts": onset_counts,
        "onset_comparison_note": "All-sample onset MAEs use 16 versus 20 available samples. The 16 common onset records are identical; do not treat the unpaired MAE difference as timing regression.",
        "old_failure_interval_sequences_equal_count": 8, "old_failure_details": failure_details,
        "old_successful_sample_count": 32, "all_tokens_equal_count": 29, "all_tokens_equal_ids": same,
        "all_tokens_different_count": 3, "all_tokens_different": differences,
        "examples": examples,
    }


if __name__ == "__main__":
    result = verify()
    (HERE / "verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Verified: 40 equal ASR texts; 18 equal targets; 16 equal onsets; 8 unchanged failure interval sequences; 29/32 equal full token sequences.")
