"""Reproduce the saved Cohere diagnosis without weights, audio, or timestamps.

Requires tokenizers==0.23.1 and three separately downloaded, hash-pinned assets.
Only the two official processor text methods are extracted, unchanged, by AST.
The UTF-8 grouping alternative is a diagnostic experiment, not a runtime patch.
"""
from __future__ import annotations

import argparse
import ast
import codecs
from collections import Counter
import difflib
import hashlib
import json
from pathlib import Path
import re
import unicodedata

import tokenizers
from tokenizers import Tokenizer, pre_tokenizers


HERE = Path(__file__).resolve().parent


def normalized(text: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFKC", text).casefold()
        if not c.isspace() and not unicodedata.category(c).startswith("P")
    )


def checked_bytes(path: Path, expected: str) -> bytes:
    data = path.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}: {actual}")
    return data


class BackendAdapter:
    """Four backend calls used by the pinned official text methods.

    convert_tokens_to_string uses decoder.decode, as the pinned official
    TokenizersBackend does. No AutoProcessor, torch, or model is imported.
    """

    def __init__(self, data: bytes):
        self.backend_tokenizer = Tokenizer.from_str(data.decode("utf-8"))

    def tokenize(self, text):
        return self.backend_tokenizer.encode(text, add_special_tokens=False).tokens

    def convert_tokens_to_string(self, pieces):
        return self.backend_tokenizer.decoder.decode(pieces)

    def convert_tokens_to_ids(self, piece):
        return self.backend_tokenizer.token_to_id(piece)

    def encode(self, text, add_special_tokens=False):
        return self.backend_tokenizer.encode(text, add_special_tokens=add_special_tokens).ids


def processor_from_assets(assets: dict[str, bytes]):
    source = ast.parse(assets["processing_cohere_asr_v2.py"].decode("utf-8"))
    processor = next(
        node for node in source.body
        if isinstance(node, ast.ClassDef) and node.name == "CohereAsrV2Processor"
    )
    names = {"_split_words", "_map_to_ctc_labels"}
    methods = [node for node in processor.body if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in methods} != names:
        raise ValueError("Expected both pinned official text methods")
    minimal = ast.Module(body=[ast.ClassDef(
        name="ProcessorTextMethods", bases=[], keywords=[], body=methods, decorator_list=[]
    )], type_ignores=[])
    namespace = {"unicodedata": unicodedata, "pre_tokenizers": pre_tokenizers}
    exec(compile(ast.fix_missing_locations(minimal), "pinned_processor_text_methods", "exec"), namespace)
    result = namespace["ProcessorTextMethods"]()
    result.tokenizer = BackendAdapter(assets["tokenizer.json"])
    result.alignment_tokenizer = BackendAdapter(assets["alignment_tokenizer.json"])
    result.word_start_token = "▁"
    return result


def utf8_grouped_words(processor, pieces):
    """Complete each Unicode scalar before decoding a byte fallback sequence."""
    decoder = codecs.getincrementaldecoder("utf-8")("strict")
    words = []
    for piece in pieces:
        byte_piece = re.fullmatch(r"<0x([0-9A-Fa-f]{2})>", piece)
        if byte_piece:
            words.extend(decoder.decode(bytes([int(byte_piece.group(1), 16)])))
        else:
            if decoder.getstate()[0]:
                raise ValueError("Incomplete UTF-8 scalar before a non-byte token")
            words.append(processor.tokenizer.convert_tokens_to_string([piece]))
    decoder.decode(b"", final=True)
    return words


def grouped_labels(processor, text):
    blank = processor.alignment_tokenizer.convert_tokens_to_ids(processor.word_start_token)
    return [[word, [label for label in processor.alignment_tokenizer.encode(
        unicodedata.normalize("NFKC", word).casefold(), add_special_tokens=False
    ) if label != blank]] for word in utf8_grouped_words(processor, processor.tokenizer.tokenize(text))]


def timing_target(word_labels) -> str:
    return "".join(word for word, labels in word_labels if labels)


def character_audit(predictions, failures, manifest):
    failure_by_id = {row["id"]: row for row in failures["records"]}
    reference_by_id = {row["id"]: row for row in manifest["samples"]}
    clips, omitted = [], Counter()
    for row in predictions["records"]:
        if row["asr_status"] != "ok" or not isinstance(row["asr_text"], str):
            raise ValueError("This fixed diagnosis requires the 40 saved ASR texts")
        if row["status"] == "ok":
            timed = "".join(unit["text"] for unit in row["units"])
        else:
            timed = "".join(unit["word"] for unit in failure_by_id[row["id"]]["word_timestamps"])
        full, target = normalized(row["asr_text"]), normalized(timed)
        missing = []
        for op, i, j, _k, _l in difflib.SequenceMatcher(None, full, target, autojunk=False).get_opcodes():
            if op == "equal":
                continue
            if op != "delete":
                raise ValueError(f"Unexpected coverage difference for {row['id']}: {op}")
            missing.append(full[i:j])
            omitted.update(full[i:j])
        reference = reference_by_id[row["id"]]
        clips.append({
            "id": row["id"], "speaker": reference["speaker"], "context_id": reference["context_id"],
            "reference_text": reference["reference_text"], "asr_text": row["asr_text"],
            "original_export_status": row["status"], "observed_timed_text": target,
            "missing_spans": missing,
        })
    full_counts = Counter("".join(normalized(row["asr_text"]) for row in clips))
    timed_counts = Counter("".join(row["observed_timed_text"] for row in clips))
    stats = [{
        "character": char, "codepoint": f"U+{ord(char):04X}", "utf8_hex": char.encode().hex(),
        "asr_occurrences": full_counts[char], "timed_occurrences": timed_counts[char],
        "missing_occurrences": omitted[char],
        "ids": [row["id"] for row in clips if char in "".join(row["missing_spans"])],
    } for char in sorted(omitted)]
    return {
        "scope": "Character presence in the saved 40 clips; no difficulty or timing-accuracy measurement",
        "normalization": "NFKC, casefold, remove Unicode whitespace and P* punctuation; count code points",
        "timed_text_sources": "32 final exports; 8 retained native word_timestamps for export errors",
        "summary": {
            "clip_count": len(clips), "export_error_count": len(failure_by_id),
            "unique_missing_characters": len(omitted), "missing_occurrences": sum(omitted.values()),
            "asr_occurrences_of_missing_character_set": sum(full_counts[c] for c in omitted),
            "timed_occurrences_of_missing_character_set": sum(timed_counts[c] for c in omitted),
            "missing_spans": sum(len(row["missing_spans"]) for row in clips),
            "normalized_asr_codepoints": sum(full_counts.values()),
            "normalized_timed_codepoints": sum(timed_counts.values()),
        },
        "missing_character_statistics": stats, "records": clips,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-dir", required=True, type=Path)
    parser.add_argument("--benchmark-dir", type=Path, default=HERE.parent / "cohere-transcribe-2-20261210")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    provenance = json.loads((HERE / "provenance.json").read_text())
    if tokenizers.__version__ != provenance["tokenizers_version"]:
        raise ValueError(f"Expected tokenizers=={provenance['tokenizers_version']}")
    assets = {row["filename"]: checked_bytes(args.assets_dir / row["filename"], row["sha256"])
              for row in provenance["downloaded_assets"]}
    inputs = {row["filename"]: json.loads(checked_bytes(args.benchmark_dir / row["filename"], row["sha256"]))
              for row in provenance["benchmark_inputs"]}
    processor = processor_from_assets(assets)
    audit = character_audit(inputs["cohere.predictions.json"], inputs["native-alignment-failures.json"], inputs["manifest.json"])
    records = []
    for row in audit["records"]:
        full = normalized(row["asr_text"])
        original = timing_target(processor._map_to_ctc_labels(row["asr_text"], True))
        grouped = timing_target(grouped_labels(processor, row["asr_text"]))
        records.append({
            "id": row["id"], "asr_text": row["asr_text"], "original_export_status": row["original_export_status"],
            "official_timing_target_text": original, "official_lexical_coverage_ok": normalized(original) == full,
            "grouped_timing_target_text": grouped, "grouped_lexical_coverage_ok": normalized(grouped) == full,
        })
    failed_ids = [row["id"] for row in records if not row["official_lexical_coverage_ok"]]
    original_failed = [row["id"] for row in records if row["original_export_status"] == "error"]
    coverage = {
        "scope": "Text preprocessing on all 40 previously transcribed texts; no audio or time estimation",
        "records": records,
        "summary": {
            "count": len(records),
            "official_target_coverage_count": sum(row["official_lexical_coverage_ok"] for row in records),
            "grouped_target_coverage_count": sum(row["grouped_lexical_coverage_ok"] for row in records),
            "failed_ids_match_original_export_failures": failed_ids == original_failed,
            "failure_ids": failed_ids,
        },
    }
    character_results = []
    for character in "箸牡蠣飴鮭履慣吐橋酒":
        pieces = processor.tokenizer.tokenize(character)
        character_results.append({
            "text": character, "role": "missing" if character in "箸牡蠣飴鮭履慣吐" else "control",
            "main_vocab_has_literal_character": processor.tokenizer.convert_tokens_to_ids(character) is not None,
            "alignment_vocab_has_literal_character": processor.alignment_tokenizer.convert_tokens_to_ids(character) is not None,
            "main_pieces": pieces, "main_decoded_together": processor.tokenizer.convert_tokens_to_string(pieces),
            "official_split_words": processor._split_words(character, True),
            "official_word_labels": processor._map_to_ctc_labels(character, True),
            "utf8_grouped_word_labels": grouped_labels(processor, character),
        })
    probe = {
        "scope": "Unmodified official text methods through a Rust tokenizer adapter; no full AutoProcessor or inference",
        "alignment_blank_id": processor.alignment_tokenizer.convert_tokens_to_ids(processor.word_start_token),
        "alignment_unk_id": processor.alignment_tokenizer.convert_tokens_to_ids("<unk>"),
        "records": character_results,
    }
    observed_match = sum(normalized(row["official_timing_target_text"]) == item["observed_timed_text"]
                         for row, item in zip(records, audit["records"]))
    expected = provenance["expected"]
    if coverage["summary"] != expected["coverage_summary"]:
        raise ValueError("All-40 text coverage differs from the recorded diagnosis")
    if audit["summary"] != expected["character_audit_summary"] or observed_match != 40:
        raise ValueError("Saved character coverage differs from the recorded diagnosis")
    missing_character_results = [row for row in character_results if row["role"] == "missing"]
    original_labeled = sum(bool(timing_target(row["official_word_labels"])) for row in missing_character_results)
    grouped_labeled = sum(bool(timing_target(row["utf8_grouped_word_labels"])) for row in missing_character_results)
    if (original_labeled, grouped_labeled) != (0, 8):
        raise ValueError("Single-character label coverage differs from the recorded diagnosis")
    verification = {
        "asset_and_benchmark_sha256_verified": True, "tokenizers_version": tokenizers.__version__,
        "expected_character_audit_matches": True, "expected_all40_coverage_matches": True,
        "official_target_matches_observed_timed_text_count": observed_match,
        "official_missing_characters_with_nonempty_labels": original_labeled,
        "grouped_missing_characters_with_nonempty_labels": grouped_labeled,
        "audio_inference_performed": False, "timestamps_generated": False,
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for filename, value in [
        ("character-audit.json", audit), ("official-character-probe.json", probe),
        ("all40-text-coverage.json", coverage), ("verification.json", verification),
    ]:
        (args.output_dir / filename).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"coverage": coverage["summary"], "verification": verification}, ensure_ascii=False))


if __name__ == "__main__":
    main()
