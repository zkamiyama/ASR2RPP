#!/usr/bin/env python3
"""Make speech.cpp text-check inputs from unmodified Transformers PR 51946 AST.

This runs official text preprocessing with the Rust tokenizers backend only.
It neither constructs the full processor nor loads neural tensors or audio.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import sys
import unicodedata

import tokenizers
from tokenizers import Tokenizer, pre_tokenizers


METHODS = {'_alignment_targets', '_split_words', '_map_to_ctc_labels'}
HELPERS = {'_is_chinese_or_japanese_char', '_is_chinese_or_japanese_script'}
CONSTANTS = {'_BYTE_FALLBACK_PIECE', '_NO_SPACE_LANGS'}
PR_COMMIT = 'cd05285774cb7be5f6ae017b74d082d4d570f02a'
SOURCE_SHA256 = {
    'processor': '2e06bbc51a9f1c29e0131109e397082271cb52ce864f4efbaeb263abc4497181',
    'tokenizer': 'e1d0e811976d86979b8d4320d26b52c626b45588b1d9bb39846613bdb054fee5',
    'alignment_tokenizer': 'f8cc0473d6eddf38289a2084c3a12bbf211911ff95819fe5f3ee43c113bb1587',
}


class BackendAdapter:
    """The calls made by the official methods, forwarded to the Rust backend."""

    def __init__(self, path):
        self.backend_tokenizer = Tokenizer.from_file(str(path))

    def tokenize(self, text):
        return self.backend_tokenizer.encode(text, add_special_tokens=False).tokens

    def convert_tokens_to_string(self, pieces):
        return self.backend_tokenizer.decoder.decode(pieces)

    def convert_tokens_to_ids(self, piece):
        return self.backend_tokenizer.token_to_id(piece)

    def encode(self, text, add_special_tokens=False):
        return self.backend_tokenizer.encode(text, add_special_tokens=add_special_tokens).ids


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def processor(args):
    source = args.processor.read_text(encoding='utf-8')
    module = ast.parse(source)
    official = next(node for node in module.body if isinstance(node, ast.ClassDef)
                    and node.name == 'CohereAsrV2Processor')
    methods = [node for node in official.body if isinstance(node, ast.FunctionDef) and node.name in METHODS]
    helpers = [node for node in module.body if isinstance(node, ast.FunctionDef) and node.name in HELPERS]
    constants = [node for node in module.body if isinstance(node, ast.Assign)
                 and any(isinstance(target, ast.Name) and target.id in CONSTANTS for target in node.targets)]
    assert {node.name for node in methods} == METHODS
    assert {node.name for node in helpers} == HELPERS
    assert len(constants) == len(CONSTANTS)
    # Method, helper and constant nodes are reused without editing their bodies.
    selected = ast.Module(body=[*constants, *helpers,
        ast.ClassDef(name='OfficialTextMethods', bases=[], keywords=[], body=methods, decorator_list=[])],
        type_ignores=[])
    namespace = {'re': re, 'unicodedata': unicodedata, 'pre_tokenizers': pre_tokenizers}
    exec(compile(ast.fix_missing_locations(selected), str(args.processor), 'exec'), namespace)
    value = namespace['OfficialTextMethods']()
    value.tokenizer = BackendAdapter(args.tokenizer)
    value.alignment_tokenizer = BackendAdapter(args.alignment_tokenizer)
    value.word_start_token = '▁'
    return value, hashlib.sha256(ast.dump(selected, include_attributes=False).encode()).hexdigest()


def cases(predictions):
    for row in json.loads(predictions.read_text(encoding='utf-8'))['records']:
        yield {'id': row['id'], 'category': 'saved_benchmark', 'text': row['asr_text'], 'language': 'ja'}
    for char in '箸牡蠣飴鮭履慣吐':
        yield {'id': f'character_U{ord(char):04X}', 'category': 'known_missing_character', 'text': char, 'language': 'ja'}
    edges = [
        ('official_regression', '野生児は捨てられた', 'ja'),
        ('adjacent_repeat', '箸箸', 'ja'),
        ('adjacent_oov', '牡蠣', 'ja'),
        ('all_known_oov', '箸牡蠣飴鮭履慣吐', 'ja'),
        ('mixed_234_byte', '©箸😀', 'ja'),
        ('four_byte_letter', '𠮷箸𠮷', 'ja'),
        ('nfkc_three_same_origin', 'שּׁ箸', 'ja'),
        ('nfkc_two_same_origin', 'ﭏ牡蠣', 'ja'),
        ('decomposed_marks', 'שּׁ箸', 'ja'),
        ('nfkc_in_vocab', '㌀㍿箸', 'ja'),
        ('ligature', 'ﬃ箸', 'ja'),
        ('width', 'ＡＢＣ１２３ 箸', 'ja'),
        ('combining_grapheme', 'e\u0301箸', 'ja'),
        ('replacement_alone', '\ufffd', 'ja'),
        ('replacement_both_ends', '\ufffd箸\ufffd', 'ja'),
        ('replacement_between_oov', '箸\ufffd牡蠣', 'ja'),
        ('punctuation_between_oov', '箸。牡蠣', 'ja'),
        ('normalized_spaces', '\u00a0箸\u2009牡蠣', 'ja'),
        ('whitespace_newline', '箸\n牡蠣', 'ja'),
        ('empty', '', 'ja'),
        ('punctuation_only', '。！？', 'ja'),
        ('in_vocab_japanese', '橋が長いです。酒がいいです。', 'ja'),
        ('chinese', '湖北的钟表', 'zh'),
        ('spaced_english', 'We use chopsticks, not forks.', 'en'),
        ('spaced_mixed', '箸 牡蠣 café ﬃ', 'en'),
        ('auto_japanese', '箸が長いです。', None),
        ('auto_latin', 'A café with chopsticks.', None),
    ]
    for name, text, language in edges:
        yield {'id': name, 'category': 'edge', 'text': text, 'language': language}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--processor', type=Path, required=True)
    parser.add_argument('--tokenizer', type=Path, required=True)
    parser.add_argument('--alignment-tokenizer', type=Path, required=True)
    parser.add_argument('--saved-predictions', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    for key, expected in SOURCE_SHA256.items():
        if digest(getattr(args, key)) != expected:
            raise ValueError('Input does not match the pinned source SHA-256: ' + key)
    reference, ast_hash = processor(args)
    out = []
    for item in cases(args.saved_predictions):
        text, language = item['text'], item['language']
        words, labels, repeats = reference._alignment_targets(text, language)
        encoding = reference.tokenizer.backend_tokenizer.encode(text, add_special_tokens=False)
        out.append(dict(item, normalized=reference.tokenizer.backend_tokenizer.normalizer.normalize_str(text),
                        tokens=encoding.tokens, token_offsets_codepoints=encoding.offsets,
                        words=words, labels=labels, repeats=repeats))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    provenance = {
        'scope': 'Official processor text methods and helpers by unmodified AST plus Rust tokenizers; no full processor, acoustic heads, neural inference or measured timestamps.',
        'transformers_pull_request': 'https://github.com/huggingface/transformers/pull/51946',
        'transformers_commit': PR_COMMIT,
        'python_version': sys.version,
        'unicode_version': unicodedata.unidata_version,
        'tokenizers_version': tokenizers.__version__,
        'selected_ast_sha256': ast_hash,
        'inputs': {name: {'file': str(path.resolve()), 'sha256': digest(path)} for name, path in {
            'processor': args.processor, 'main_tokenizer': args.tokenizer,
            'alignment_tokenizer': args.alignment_tokenizer, 'saved_predictions': args.saved_predictions,
            'generator': Path(__file__)}.items()},
        'output': {'file': str(args.output.resolve()), 'sha256': digest(args.output)},
        'case_count': len(out),
        'word_count': sum(len(row['words']) for row in out),
        'command': [sys.executable, *sys.argv],
    }
    args.output.with_name('text-oracle-provenance.json').write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'output': str(args.output), 'case_count': len(out),
                      'word_count': provenance['word_count'], 'sha256': digest(args.output)}))


if __name__ == '__main__':
    main()
