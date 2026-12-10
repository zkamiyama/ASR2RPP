"""Check the pending Transformers PR's text methods with pinned real tokenizers.

This does not load an acoustic model, generate logits, or measure timestamps.
Requires tokenizers==0.23.1 and the three separately downloaded source assets.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import unicodedata

import tokenizers
from tokenizers import pre_tokenizers


HERE = Path(__file__).resolve().parent
PR_COMMIT = 'cd05285774cb7be5f6ae017b74d082d4d570f02a'
PINS = {
    'processor':'2e06bbc51a9f1c29e0131109e397082271cb52ce864f4efbaeb263abc4497181',
    'tokenizer':'e1d0e811976d86979b8d4320d26b52c626b45588b1d9bb39846613bdb054fee5',
    'alignment_tokenizer':'f8cc0473d6eddf38289a2084c3a12bbf211911ff95819fe5f3ee43c113bb1587',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in PINS:
        parser.add_argument('--' + key.replace('_','-'), type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert tokenizers.__version__ == '0.23.1'
    assets = {}
    for key, expected in PINS.items():
        data = getattr(args, key).read_bytes()
        actual = hashlib.sha256(data).hexdigest()
        if actual != expected:
            raise ValueError(f'{key}: SHA-256 mismatch: {actual}')
        assets[key] = data
    helpers_path = HERE.parent / 'cohere-transcribe-2-timestamp-diagnosis-20261210/probe_text_preprocessing.py'
    spec = importlib.util.spec_from_file_location('text_probe_helpers', helpers_path)
    helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helpers)
    source = ast.parse(assets['processor'].decode())
    klass = next(n for n in source.body if isinstance(n, ast.ClassDef) and n.name == 'CohereAsrV2Processor')
    methods = [n for n in klass.body if isinstance(n, ast.FunctionDef)
               and n.name in {'_split_words','_map_to_ctc_labels'}]
    constant = next(n for n in source.body if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == '_BYTE_FALLBACK_PIECE' for t in n.targets))
    assert len(methods) == 2
    module = ast.Module(body=[constant, ast.ClassDef(name='TextMethods', bases=[], keywords=[],
                        body=methods, decorator_list=[])], type_ignores=[])
    namespace = {'re':re, 'unicodedata':unicodedata, 'pre_tokenizers':pre_tokenizers}
    exec(compile(ast.fix_missing_locations(module), 'pinned_PR51946_text_methods', 'exec'), namespace)
    processor = namespace['TextMethods']()
    processor.tokenizer = helpers.BackendAdapter(assets['tokenizer'])
    processor.alignment_tokenizer = helpers.BackendAdapter(assets['alignment_tokenizer'])
    processor.word_start_token = '▁'
    predictions = HERE.parent / 'cohere-transcribe-2-20261210/cohere.predictions.json'
    data = helpers.checked_bytes(predictions, '45b692ee281b5d39611d40df5a8df35a87538d33db934145ea1224e7cfe9bc53')
    rows = []
    for row in json.loads(data)['records']:
        labels = processor._map_to_ctc_labels(row['asr_text'], True)
        target = helpers.timing_target(labels)
        rows.append({'id':row['id'], 'asr_text':row['asr_text'], 'word_labels':labels,
                     'target_text':target, 'lexical_coverage_ok':helpers.normalized(target)==helpers.normalized(row['asr_text'])})
    characters = [{'character':c, 'word_labels':processor._map_to_ctc_labels(c, True)} for c in '箸牡蠣飴鮭履慣吐']
    extra = []
    for text in ('野生児は捨てられた', '较能顺利达成', '箸牡蠣飴鮭履慣吐', '𠮷野家', '�箸�'):
        labels = processor._map_to_ctc_labels(text, True)
        extra.append({'text':text, 'split_words':processor._split_words(text, True),
                      'word_labels':labels, 'completed':True})
    assert len(rows)==40 and all(row['lexical_coverage_ok'] for row in rows)
    assert all(any(labels for _word,labels in row['word_labels']) for row in characters)
    result = {'schema_version':1, 'status':'passed', 'date_jst':'2026-12-10',
              'scope':'Two unchanged official text methods plus their byte-piece regex, extracted by AST and run via four real-tokenizer adapter methods; no AutoProcessor, weights, audio, acoustic logits, or timestamp generation.',
              'pull_request':'https://github.com/huggingface/transformers/pull/51946',
              'pr_commit':PR_COMMIT, 'tokenizers_version':tokenizers.__version__, 'asset_sha256':PINS,
              'predictions_sha256':hashlib.sha256(data).hexdigest(),
              'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'summary':{'full_texts_retained':40, 'count':40, 'formerly_missing_characters_with_labels':8,
                         'extra_text_cases_completed':len(extra), 'timestamp_accuracy_evaluated':False},
              'records':rows, 'characters':characters, 'extra_text_cases':extra}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(result['summary'], ensure_ascii=False))


if __name__ == '__main__':
    main()
