#!/usr/bin/env python3
"""Validate completed ASR2RPP exports and score the fixed forty-audio corpus.

This collector never runs recognition or sends reference text to an engine.
It retains failed inputs in the scorer and copies native token values without
splitting, interpolation, rounding, or repairs.
"""
from __future__ import annotations

import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
import shutil
import sys


REPO = next(p for p in Path(__file__).resolve().parents if (p / 'asr2rpp/quality.py').is_file())
sys.path.insert(0, str(REPO))
spec = importlib.util.spec_from_file_location('benchmark_quality', REPO / 'tools/benchmark_quality.py')
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)
from asr2rpp.outputs import validate_document
from asr2rpp.quality import compare_quality, normalize_text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--exports', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--system', default='cohere-speech-patched-app')
    args = parser.parse_args()
    import opentimelineio as otio
    manifest, samples = benchmark.load_manifest(args.manifest.resolve())
    original = REPO / 'docs/validation/cohere-transcribe-2-20261210'
    speech = REPO / 'docs/validation/cohere-transcribe-2-speech-cpp-20261210'
    published_manifest = benchmark.read_json(original / 'manifest.json')
    if (manifest['schema_version'] != published_manifest['schema_version']
            or manifest['samples'] != published_manifest['samples']
            or any(manifest['provenance'][key] != published_manifest['provenance'][key]
                   for key in ('dataset', 'selection'))):
        raise ValueError('The input manifest must match the published fixed corpus')
    exports, output = args.exports.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    baselines = [benchmark.read_json(original / (name + '.predictions.json'))
                 for name in ('anime-vad', 'anime-qwen', 'cohere')]
    baselines.append(benchmark.read_json(speech / 'predictions.json'))
    old = {r['id']: r for r in baselines[-1]['records']}
    records = benchmark.collect_records(samples, exports, 'ASR2RPP produced no complete export')
    checked, artifacts, runtimes, model_definitions = [], {}, {}, {}
    by_id = {s['id']: s for s in samples}
    for record in records:
        sample = by_id[record['id']]
        if record['audio_sha256'] != sample['audio_sha256']:
            raise ValueError('Source checksum changed')
        if record['status'] != 'ok':
            continue
        path = Path(record['artifact'])
        document = benchmark.read_json(path)
        validate_document(document)
        raw = document['results']['asr/native.json']['data']
        units = document['transcript']['units']
        if raw['stop'] != 'complete' or 'untimed' in raw:
            raise ValueError('Incomplete native result was exported')
        if raw['text'] != ''.join(u['text'] for u in units):
            raise ValueError('Export units do not cover the native full transcript')
        values = [{k: u[k] for k in ('start', 'end', 'text')} for u in units]
        if values != [{k: t[k] for k in ('start', 'end', 'text')} for t in raw['tokens']]:
            raise ValueError('Export changed native token values')
        timeline = otio.adapters.read_from_file(str(path.with_suffix('.otio')))
        if not list(timeline.tracks):
            raise ValueError('OTIO has no tracks')
        rpp = path.with_suffix('.rpp').read_text(encoding='utf-8-sig')
        if not rpp.startswith('<REAPER_PROJECT') or sample['audio_path'].name not in rpp:
            raise ValueError('RPP header or source reference is missing')
        files = {fmt: {'sha256': benchmark.digest(path.with_suffix('.' + fmt)),
                       'bytes': path.with_suffix('.' + fmt).stat().st_size}
                 for fmt in ('json', 'rpp', 'otio')}
        row = {'id': record['id'], 'source_sha256': sample['audio_sha256'],
               'native': raw, 'export_units': units, 'exports': files,
               'same_asr_text_as_unpatched': raw['text'] == old[record['id']]['asr_text'],
               'same_token_values_as_unpatched': values == [
                   {k: t[k] for k in ('start', 'end', 'text')} for t in old[record['id']]['units']]}
        checked.append(row)
        runtimes[record['id']] = document['settings']['runtime_provenance']['asr']
        model_definitions[record['id']] = document['provenance']['model_definitions']
        artifacts[record['id']] = files
        # Keep the full export for the two motivating examples as well.
        if record['id'] in ('JP_S006_08', 'JP_S007_49'):
            shutil.copyfile(path, output / (record['id'] + '.export.json'))
        # Full per-file provenance remains in the source export; common hashes
        # below identify the code, runtime, model and model definition.
        record.pop('provenance', None)
    source_paths = [*sorted((REPO / 'asr2rpp').glob('*.py')),
                    REPO / 'tools/benchmark_quality.py', REPO / 'native/versions.json',
                    REPO / 'tools/build_native.py', REPO / 'models/cohere-transcribe-2.toml',
                    *sorted((REPO / 'native/patches').glob('*.patch')), Path(__file__)]
    sources = {str(p.relative_to(REPO)): benchmark.digest(p) for p in source_paths if p.is_file()}
    metadata = {'manifest_sha256': benchmark.digest(args.manifest), 'source_hashes': sources,
                'runtimes': runtimes, 'model_definitions': model_definitions,
                'counts': dict(Counter(r['status'] for r in records)),
                'app_export_evaluated': True, 'reference_sent_to_inference': False,
                'timing_note': 'Native token intervals retained. Both target edges must be explicit; no character interpolation.'}
    prediction = {'schema_version': 1, 'system': args.system, 'metadata': metadata, 'records': records}
    benchmark.write_json(output / 'predictions.json', prediction)
    scores = compare_quality(manifest, [*baselines, prediction], bootstrap_samples=1000, seed=20261210)
    benchmark.write_json(output / 'scores.json', scores)
    audit = benchmark.read_json(REPO / 'docs/validation/cohere-transcribe-2-timestamp-diagnosis-20261210/character-audit.json')
    characters = {r['character'] for r in audit['missing_character_statistics']}
    recovered = []
    for row in checked:
        for token in row['native']['tokens']:
            lexical = normalize_text(token['text'])
            if any(c in characters for c in lexical):
                recovered.append({'id': row['id'], **token,
                                  'independent_single_character': len(lexical) == 1})
    summary = {'samples': len(samples), 'complete_three_format_exports': len(checked),
               'native_token_values_preserved': len(checked),
               'same_asr_text_as_unpatched': sum(r['same_asr_text_as_unpatched'] for r in checked),
               'same_token_values_as_unpatched': sum(r['same_token_values_as_unpatched'] for r in checked),
               'formerly_missing_character_tokens': len(recovered),
               'formerly_missing_characters_with_independent_intervals': sum(r['independent_single_character'] for r in recovered)}
    benchmark.write_json(output / 'verification.json', {
        'schema_version': 1, 'status': 'passed' if len(checked) == len(samples) else 'partial',
        'scope': 'Actual CPU ASR2RPP CLI exports. JSON schema, native equality, OTIO readback, RPP header/reference, source hashes checked. REAPER playback and GPU inference not tested.',
        'summary': summary, 'recovered_character_tokens': recovered, 'records': checked,
        'artifacts': artifacts, 'metadata': metadata})
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
