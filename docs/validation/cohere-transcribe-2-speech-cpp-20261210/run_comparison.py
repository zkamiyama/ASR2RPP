#!/usr/bin/env python3
"""Run speech.cpp once on the fixed corpus and reuse ASR2RPP's quality scorer.

This audits native CLI output, not the ASR2RPP export path. Token text is kept
exactly as returned; no character is split, retimed, interpolated, or repaired.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import importlib.util
import json
import math
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time


REPO = next((p for p in Path(__file__).resolve().parents
             if (p / 'asr2rpp/quality.py').is_file()
             and (p / 'tools/benchmark_quality.py').is_file()), None)
if REPO is None:
    raise RuntimeError('Place this script inside an ASR2RPP checkout')
ROOT = REPO.parent
BASELINES = REPO / 'docs/validation/cohere-transcribe-2-20261210'
SYSTEM = 'speech-cpp-v0.15.0-cohere'
sys.path.insert(0, str(REPO))
spec = importlib.util.spec_from_file_location('benchmark_quality', REPO / 'tools/benchmark_quality.py')
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)
from asr2rpp.quality import compare_quality, normalize_text, validate_manifest


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    with path.open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')


def file_info(path):
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': benchmark.digest(path)}


def git_revision(path):
    result = subprocess.run(['git', '-C', str(path), 'rev-parse', 'HEAD'],
                            capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def reject_constant(value):
    raise ValueError('Non-finite JSON number: ' + value)


def convert(sample, rows, output_dir):
    record = {'id': sample['id'], 'audio_sha256': sample['audio_sha256'],
              'status': 'error', 'text': '', 'units': [],
              'asr_status': 'error', 'asr_text': ''}
    if len(rows) != 1:
        record['error'] = 'No native JSON output' if not rows else 'Duplicate native JSON outputs'
        record['artifacts'] = [str(path.relative_to(output_dir)) for _, path in rows]
        return record
    raw, artifact = rows[0]
    record['artifact'] = str(artifact.relative_to(output_dir))
    record['artifact_sha256'] = benchmark.digest(artifact)
    record['native_stop'] = raw.get('stop')
    record['native_untimed'] = raw.get('untimed')
    if isinstance(raw.get('text'), str):
        record.update(asr_status='ok', asr_text=raw['text'],
                      asr_text_source=record['artifact'] + ':text')
    try:
        if record['asr_status'] != 'ok':
            raise ValueError('Native JSON has no string transcript')
        if raw.get('stop') != 'complete':
            raise ValueError('Native stop was not complete: ' + str(raw.get('stop')))
        tokens = raw.get('tokens')
        if not isinstance(tokens, list):
            raise ValueError('Native tokens must be an array')
        units = []
        for index, token in enumerate(tokens):
            if not isinstance(token, dict) or not isinstance(token.get('text'), str):
                raise ValueError(f'Invalid token text at index {index}')
            start, end = token.get('start'), token.get('end')
            if (type(start) not in (int, float) or type(end) not in (int, float)
                    or not math.isfinite(start) or not math.isfinite(end)
                    or start < 0 or end <= start or end > sample['duration'] + 1e-6):
                raise ValueError(f'Invalid token interval at index {index}: {start!r}, {end!r}')
            units.append({'start': start, 'end': end, 'text': token['text'], 'granularity': 'token'})
        if raw.get('untimed') and units:
            raise ValueError('Native untimed result unexpectedly contains tokens')
        record.update(status='ok', text=raw['text'], units=units)
        record['units_text'] = ''.join(unit['text'] for unit in units)
        record['normalized_units_cover_text'] = normalize_text(record['units_text']) == normalize_text(raw['text'])
    except ValueError as exc:
        record['error'] = str(exc)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--speech-exe', required=True, type=Path)
    parser.add_argument('--model', required=True, type=Path)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--existing-run-dir', type=Path,
                        help='Collect a completed invocation.json/stdout/stderr without running inference')
    args = parser.parse_args()
    exe, model, manifest_path, output = (p.resolve() for p in
        (args.speech_exe, args.model, args.manifest, args.output_dir))
    if not exe.is_file() or not model.is_file():
        parser.error('--speech-exe and --model must be existing local files')
    manifest, samples = benchmark.load_manifest(manifest_path)
    validate_manifest(manifest)
    baseline_paths = [BASELINES / (name + '.predictions.json')
                      for name in ('anime-vad', 'anime-qwen', 'cohere')]
    baselines = [benchmark.read_json(path) for path in baseline_paths]
    # Fail before inference if the published controls are not the same corpus.
    for prediction in baselines:
        by_id = {record['id']: record for record in prediction['records']}
        if set(by_id) != {sample['id'] for sample in samples}:
            raise ValueError('Baseline IDs differ from the manifest')
        if any(by_id[s['id']].get('audio_sha256') != s['audio_sha256'] for s in samples):
            raise ValueError('Baseline audio hashes differ from the manifest')
    command = [str(exe), 'asr', str(model), '--device', 'cpu', '--threads', '8',
               '--language', 'ja', '--transcript-mode', 'verbatim', '--timestamps',
               '--format', 'json', *[str(s['audio_path']) for s in samples]]
    existing = args.existing_run_dir.resolve() if args.existing_run_dir else None
    existing_invocation = benchmark.read_json(existing / 'invocation.json') if existing else None
    if existing_invocation is not None:
        if existing_invocation.get('command') != command:
            raise ValueError('Existing invocation command does not match the requested fixed protocol')
        if type(existing_invocation.get('returncode', existing_invocation.get('native_returncode'))) is not int:
            raise ValueError('Existing run has no final returncode; wait for inference to finish')
    output.mkdir(parents=True, exist_ok=False)
    (output / 'native').mkdir()
    source_paths = [Path(__file__).resolve(), REPO / 'asr2rpp/quality.py',
                    REPO / 'tools/benchmark_quality.py']
    speech_source = ROOT / 'investigation/speech-cpp'
    source_paths += [speech_source / p for p in
                     ('tools/cli/asr.cpp', 'tools/common/transcript.cpp')]
    metadata = {
        'created_utc': now(), 'system': SYSTEM,
        'command': command, 'working_directory': str(ROOT),
        'config': {'device': 'cpu', 'threads': 8, 'language': 'ja',
                   'transcript_mode': 'verbatim', 'timestamps': True, 'format': 'json'},
        'manifest': file_info(manifest_path), 'model': file_info(model),
        'binary': file_info(exe), 'sources': [file_info(p) for p in source_paths if p.is_file()],
        'source_revisions': {'asr2rpp': git_revision(REPO), 'speech_cpp_inspected_checkout': git_revision(speech_source)},
        'source_note': 'Inspected checkout revision is not a build attestation for the prebuilt executable; binary SHA256 identifies what ran.',
        'baseline_predictions': [file_info(path) for path in baseline_paths],
        'host': {'platform': platform.platform(), 'python': sys.version},
        'sample_count': len(samples), 'audio_seconds': sum(s['duration'] for s in samples),
        'app_export_evaluated': False,
        'status_semantics': 'ok means native JSON accepted by this adapter, not successful ASR2RPP timed export',
        'text_evaluation': 'native CLI full transcript; ASR2RPP exporter was not run',
        'asr_text_evaluation': 'native text retained even when timing adaptation fails; missing or malformed output scores as empty',
        'units_evaluation': 'Exact native tokens in seconds; no interpolation, splitting, merging, or coverage repair',
        'timing_note': 'Text preservation in a token does not establish an independent timestamp for each character; the scorer requires both target boundaries.',
        'scorer_delivered_cer_note': 'For this system only, delivered_cer means adapter-accepted native transcript, not ASR2RPP export success.',
        'reference_sent_to_inference': False,
    }
    if existing_invocation is not None:
        for key in ('binary', 'model', 'manifest'):
            if existing_invocation.get(key + '_sha256') != metadata[key]['sha256']:
                raise ValueError('Existing invocation ' + key + ' checksum differs')
        metadata['existing_run'] = str(existing)
        metadata['native_invocation'] = existing_invocation
    write_json(output / 'invocation.json', metadata)
    print(('Collecting completed native run' if existing else f'Running {len(samples)} WAV files in one native invocation')
          + f'; logs: {output}', flush=True)
    started = time.monotonic()
    invocation_error = None
    returncode = None
    process = None
    if existing:
        for name in ('native.stdout.jsonl', 'native.stderr.log'):
            shutil.copyfile(existing / name, output / name)
        shutil.copyfile(existing / 'invocation.json', output / 'original-invocation.json')
        returncode = existing_invocation.get('returncode', existing_invocation.get('native_returncode'))
        metadata.update(native_started_utc=existing_invocation.get('started_utc'),
                        native_finished_utc=existing_invocation.get('finished_utc'),
                        native_elapsed_seconds=existing_invocation.get('elapsed_seconds'),
                        collected_utc=now())
    else:
        metadata['native_started_utc'] = now()
        with (output / 'native.stdout.jsonl').open('xb') as stdout, (output / 'native.stderr.log').open('xb') as stderr:
            try:
                process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr)
                returncode = process.wait()
            except (OSError, KeyboardInterrupt) as exc:
                invocation_error = type(exc).__name__ + ': ' + str(exc)
                if process is not None:
                    process.terminate()
                    try:
                        returncode = process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        returncode = process.wait()
        metadata.update(native_finished_utc=now(), native_elapsed_seconds=time.monotonic() - started)
    metadata.update(native_returncode=returncode, invocation_error=invocation_error)
    by_audio = {str(s['audio_path']): s['id'] for s in samples}
    rows = defaultdict(list)
    protocol_errors = []
    for number, line in enumerate((output / 'native.stdout.jsonl').read_bytes().splitlines(keepends=True), 1):
        artifact = output / 'native' / f'{number:04d}.json'
        artifact.write_bytes(line)
        try:
            value = json.loads(line, parse_constant=reject_constant)
            if not isinstance(value, dict) or not isinstance(value.get('file'), str):
                raise ValueError('Expected object with string file field')
            native_file = str(Path(value['file']).resolve())
            if native_file not in by_audio:
                raise ValueError('Unexpected native file: ' + value['file'])
            rows[by_audio[native_file]].append((value, artifact))
        except (ValueError, UnicodeDecodeError) as exc:
            protocol_errors.append({'line': number, 'artifact': str(artifact.relative_to(output)), 'error': str(exc)})
    records = [convert(sample, rows[sample['id']], output) for sample in samples]
    changed_audio = []
    for sample, record in zip(samples, records):
        if benchmark.digest(sample['audio_path']) != sample['audio_sha256']:
            changed_audio.append(sample['id'])
            record.update(status='error', text='', units=[], asr_status='error', asr_text='',
                          error='Audio checksum changed during inference')
    metadata.update(protocol_errors=protocol_errors, changed_audio_ids=changed_audio,
                    native_adapter_counts=dict(Counter(r['status'] for r in records)),
                    asr_counts=dict(Counter(r['asr_status'] for r in records)))
    prediction = {'schema_version': 1, 'system': SYSTEM, 'metadata': metadata, 'records': records}
    write_json(output / 'predictions.json', prediction)
    scores = compare_quality(manifest, [*baselines, prediction], bootstrap_samples=1000, seed=20261210)
    write_json(output / 'scores.json', scores)
    artifacts = {str(path.relative_to(output)): {'sha256': benchmark.digest(path), 'bytes': path.stat().st_size}
                 for path in sorted(output.rglob('*')) if path.is_file()}
    write_json(output / 'run.json', {'schema_version': 1, 'metadata': metadata, 'artifacts': artifacts,
                                    'failure_ids': [r['id'] for r in records if r['status'] == 'error']})
    print(json.dumps({'native_returncode': returncode, 'adapter_counts': metadata['native_adapter_counts'],
                      'predictions': str(output / 'predictions.json'), 'scores': str(output / 'scores.json')}, ensure_ascii=False), flush=True)
    return 0 if returncode == 0 and not protocol_errors and not changed_audio and all(r['status'] == 'ok' for r in records) else 1


if __name__ == '__main__':
    raise SystemExit(main())
