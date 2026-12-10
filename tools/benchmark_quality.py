"""Prepare a pinned Japanese corpus and run the real application on blind audio.

Ground-truth text and boundaries are used only by preparation/scoring. The run
subcommand passes audio paths to one ASR2RPP queue invocation per system.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import subprocess
import sys
import time
import unicodedata
import wave


ROOT = Path(__file__).resolve().parents[1]
DATASET_ID = 'HaitongSUN/prosodic-abx'
DATASET_REVISION = 'd607806619aba678030dac10ea086fb19347205a'
DATASET_FILE = 'japanese_pitch_accent/japanese_pitch_accent.parquet'
DATASET_SHA256 = '38f50187296269d92e374c2d624e4473678a4ea95591a71b78e84e2e03bd2490'
DATASET_URL = f'https://huggingface.co/datasets/{DATASET_ID}/resolve/{DATASET_REVISION}/{DATASET_FILE}'
SEED = 20261210
SPEAKERS = tuple(f'JP_S{i:03d}' for i in range(1, 11))
SYSTEMS = {
    'anime-vad': {'asr': 'anime-whisper', 'align': None},
    'anime-qwen': {'asr': 'anime-whisper', 'align': 'qwen-forced-aligner'},
    'cohere': {'asr': 'cohere-transcribe-2', 'align': None},
}
META_COLUMNS = ('id', 'speaker', 'text', 'target', 'surface_kana',
                'target_onset', 'target_offset', 'label', 'context_id')


def digest(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    def invalid(value):
        raise ValueError('Non-finite JSON number: ' + value)
    return json.loads(Path(path).read_text(encoding='utf-8-sig'), parse_constant=invalid)


def write_json(path, value):
    # New run/preparation directories are exclusive, so previous evidence cannot
    # be accidentally mixed into this run or overwritten.
    with Path(path).open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')


def unspace(text):
    return ''.join(c for c in unicodedata.normalize('NFKC', text) if not c.isspace())


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def select_pairs(rows, seed=SEED):
    """Choose one complete initial/medial pair per speaker, before inference.

    Hash ordering is independent of parquet row order and Python RNG versions.
    The two rows in a context pair always stay together.
    """
    groups, seen = defaultdict(list), set()
    for row in rows:
        key = row.get('id')
        if not isinstance(key, str) or not re.fullmatch(r'[A-Za-z0-9_]+', key) or key in seen:
            raise ValueError('Dataset IDs must be unique safe ASCII identifiers')
        seen.add(key)
        if row.get('speaker') not in SPEAKERS or type(row.get('context_id')) is not int:
            raise ValueError('Unexpected speaker/context metadata in the pinned dataset')
        if any(not isinstance(row.get(k), str) or not row[k].strip()
               for k in ('text', 'target', 'surface_kana')):
            raise ValueError(f'{key}: missing full transcript or target')
        text, target = unspace(row['text']), unspace(row['target'])
        if not target or text.count(target) != 1:
            raise ValueError(f'{key}: target must occur exactly once after whitespace normalization')
        start, end = row.get('target_onset'), row.get('target_offset')
        if not all(finite_number(v) for v in (start, end)) or not 0 <= start < end:
            raise ValueError(f'{key}: invalid reference target boundaries')
        groups[(row['speaker'], row['context_id'])].append(row)
    if {r['speaker'] for r in rows} != set(SPEAKERS):
        raise ValueError('All ten speakers are required for the fixed comparison')
    selected = []
    for speaker in SPEAKERS:
        for position in ('initial', 'medial'):
            candidates = []
            for (owner, context), pair in groups.items():
                if owner != speaker or len(pair) != 2:
                    continue
                initial = [unspace(r['text']).startswith(unspace(r['target'])) for r in pair]
                if not all(v == (position == 'initial') for v in initial):
                    continue
                if len({unspace(r['text']) for r in pair}) != 2:
                    continue
                rank = hashlib.sha256(f'{seed}\0{speaker}\0{position}\0{context}'.encode()).hexdigest()
                candidates.append((rank, context, pair))
            if not candidates:
                raise ValueError(f'{speaker}: no complete {position} minimal pair')
            pair = min(candidates, key=lambda x: (x[0], x[1]))[2]
            selected.extend(sorted(pair, key=lambda r: r['id']))
    if len(selected) != 40:
        raise ValueError('Expected exactly 40 selected clips')
    return selected


def parquet_metadata(path):
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError('The prepare command requires pyarrow; install the benchmark extra') from exc
    parquet = pq.ParquetFile(path)
    return parquet, parquet.read(columns=list(META_COLUMNS)).to_pylist()


def selected_audio(parquet, ids):
    """Read embedded audio in bounded batches; never follow original file paths."""
    found = set()
    for batch in parquet.iter_batches(batch_size=32, columns=['id', 'audio']):
        for row in batch.to_pylist():
            key = row['id']
            if key not in ids:
                continue
            audio = row.get('audio')
            data = audio.get('bytes') if isinstance(audio, dict) else None
            if not isinstance(data, (bytes, bytearray, memoryview)) or not data:
                raise ValueError(f'{key}: parquet must contain embedded audio bytes')
            if key in found:
                raise ValueError(f'{key}: duplicate embedded audio')
            found.add(key)
            yield key, bytes(data)
    if found != set(ids):
        raise ValueError('Missing selected audio: ' + ', '.join(sorted(set(ids) - found)))


def ffmpeg_binary(value):
    candidate = Path(value).expanduser()
    found = str(candidate.resolve()) if candidate.is_file() else shutil.which(value)
    if not found:
        raise FileNotFoundError('FFmpeg is required; provide --ffmpeg with an installed executable')
    return found


def pcm_info(path):
    with wave.open(str(path), 'rb') as handle:
        if (handle.getframerate(), handle.getnchannels(), handle.getsampwidth(), handle.getcomptype()) != (16000, 1, 2, 'NONE'):
            raise ValueError('Benchmark audio must be 16 kHz mono PCM16 WAV')
        frames = handle.getnframes()
        if frames <= 0:
            raise ValueError('Benchmark audio is empty')
    return {'sample_rate': 16000, 'channels': 1, 'sample_width_bytes': 2,
            'frames': frames, 'duration_seconds': frames / 16000}


def transcode_audio(data, destination, ffmpeg):
    original = None
    try:
        with wave.open(io.BytesIO(data), 'rb') as source:
            original = {'sample_rate': source.getframerate(), 'channels': source.getnchannels(),
                        'frames': source.getnframes(),
                        'duration_seconds': source.getnframes() / source.getframerate()}
    except (wave.Error, EOFError):
        pass  # FFmpeg also accepts non-WAV encoded bytes; no guessed source duration.
    command = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-nostdin', '-n',
               '-i', 'pipe:0', '-map', '0:a:0', '-map_metadata', '-1',
               '-ac', '1', '-ar', '16000', '-c:a', 'pcm_s16le',
               '-fflags', '+bitexact', '-flags:a', '+bitexact', str(destination)]
    result = subprocess.run(command, input=data, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, timeout=120)
    if result.returncode:
        raise RuntimeError('FFmpeg conversion failed: ' + result.stderr.decode('utf-8', 'replace')[-2000:])
    info = pcm_info(destination)
    if original and abs(info['duration_seconds'] - original['duration_seconds']) > 1 / 16000 + 1e-9:
        raise ValueError('Resampling unexpectedly changed the original audio duration')
    return dict(info, original_wave=original,
                original_encoded_sha256=hashlib.sha256(data).hexdigest(), sha256=digest(destination))


def prepare(parquet_path, output_dir, ffmpeg='ffmpeg', seed=SEED):
    parquet_path, output_dir = Path(parquet_path).resolve(), Path(output_dir).resolve()
    if digest(parquet_path) != DATASET_SHA256:
        raise ValueError('Pinned Japanese parquet SHA-256 mismatch; no audio was prepared')
    parquet, rows = parquet_metadata(parquet_path)
    selected = select_pairs(rows, seed)
    binary = ffmpeg_binary(ffmpeg)
    version = subprocess.check_output([binary, '-version'], text=True).splitlines()[0]
    output_dir.mkdir(parents=True, exist_ok=False)
    audio_dir = output_dir / 'audio'
    audio_dir.mkdir()
    by_id, converted = {r['id']: r for r in selected}, {}
    for key, data in selected_audio(parquet, by_id):
        converted[key] = transcode_audio(data, audio_dir / f'{key}.wav', binary)
        if by_id[key]['target_offset'] > converted[key]['duration_seconds']:
            raise ValueError(f'{key}: target ends beyond the full recording')
    samples = []
    for row in selected:
        initial = unspace(row['text']).startswith(unspace(row['target']))
        samples.append({
            'id': row['id'], 'audio': f"audio/{row['id']}.wav",
            'reference_text': row['text'],
            'target': {'text': row['target'], 'start': row['target_onset'], 'end': row['target_offset']},
            'speaker': row['speaker'], 'context_id': row['context_id'],
            # Historical schema key: this is the first reference word onset,
            # not the boundary of a preceding breath or an utterance-end label.
            'utterance_onset': row['target_onset'] if initial else None,
            'surface_kana': row['surface_kana'], 'accent_label': row['label'],
            'target_position': 'initial' if initial else 'medial',
            'audio_info': converted[row['id']],
        })
    manifest = {'schema_version': 1, 'samples': samples, 'provenance': {
        'created_utc': utc_now(),
        'dataset': {'id': DATASET_ID, 'revision': DATASET_REVISION,
                    'config': 'japanese_pitch_accent', 'split': 'train',
                    'file': DATASET_FILE, 'url': DATASET_URL, 'sha256': DATASET_SHA256,
                    'bytes': parquet_path.stat().st_size, 'license': 'CC-BY-4.0',
                    'paper': 'https://arxiv.org/abs/2604.02102',
                    'reference_boundaries': 'MFA target boundaries manually checked and adjusted by native speakers'},
        'selection': {'seed': seed, 'algorithm': 'sha256(seed NUL speaker NUL position NUL context_id), lowest rank',
                      'count': 40, 'speakers': list(SPEAKERS), 'clips_per_speaker': 4,
                      'complete_pairs_per_speaker': {'initial': 1, 'medial': 1},
                      'available_rows': len(rows), 'selected_ids': [r['id'] for r in samples]},
        'audio': {'ffmpeg_version': version, 'sample_rate': 16000, 'channels': 1,
                  'codec': 'pcm_s16le', 'trimmed': False, 'time_origin_seconds': 0},
        'onset_definition': 'First reference word onset for initial targets only; no utterance-end ground truth',
        'scope': 'Natural short Japanese pitch-accent minimal-pair read speech, not an anime-domain benchmark',
    }}
    destination = output_dir / 'manifest.json'
    write_json(destination, manifest)
    return destination


def load_manifest(path):
    path = Path(path).resolve()
    manifest = read_json(path)
    if manifest.get('schema_version') != 1 or not isinstance(manifest.get('samples'), list) or not manifest['samples']:
        raise ValueError('Unsupported or empty benchmark manifest')
    seen, paths, samples = set(), set(), []
    for sample in manifest['samples']:
        key = sample.get('id')
        if not isinstance(key, str) or not re.fullmatch(r'[A-Za-z0-9_]+', key) or key in seen:
            raise ValueError('Manifest sample IDs must be unique safe ASCII identifiers')
        seen.add(key)
        audio = sample.get('audio')
        if not isinstance(audio, str) or not audio:
            raise ValueError(f'{key}: missing audio path')
        source = (path.parent / audio).resolve()
        if source in paths:
            raise ValueError('Every sample must have a distinct audio path')
        paths.add(source)
        info = pcm_info(source)
        expected = sample.get('audio_info', {}).get('sha256')
        actual = digest(source)
        if not expected or actual != expected:
            raise ValueError(f'{key}: prepared audio checksum missing or changed')
        samples.append(dict(sample, audio_path=source, audio_sha256=actual, duration=info['duration_seconds']))
    return manifest, samples


def system_arguments(system, samples, output_dir, ffmpeg, whisper_exe='', audio_exe=''):
    config = SYSTEMS[system]
    # Neither reference_text nor target nor any reference timestamp enters argv.
    args = ['run', *(str(s['audio_path']) for s in samples), '--format', 'json',
            '--output-dir', str(output_dir), '--threads', '8', '--timing', 'auto',
            '--asr', config['asr'], '--asr-language', 'ja', '--asr-device', 'cpu',
            '--ffmpeg', str(ffmpeg)]
    asr_exe = whisper_exe if config['asr'] == 'anime-whisper' else audio_exe
    if asr_exe:
        args += ['--asr-exe', str(asr_exe)]
    if config['align']:
        args += ['--align', config['align'], '--align-language', 'Japanese', '--align-device', 'cpu']
        if audio_exe:
            args += ['--align-exe', str(audio_exe)]
    return args


def invoke_cli(arguments, logfile, timeout_seconds):
    command = [sys.executable, '-m', 'asr2rpp.cli', *arguments]
    started = time.monotonic()
    with Path(logfile).open('x', encoding='utf-8') as log:
        process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=os.name != 'nt')
        timed_out = False
        try:
            code = process.wait(timeout=timeout_seconds)
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
            if os.name == 'nt':
                subprocess.run(['taskkill', '/F', '/T', '/PID', str(process.pid)],
                               stdout=log, stderr=subprocess.STDOUT, check=False)
            else:
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            if isinstance(exc, KeyboardInterrupt):
                raise
            code, timed_out = -1, True
    return {'command': command, 'returncode': code, 'timed_out': timed_out,
            'elapsed_seconds': time.monotonic() - started, 'log': str(logfile)}


def require_existing_vad(model):
    """Prevent the app's automatic VAD acquisition without --install-models."""
    from asr2rpp.adapters import split_engine_parameters
    from asr2rpp.catalog import weights_root
    from asr2rpp.vad import VAD_FILE, VAD_SHA256, VAD_URL
    params, _ = split_engine_parameters(model, {})
    custom = params.get('vad_model')
    if custom:
        path = Path(custom).expanduser()
        if not path.is_absolute():
            path = (model.definition.parent if model.definition else ROOT) / path
    else:
        path = weights_root() / 'silero-vad' / VAD_SHA256[:16] / VAD_FILE
    if not path.is_file():
        raise FileNotFoundError('VAD model is not installed; use --install-models or the application models install command')
    checksum = digest(path)
    if not custom and checksum != VAD_SHA256:
        raise ValueError('Installed VAD model checksum mismatch')
    return {'path': str(path.resolve()), 'sha256': checksum, 'url': None if custom else VAD_URL}


def joined_text(units):
    from asr2rpp.domain import Unit
    from asr2rpp.transcript import group_units
    fields = Unit.__dataclass_fields__
    return ''.join(u.text for u in group_units([Unit(**{k: v for k, v in row.items() if k in fields}) for row in units]))


def valid_text(value):
    if not isinstance(value, str) or '\x00' in value or '\ufffd' in value:
        return False
    try:
        value.encode('utf-8', errors='strict')
    except UnicodeError:
        return False
    return True


def asr_evidence(results, prefix='results/'):
    """Read only ASR artifacts, including text retained after a timing failure.

    Native full text is preferred over normalized units because rejecting bad
    timestamps must not discard an otherwise valid recognition hypothesis.
    Never read alignment requests or reference text from a benchmark manifest.
    """
    evidence = {'asr_status': 'error', 'asr_text': '', 'asr_text_source': None,
                'native_asr_text': None, 'native_asr_source': None,
                'normalized_asr_text': None, 'normalized_asr_source': None}
    if not isinstance(results, dict):
        return evidence
    results = {k: v for k, v in results.items() if isinstance(k, str) and isinstance(v, dict)}
    raw = results.get('asr/raw.json', {}).get('data')
    native, native_key, native_field = None, 'asr/raw.json', None
    if isinstance(raw, dict):
        if valid_text(raw.get('text')):
            native, native_field = raw['text'], 'text'
        else:
            for key in ('segments', 'transcription'):
                rows = raw.get(key)
                if isinstance(rows, list) and all(isinstance(r, dict) and valid_text(r.get('text')) for r in rows):
                    native, native_field = ''.join(r['text'] for r in rows), key + '[].text'
                    break
    if native is None:
        # Cohere retains this per-request text before parsing its timing file.
        # There must be exactly one file; batch requests and align/text are not
        # valid recognition evidence for this individual source recording.
        text_keys = [k for k, v in results.items()
                     if re.fullmatch(r'asr/native/text_[A-Za-z0-9_]+\.txt', k)
                     and isinstance(v, dict) and v.get('encoding') == 'utf-8'
                     and valid_text(v.get('data'))]
        if len(text_keys) == 1:
            native_key = text_keys[0]
            native, native_field = results[native_key]['data'].strip(), 'text'
    if native is not None:
        evidence.update(native_asr_text=native, native_asr_source=prefix + native_key + ':' + native_field,
                        asr_status='ok', asr_text=native,
                        asr_text_source=prefix + native_key + ':' + native_field,
                        asr_artifact_sha256=results[native_key].get('sha256'))
    for key in ('history/asr_normalized.json', 'asr/normalized.json'):
        units = results.get(key, {}).get('data')
        if not isinstance(units, list) or not all(
                isinstance(u, dict) and valid_text(u.get('text'))
                and all(finite_number(u.get(k)) for k in ('start', 'end'))
                and 0 <= u['start'] <= u['end'] for u in units):
            continue
        normalized = joined_text(units)
        evidence.update(normalized_asr_text=normalized, normalized_asr_source=prefix + key)
        if evidence['asr_status'] != 'ok':
            evidence.update(asr_status='ok', asr_text=normalized, asr_text_source=prefix + key,
                            asr_artifact_sha256=results[key].get('sha256'))
        break
    return evidence


def report_evidence(path, sample):
    """Tie retained ASR text to the original audio hash before recovering it."""
    report = read_json(path)
    if (report.get('source_sha256') != sample['audio_sha256']
            or Path(report.get('source', '')).resolve() != sample['audio_path']
            or report.get('source_unchanged') is False):
        raise ValueError('Retained report source checksum mismatch')
    root, results = Path(path).parent, {}
    candidates = [root / key for key in ('asr/raw.json', 'history/asr_normalized.json', 'asr/normalized.json')]
    candidates += sorted((root / 'asr/native').glob('text_*.txt'))
    for candidate in candidates:
        if candidate.is_symlink() or not candidate.is_file():
            continue
        try:
            data = read_json(candidate) if candidate.suffix == '.json' else candidate.read_text(encoding='utf-8-sig')
            results[candidate.relative_to(root).as_posix()] = {
                'data': data, 'encoding': 'json' if candidate.suffix == '.json' else 'utf-8',
                'sha256': digest(candidate)}
        except (ValueError, UnicodeError, OSError):
            continue
    return dict(asr_evidence(results, str(root) + '/'), provenance=report)


def record_from_document(document, sample, artifact):
    provenance = document.get('provenance', {})
    source = document.get('media', {}).get('source', {})
    if (document.get('schema') != 'asr2rpp.export' or document.get('schema_version') != 1
            or provenance.get('status') != 'completed' or provenance.get('source_unchanged') is not True
            or source.get('sha256') != sample['audio_sha256']):
        raise ValueError('Incomplete export or source checksum mismatch')
    units = document.get('transcript', {}).get('units')
    if not isinstance(units, list) or not units:
        raise ValueError('Missing final timed units')
    for unit in units:
        if not isinstance(unit, dict):
            raise ValueError('Invalid final unit')
        start, end = unit.get('start'), unit.get('end')
        if (not all(finite_number(t) for t in (start, end)) or not 0 <= start < end <= sample['duration'] + 1e-6
                or not valid_text(unit.get('text'))
                or unit.get('granularity') not in ('word', 'token', 'segment')):
            raise ValueError('Invalid or out-of-range final unit')
    final_text = joined_text(units)
    return {'id': sample['id'], 'status': 'ok', 'text': final_text, 'final_text': final_text,
            **asr_evidence(document.get('results', {})),
            'units': units, 'artifact': str(artifact), 'artifact_sha256': digest(artifact),
            'audio_sha256': sample['audio_sha256'], 'provenance': provenance,
            'warnings': document.get('transcript', {}).get('warnings', [])}


def collect_records(samples, output_dir, fallback_error):
    outputs, reports = defaultdict(list), defaultdict(list)
    for path in sorted(Path(output_dir).glob('*.json')):
        try:
            document = read_json(path)
            if isinstance(document, dict) and document.get('schema') == 'asr2rpp.export':
                source = Path(document['media']['source']['path']).resolve()
                outputs[source].append((path, document))
        except (ValueError, TypeError, KeyError, OSError):
            continue
    for path in sorted(Path(output_dir).glob('*.asr2rpp/manifest.json')):
        try:
            report = read_json(path)
            if isinstance(report, dict) and isinstance(report.get('source'), str):
                reports[Path(report['source']).resolve()].append((path, report))
        except (ValueError, TypeError, KeyError, OSError):
            continue
    records = []
    for sample in samples:
        source = sample['audio_path']
        found = outputs[source]
        retained = reports[source]
        failure = (retained[0][1].get('error') or retained[0][1].get('status') or fallback_error) if len(retained) == 1 else fallback_error
        unchanged = False
        try:
            unchanged = digest(source) == sample['audio_sha256']
            if not unchanged:
                raise ValueError('Prepared audio changed during inference; evidence rejected')
            if len(found) != 1:
                raise ValueError('Multiple exports for one input' if found else failure)
            records.append(record_from_document(found[0][1], sample, found[0][0]))
        except (ValueError, TypeError, KeyError, OSError) as exc:
            artifact = found[0][0] if len(found) == 1 else retained[0][0] if len(retained) == 1 else None
            evidence = {'asr_status': 'error', 'asr_text': '', 'asr_text_source': None}
            # An invalid delivered interval may still contain a valid ASR
            # string. Never recover from ambiguous duplicate exports/reports.
            if (unchanged and len(found) == 1
                    and found[0][1].get('media', {}).get('source', {}).get('sha256') == sample['audio_sha256']
                    and found[0][1].get('provenance', {}).get('source_unchanged') is not False):
                evidence = asr_evidence(found[0][1].get('results', {}))
            if unchanged and len(found) < 2 and evidence['asr_status'] != 'ok' and len(retained) == 1:
                try:
                    evidence = report_evidence(retained[0][0], sample)
                except (ValueError, TypeError, KeyError, OSError) as recovery:
                    evidence['asr_recovery_error'] = str(recovery)
            records.append({'id': sample['id'], 'status': 'error', 'text': '', 'final_text': '', 'units': [],
                            **evidence, 'error': str(exc), 'artifact': str(artifact) if artifact else None,
                            'artifact_sha256': digest(artifact) if artifact else None,
                            'audio_sha256': sample['audio_sha256']})
    return records


def source_metadata():
    files = sorted((ROOT / 'asr2rpp').glob('*.py')) + [Path(__file__).resolve(), ROOT / 'native/versions.json']
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in files if p.is_file()}
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return {'git_commit': commit, 'source_files_sha256': hashes,
            'python': sys.version, 'platform': platform.platform(), 'machine': platform.machine()}


def run(manifest_path, output_dir, systems=None, ffmpeg='ffmpeg', whisper_exe='', audio_exe='',
        install_models=False, timeout_seconds=3600):
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    manifest_path, output_dir = Path(manifest_path).resolve(), Path(output_dir).resolve()
    manifest, samples = load_manifest(manifest_path)
    systems = list(SYSTEMS) if systems is None else list(systems)
    if not systems or len(set(systems)) != len(systems) or any(s not in SYSTEMS for s in systems):
        raise ValueError('Select unique known benchmark systems')
    if not finite_number(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError('Timeout must be positive')
    binary = ffmpeg_binary(ffmpeg)
    output_dir.mkdir(parents=True, exist_ok=False)
    installation = None
    if install_models:
        ids = sorted({m for system in systems for m in SYSTEMS[system].values() if m})
        installation = invoke_cli(['models', 'install', *ids], output_dir / 'models-install.log', timeout_seconds)
    from asr2rpp.catalog import load_catalog, definition_provenance
    catalog, catalog_errors = load_catalog()
    source = source_metadata()
    destinations = []
    for system in systems:
        folder = output_dir / system
        folder.mkdir()
        config = dict(SYSTEMS[system], language='ja', align_language='Japanese' if SYSTEMS[system]['align'] else None,
                      device='cpu', threads=8, timing='auto', formats=['json'], preprocessing=None,
                      sample_rate=16000, ffmpeg=binary)
        arguments = system_arguments(system, samples, folder, binary, whisper_exe, audio_exe)
        models, vad = {}, None
        try:
            for task, model_id in SYSTEMS[system].items():
                if model_id:
                    model = catalog[model_id]
                    if model.sample_rate != 16000:
                        raise ValueError('Comparison models must use the common 16 kHz input rate')
                    models[task] = {'id': model.id, 'source': model.source,
                                    'definition': definition_provenance(model)}
            if SYSTEMS[system]['asr'] == 'anime-whisper':
                vad = require_existing_vad(catalog['anime-whisper'])
            print(f'Running {system}: {len(samples)} audio files', flush=True)
            invocation = invoke_cli(arguments, folder / 'cli.log', timeout_seconds)
            fallback = 'Application produced no export; see cli.log'
            if invocation['timed_out']:
                fallback = 'Application queue timed out; no completed export'
        except (ValueError, KeyError, OSError) as exc:
            invocation = {'command': [sys.executable, '-m', 'asr2rpp.cli', *arguments],
                          'returncode': None, 'error': str(exc), 'elapsed_seconds': 0}
            fallback = str(exc)
        records = collect_records(samples, folder, fallback)
        executed = next((r['provenance'] for r in records if r.get('provenance')), {})
        document = {'schema_version': 1, 'system': system, 'metadata': {
            'created_utc': utc_now(), 'config': config, 'source': source,
            'manifest': str(manifest_path), 'manifest_sha256': digest(manifest_path),
            'dataset_provenance': manifest.get('provenance', {}),
            'models': models, 'executed_models': executed.get('models', {}),
            'runtimes': executed.get('runtimes', {}), 'vad': vad,
            'catalog_errors': catalog_errors, 'installation': installation, 'invocation': invocation,
            'text_evaluation': 'Final exported transcript assembled from fine units using application text joining',
            'asr_text_evaluation': 'Native full ASR text preferred; pre-alignment normalized snapshot fallback. Explicit per-record origin; retained even if timed export failed.',
            'reference_sent_to_inference': False,
            'counts': dict(Counter(r['status'] for r in records)),
            'asr_counts': dict(Counter(r['asr_status'] for r in records)),
        }, 'records': records}
        destination = folder / 'predictions.json'
        write_json(destination, document)
        destinations.append(destination)
        print(f'{system}: {document["metadata"]["counts"]}; {destination}', flush=True)
    return destinations


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare', help='Prepare the fixed 40-clip natural Japanese corpus')
    prep.add_argument('--parquet', type=Path, required=True)
    prep.add_argument('--output-dir', type=Path, required=True)
    prep.add_argument('--ffmpeg', default='ffmpeg')
    prep.add_argument('--seed', type=int, default=SEED)
    execute = sub.add_parser('run', help='Run real ASR2RPP queues; keep every failed input in predictions')
    execute.add_argument('--manifest', type=Path, required=True)
    execute.add_argument('--output-dir', type=Path, required=True)
    execute.add_argument('--system', choices=tuple(SYSTEMS), action='append')
    execute.add_argument('--ffmpeg', default='ffmpeg')
    execute.add_argument('--whisper-exe', default='')
    execute.add_argument('--audio-exe', default='')
    execute.add_argument('--install-models', action='store_true', help='Explicitly allow model acquisition through the application CLI')
    execute.add_argument('--timeout-seconds', type=float, default=3600)
    args = parser.parse_args(argv)
    try:
        if args.command == 'prepare':
            print(prepare(args.parquet, args.output_dir, args.ffmpeg, args.seed))
            return 0
        paths = run(args.manifest, args.output_dir, args.system, args.ffmpeg, args.whisper_exe,
                    args.audio_exe, args.install_models, args.timeout_seconds)
        return 1 if any(any(r['status'] == 'error' for r in read_json(p)['records']) for p in paths) else 0
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
