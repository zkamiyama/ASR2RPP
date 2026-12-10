"""speech.cpp CLI recognition with native token intervals and retained evidence.

Cohere display tokens may contain multiple characters. Preserve each native
interval as returned; do not synthesize character boundaries in Python.
"""
from pathlib import Path
import json
import math
import shutil
import subprocess

from .adapters import (executable, run_process, split_engine_parameters,
                       validate_model_parameter_constraints)
from .catalog import checkpoint
from .domain import Result, Unit
from .media import wave_info
from .native_profile import profile
from .providers import Batch, _save
from .runtime_registry import speech_device


MAX_RESULT_BYTES = 16 * 1024**2
MAX_COMMAND_CHARS = 24000
TIMING_WARNING = (
    'speech.cpp Cohere intervals are native alignment-token spans. A token with '
    'multiple characters provides no independent boundary for each character; '
    'these are not guaranteed character-level timestamps.'
)


def _text(value, label):
    if not isinstance(value, str) or '\x00' in value or '\ufffd' in value:
        raise ValueError('Invalid speech.cpp ' + label + '; native output retained')
    try:
        value.encode('utf-8', errors='strict')
    except UnicodeError as exc:
        raise ValueError('Invalid UTF-8 in speech.cpp ' + label) from exc
    return value


class RetryableSpeechError(ValueError):
    """A valid native record reports a model limit or unavailable native times."""


def parse_result(raw, *, text_only=False, duration=None):
    """Preserve native seconds and display tokens without interpolating characters."""
    if not isinstance(raw, dict):
        raise ValueError('speech.cpp result must be a JSON object')
    text = _text(raw.get('text'), 'transcript')
    if raw.get('stop') != 'complete':
        error_type = RetryableSpeechError if raw.get('stop') == 'model_limit' else ValueError
        raise error_type('speech.cpp recognition is incomplete: '
                         + str(raw.get('stop', 'missing stop reason')) + '; native output retained')
    if text_only:
        return Result([], raw, text)
    if 'untimed' in raw:
        reason = _text(raw['untimed'], 'untimed reason')
        raise RetryableSpeechError('speech.cpp could not time the transcript: ' + reason + '; native output retained')
    tokens = raw.get('tokens')
    if not isinstance(tokens, list):
        raise ValueError('speech.cpp timed result needs a tokens list')
    units = []
    for token in tokens:
        if not isinstance(token, dict):
            raise ValueError('Invalid speech.cpp token entry')
        piece = _text(token.get('text'), 'token text')
        start, end = token.get('start'), token.get('end')
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in (start, end)):
            raise ValueError('Invalid speech.cpp timestamp')
        if not piece or not 0 <= start < end:
            raise ValueError('Invalid speech.cpp token interval')
        if units and start < units[-1].start:
            raise ValueError('speech.cpp token times are out of order')
        if duration is not None and (start >= duration or end > duration + 1e-9):
            raise ValueError('speech.cpp token interval exceeds the audio duration; native output retained')
        units.append(Unit(start, end, piece, granularity='token',
                          method='native_interval', joins_previous=True))
    if ''.join(unit.text for unit in units) != text:
        raise ValueError('speech.cpp token text does not cover the full transcript; native output retained')
    return Result(units, raw, text, [TIMING_WARNING] if units else [])


def validate_model_info(info, model, language, transcript_mode):
    """Check the actual GGUF contract before loading its tensors for recognition."""
    if not isinstance(info, dict) or info.get('architecture') != model.family or info.get('task') != 'recognition':
        raise ValueError('speech.cpp model architecture/task does not match the ASR definition')
    if type(info.get('layout')) is not int or info['layout'] not in (1, 2):
        raise ValueError('Unsupported speech.cpp Cohere model layout')
    if type(info.get('sample_rate')) is not int or info['sample_rate'] != model.sample_rate:
        raise ValueError('speech.cpp model sample rate does not match the ASR definition')
    entries = info.get('options')
    if not isinstance(entries, list) or any(not isinstance(row, dict) for row in entries):
        raise ValueError('speech.cpp model options must be a list')
    table = {row.get('name'): row for row in entries if isinstance(row.get('name'), str)}
    if len(table) != len(entries):
        raise ValueError('Duplicate or malformed speech.cpp model options')
    for name, kind in {'language': 'string', 'timestamps': 'bool', 'transcript_mode': 'string'}.items():
        if table.get(name, {}).get('type') != kind:
            raise ValueError('speech.cpp model does not support the required option: ' + name)
    choices = table['transcript_mode'].get('choices')
    if not isinstance(choices, list) or transcript_mode not in choices:
        raise ValueError('speech.cpp model does not support transcript_mode=' + transcript_mode)
    languages = table['language'].get('choices')
    if not isinstance(languages, list) or any(not isinstance(value, str) for value in languages):
        raise ValueError('speech.cpp model has invalid language choices')
    if language.lower() != 'auto' and language.lower().split('-')[0] not in languages:
        raise ValueError('speech.cpp model does not support language=' + language)


def _parameters(model, options):
    params, session = split_engine_parameters(model, options.get('parameters', {}))
    validate_model_parameter_constraints(model, params, session)
    if session:
        raise ValueError('speech.cpp does not accept audio.cpp session options')
    # VAD belongs to the host timing policy and is never a speech decoder flag.
    params = {key: value for key, value in params.items() if key != 'vad' and not key.startswith('vad_')}
    unknown = set(params) - {'transcript_mode', 'timestamps'}
    if unknown:
        raise ValueError('Unsupported speech.cpp request parameters: ' + ', '.join(sorted(unknown)))
    text_only = options.get('_text_only', False)
    if type(text_only) is not bool:
        raise ValueError('speech.cpp text-only mode must be boolean')
    if 'timestamps' in params and (type(params['timestamps']) is not bool or params['timestamps'] is not (not text_only)):
        raise ValueError('speech.cpp timestamps conflicts with the selected timing mode')
    mode = params.get('transcript_mode', 'verbatim')
    if mode not in ('verbatim', 'clean'):
        raise ValueError('speech.cpp transcript_mode must be verbatim or clean')
    language = _text(options.get('language') or model.defaults.get('language', 'ja'), 'language')
    threads = options.get('threads', 4)
    if type(threads) is not int or not 1 <= threads <= 128:
        raise ValueError('Threads must be an integer in 1..128')
    return text_only, language, mode, threads


def _chunks(requests, base, maximum, max_bytes):
    """Bound buffered audio and command length; duplicate paths get separate runs."""
    from .alignment import chunks_by_size
    for budget_group in chunks_by_size(requests, lambda r: Path(r.audio), max_bytes):
        chunk, paths = [], set()
        for request in budget_group:
            path = str(Path(request.audio).resolve())
            command = base + [str(Path(r.audio).resolve()) for r in chunk] + [path]
            if chunk and (len(chunk) >= maximum or path in paths
                          or len(subprocess.list2cmdline(command)) > MAX_COMMAND_CHARS):
                yield chunk
                chunk, paths = [], set()
            if len(subprocess.list2cmdline(base + [path])) > MAX_COMMAND_CHARS:
                raise ValueError('speech.cpp command/path exceeds the supported command length')
            chunk.append(request)
            paths.add(path)
        if chunk:
            yield chunk


def read_results(path, requests, *, process_error=None):
    """Bind complete JSON lines to exact requested paths, never to their order."""
    expected = {str(Path(r.audio).resolve()): r.id for r in requests}
    if len(expected) != len(requests):
        raise ValueError('Duplicate speech.cpp paths within one native batch')
    records = {}
    if not path.is_file():
        return records
    with path.open('rb') as handle:
        while line := handle.readline(MAX_RESULT_BYTES + 1):
            if len(line) > MAX_RESULT_BYTES:
                raise ValueError('Oversized speech.cpp result')
            try:
                row = json.loads(line)
            except (ValueError, UnicodeError) as exc:
                # A stopped process may leave only its last line unfinished.
                if process_error is not None and not line.endswith(b'\n'):
                    break
                raise ValueError('Invalid speech.cpp JSON output; native bytes retained') from exc
            if not isinstance(row, dict) or not isinstance(row.get('file'), str):
                raise ValueError('speech.cpp result is missing its input file')
            key = expected.get(row['file'])
            if key is None or key in records:
                raise ValueError('Unexpected or duplicate speech.cpp result file')
            records[key] = (row, line)
    return records


def _retain_context(requests, work, metadata, log=None, failed_output=None):
    for request in requests:
        target = work / request.id
        target.mkdir(parents=True, exist_ok=True)
        for source in (metadata, log, failed_output):
            if source is not None and source.is_file():
                shutil.copy2(source, target / source.name)


def _infer_many_once(model, weights, requests, work, options, cancel, progress, max_bytes):
    """Run one pinned model session per bounded CLI batch and recover completed files."""
    requests = list(requests)
    batch = Batch()
    if not requests:
        return batch
    if model.runtime != 'speech_cpp' or model.family != 'cohere-transcribe' or model.task != 'asr':
        raise ValueError('speech.cpp ASR currently supports the cohere-transcribe family only')
    contract = profile(model)
    if contract.mode != 'offline':
        raise ValueError('speech.cpp ASR requires offline execution')
    if type(max_bytes) is not int or max_bytes <= 0:
        raise ValueError('Batch byte budget must be a positive integer')
    seen = set()
    for request in requests:
        key = request.id
        if not isinstance(key, str) or not key.isascii() or not key.replace('_', '').isalnum() or key in seen:
            raise ValueError('speech.cpp request IDs must be unique ASCII identifiers')
        if request.text:
            raise ValueError('speech.cpp ASR cannot align a supplied transcript; select an alignment model')
        seen.add(key)
    text_only, language, mode, threads = _parameters(model, options)
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    checkpoint(cancel)
    binary = executable(model.runtime, options.get('device', 'cpu'), options.get('executable', ''))
    device = speech_device(binary, options.get('device', 'cpu'), cancel)
    metadata, metadata_log = work / 'model-info.json', work / 'model-info.log'
    metadata.unlink(missing_ok=True)
    try:
        run_process([str(binary), 'info', str(Path(weights).resolve()), '--json'],
                    cancel, progress, metadata_log, timeout=60, stdout_path=metadata)
        info = json.loads(metadata.read_text(encoding='utf-8'))
        validate_model_info(info, model, language, mode)
    except Exception as exc:
        _retain_context(requests, work, metadata, metadata_log)
        checkpoint(cancel)
        batch.errors.update({r.id: exc for r in requests})
        return batch
    _retain_context(requests, work, metadata, metadata_log)
    base = [str(binary), 'asr', str(Path(weights).resolve()), '--format', 'json',
            '--device', device, '--threads', str(threads), '--language', language,
            '--transcript-mode', mode, '--timestamps=false' if text_only else '--timestamps']
    valid, durations = [], {}
    for request in requests:
        checkpoint(cancel)
        target = work / request.id
        payload = dict(id=request.id, audio=str(Path(request.audio).resolve()), text_only=text_only,
                       language=language, transcript_mode=mode, device=device, threads=threads)
        (target / 'request.json').write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False), encoding='utf-8')
        try:
            audio = wave_info(request.audio)
            if audio.sample_rate != model.sample_rate:
                raise ValueError('speech.cpp input sample rate does not match the model definition')
            if audio.duration <= 0 or (contract.max_audio_seconds and audio.duration > contract.max_audio_seconds):
                raise ValueError('speech.cpp input duration is outside the model definition')
            durations[request.id] = audio.duration
            valid.append(request)
        except Exception as exc:
            checkpoint(cancel)
            batch.errors[request.id] = exc
    for number, chunk in enumerate(_chunks(valid, base, contract.max_batch_items, max_bytes)):
        checkpoint(cancel)
        folder = work / f'chunk-{number}'
        folder.mkdir(parents=True, exist_ok=True)
        output, log = folder / 'native.stdout.jsonl', folder / 'engine.log'
        output.unlink(missing_ok=True)
        error = None
        try:
            run_process(base + [str(Path(r.audio).resolve()) for r in chunk],
                        cancel, progress, log, stdout_path=output)
        except Exception as exc:
            error = exc
        finally:
            # Queue cleanup keeps per-request folders even when cancellation
            # aborts parsing, so preserve any stdout before the checkpoint.
            _retain_context(chunk, work, metadata, log, output if error is not None else None)
        checkpoint(cancel)
        try:
            records = read_results(output, chunk, process_error=error)
        except (ValueError, OSError) as exc:
            _retain_context(chunk, work, metadata, log, output)
            batch.errors.update({r.id: exc for r in chunk})
            continue
        for request in chunk:
            checkpoint(cancel)
            if request.id not in records:
                batch.errors[request.id] = ValueError(f'Missing speech.cpp result for {request.id}: {error or "no complete JSON line"}')
                _retain_context([request], work, metadata, log, output)
                continue
            raw, native_bytes = records[request.id]
            target = work / request.id
            (target / 'native.json').write_bytes(native_bytes)
            (target / 'raw.json').write_bytes(native_bytes)
            try:
                batch.results[request.id] = parse_result(raw, text_only=text_only, duration=durations[request.id])
            except (ValueError, TypeError) as exc:
                batch.errors[request.id] = exc
        _save(batch, chunk, work)
    return batch

def infer_many(model, weights, requests, work, options, cancel, progress, max_bytes):
    """Keep successful native requests unchanged; recover only explicit model/timing failures."""
    requests = list(requests)
    batch = _infer_many_once(model, weights, requests, work, options, cancel, progress, max_bytes)
    from .speech_recovery import recover_request, MIN_SPLIT_SECONDS
    for request in requests:
        error = batch.errors.get(request.id)
        if not isinstance(error, RetryableSpeechError):
            continue
        checkpoint(cancel)
        try:
            duration = wave_info(request.audio).duration
            if duration < MIN_SPLIT_SECONDS:
                continue
            result = recover_request(
                model, weights, request, Path(work) / request.id / 'recovery',
                options, cancel, progress, max_bytes, error, _infer_many_once)
        except Exception as exc:
            checkpoint(cancel)
            batch.errors[request.id] = ValueError(f'{error}; bounded recovery failed: {exc}')
        else:
            batch.results[request.id] = result
            del batch.errors[request.id]
            # native.json remains the byte-exact original failed record.
            _save(batch, [request], work)
    return batch
