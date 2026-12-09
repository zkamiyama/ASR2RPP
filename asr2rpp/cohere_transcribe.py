"""Cohere Transcribe 2 native text, alignment diagnostics and sample-clock times.

The CLI's words file alone is insufficient: partial alignment is reported only
in the batch manifest. Retain both before accepting any timed output.
"""
from pathlib import Path
import json
import unicodedata

from .domain import Result, Unit


ALIGNMENT_SCHEMA = 'cohere_asr2.alignment.v1'


def _lexical(text):
    # The alignment tokenizer normalizes text and omits punctuation-only pieces.
    # Keep combining marks so a lost voiced mark is not accepted as full coverage.
    normalized = unicodedata.normalize('NFKC', text).casefold()
    return ''.join(c for c in normalized if unicodedata.category(c)[0] in 'LMN')


def _token_timing(language):
    # Auto detection is per native chunk, but the CLI manifest does not expose
    # that language. Do not guess lexical-word granularity from text characters.
    return language in ('', 'auto', 'ja', 'zh')


def _restore_display(text, units):
    """Attach omitted punctuation to existing spans without inventing timing.

    Only exact, ordered source-text matches qualify. If the native normalizer
    changed spelling, keep its pieces and preserve the original in Result.text.
    """
    starts, cursor = [], 0
    for unit in units:
        piece = unit.text.strip()
        if not piece:
            return False
        start = text.find(piece, cursor)
        if start < 0 or _lexical(text[cursor:start]):
            return False
        starts.append(start)
        cursor = start + len(piece)
    if _lexical(text[cursor:]):
        return False
    for index, unit in enumerate(units):
        begin = starts[index] if index else 0
        end = starts[index + 1] if index + 1 < len(starts) else len(text)
        unit.text = text[begin:end]
        unit.joins_previous = True
    return True


def parse_result(raw, sample_rate, *, task='asr', text_only=False):
    """Require complete native evidence; never synthesize missing boundaries."""
    if not isinstance(raw, dict) or not isinstance(raw.get('text'), str):
        raise ValueError('Cohere Transcribe 2 needs the full transcript and batch manifest')
    text = raw['text']
    custom = raw.get('custom_schema_output')
    if custom is not None:
        if not isinstance(custom, dict) or custom.get('schema') != ALIGNMENT_SCHEMA:
            raise ValueError('Unrecognized Cohere alignment diagnostic schema; raw retained')
        diagnostics = custom.get('data')
        if (not isinstance(diagnostics, dict)
                or not isinstance(diagnostics.get('alignment_error'), str)
                or not isinstance(diagnostics.get('unaligned_words'), list)):
            raise ValueError('Malformed Cohere alignment diagnostics; raw retained')
        if diagnostics['alignment_error'] or diagnostics['unaligned_words']:
            raise ValueError('Cohere alignment is not complete or boundary refinement failed: '
                             + diagnostics['alignment_error']
                             + '; full transcript and native evidence retained, timed export refused')
    if text_only:
        return Result([], raw, text)
    if type(sample_rate) is not int or sample_rate <= 0:
        raise ValueError('Cohere sample timestamps require a positive integer sample rate')
    words = raw.get('word_timestamps')
    if not isinstance(words, list):
        raise ValueError('Cohere word timestamps must be a list')
    language = raw.get('language', 'auto')
    token_timing = _token_timing(language)
    units = []
    for row in words:
        if not isinstance(row, dict) or not isinstance(row.get('word'), str):
            raise ValueError('Malformed Cohere timestamp entry')
        start, end = row.get('start_sample'), row.get('end_sample')
        if type(start) is not int or type(end) is not int or not 0 <= start < end:
            raise ValueError('Invalid Cohere sample interval; raw retained')
        piece = row['word'].replace('\u2581', ' ')
        units.append(Unit(start / sample_rate, end / sample_rate,
            piece if token_timing else piece.strip(),
            granularity='token' if token_timing else 'word',
            method='forced_alignment' if task == 'align' else 'native_interval',
            joins_previous=token_timing))
    if _lexical(text) != _lexical(''.join(u.text for u in units)):
        raise ValueError('Cohere timestamp coverage differs from the full transcript; '
                         'raw retained, timed export refused')
    warnings = []
    if language in ('', 'auto'):
        warnings.append('Cohere detected languages are absent from the native manifest; '
                        'automatic-language intervals are conservatively labelled tokens.')
    elif token_timing:
        warnings.append('Cohere Japanese/Chinese timestamps are tokenizer-piece intervals, '
                        'not lexical word boundaries.')
    if not _restore_display(text, units):
        warnings.append('Native normalized pieces retained; the full original transcript is in raw.text.')
    return Result(units, raw, text, warnings)


def validate_duration(result, duration):
    if any(u.start >= duration or u.end > duration + 1e-9 for u in result.units):
        raise ValueError('Cohere timestamps exceed the request duration; raw retained, timed export refused')
    return result


def infer_many(model, weights, requests, work, options, cancel, progress, max_bytes):
    """Capture text, words and diagnostics in one offline native session."""
    from .adapters import (executable, run_process, split_engine_parameters,
                           validate_model_parameter_constraints, audio_session_args)
    from .alignment import chunks_by_size
    from .catalog import checkpoint
    from .media import wave_info
    from .native_batches import _save, _retain_custom_files
    from .native_profile import profile, request_fields
    from .nemotron_transcribe import read_manifest
    from .providers import Batch
    from .text_requests import checked_text

    contract = profile(model)
    if contract.mode != 'offline':
        raise ValueError('ASR2RPP Cohere Transcribe 2 requires offline execution')
    params, session = split_engine_parameters(model, options.get('parameters', {}))
    validate_model_parameter_constraints(model, params, session)
    text_only = options.get('_text_only', False)
    if 'return_timestamps' in params and params['return_timestamps'] is not (not text_only):
        raise ValueError('Cohere return_timestamps conflicts with the selected timing mode')
    params['return_timestamps'] = not text_only
    if text_only and model.task != 'asr':
        raise ValueError('Cohere text-only execution requires the ASR task')
    binary = executable(model.runtime, options.get('device', 'cpu'), options.get('executable', ''))
    base = [str(binary), '--task', model.task, '--family', model.family, '--model', str(weights),
            '--backend', 'best' if options.get('device') == 'auto' else options.get('device', 'cpu'),
            '--threads', str(options.get('threads', 4)), '--mode', 'offline']
    base += audio_session_args(model, session)
    batch, work = Batch(), Path(work)
    seen = set()
    for req in requests:
        if not req.id.isascii() or not req.id.replace('_', '').isalnum() or req.id in seen:
            raise ValueError('Cohere request IDs must be unique ASCII identifiers')
        seen.add(req.id)
    number = 0
    for group in chunks_by_size(requests, lambda r: r.audio, max_bytes):
        for offset in range(0, len(group), contract.max_batch_items):
            checkpoint(cancel)
            chunk = group[offset:offset + contract.max_batch_items]
            folder = work / f'chunk-{number}'
            folder.mkdir(parents=True, exist_ok=True)
            number += 1
            manifest, sequence = folder / 'manifest.json', folder / 'requests.json'
            try:
                for req in chunk:
                    info = wave_info(req.audio)
                    if info.sample_rate != model.sample_rate:
                        raise ValueError('Cohere input sample rate does not match the model definition')
                    if contract.max_audio_seconds and info.duration > contract.max_audio_seconds:
                        raise ValueError('Cohere request exceeds the declared duration limit')
                sequence.write_text(json.dumps({'requests': [dict(id=r.id,
                    audio=str(r.audio.resolve()), options=params,
                    **request_fields(model, options, r.text)) for r in chunk]},
                    ensure_ascii=False, allow_nan=False), encoding='utf-8')
                args = base + ['--request-sequence', str(sequence), '--batch-manifest-out', str(manifest),
                               '--text-out', str(folder / 'text.txt')]
                if not text_only:
                    args += ['--words-out', str(folder / 'words.json')]
                run_process(args, cancel, progress, folder / 'engine.log')
                _retain_custom_files(folder, chunk, work)
                records = read_manifest(manifest, {r.id for r in chunk})
            except Exception as exc:
                _retain_custom_files(folder, chunk, work)
                _save(batch, chunk, work, folder / 'engine.log')
                checkpoint(cancel)
                batch.errors.update({r.id: exc for r in chunk})
                continue
            for req in chunk:
                try:
                    if req.id not in records:
                        raise ValueError('Missing Cohere batch result for ' + req.id)
                    raw = dict(records[req.id], text=checked_text(folder / f'text_{req.id}.txt'),
                               language=request_fields(model, options).get('language', 'auto'))
                    path = folder / f'words_{req.id}.json'
                    # The native sink omits an empty word vector. Coverage below
                    # distinguishes true silence from a lost timed transcript.
                    raw['word_timestamps'] = (json.loads(path.read_text(encoding='utf-8-sig'))
                                              if path.is_file() else [])
                    target = work / req.id
                    target.mkdir(parents=True, exist_ok=True)
                    (target / 'raw.json').write_text(json.dumps(raw, ensure_ascii=False,
                        allow_nan=False), encoding='utf-8')
                    result = parse_result(raw, model.sample_rate, task=model.task, text_only=text_only)
                    batch.results[req.id] = validate_duration(result, float(wave_info(req.audio).duration))
                except (ValueError, TypeError, OSError, KeyError) as exc:
                    batch.errors[req.id] = exc
            _save(batch, chunk, work, folder / 'engine.log')
    return batch
