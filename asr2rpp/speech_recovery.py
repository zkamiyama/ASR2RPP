"""Recover Cohere model-limit/CTC failures without inventing times or dropping audio."""
from dataclasses import replace
from pathlib import Path
import json
import tempfile
import unicodedata

from .catalog import checkpoint
from .domain import Result
from .media import slice_pcm, wave_info
from .providers import Request
from .vad import bounded_windows

MAX_WINDOW_SECONDS = 20.0
MIN_SPLIT_SECONDS = 4.0  # Never recursively split an already short failed request.


def _write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2),
                    encoding='utf-8')


def _split(audio, left, right, rate, cancel):
    """Return contiguous, non-overlapping sample ranges at low-energy cuts."""
    maximum = min(MAX_WINDOW_SECONDS, (right - left) / (2 * rate))
    windows, _ = bounded_windows([(left / rate, right / rate)], audio, maximum, 0, cancel)
    ranges = [(round(w.start * rate), round(w.end * rate)) for w in windows]
    # A low-energy cut near the beginning of the search range can leave a
    # very short tail. Prefer balanced sample-exact cuts in that case.
    if any(b - a < 2 * rate for a, b in ranges):
        size = right - left
        cap = min(round(MAX_WINDOW_SECONDS * rate), (size + 1) // 2)
        count = (size + cap - 1) // cap
        ranges = [(left + size * i // count, left + size * (i + 1) // count)
                  for i in range(count)]
    if (len(ranges) < 2 or ranges[0][0] != left or ranges[-1][1] != right or
            any(a >= b for a, b in ranges) or
            any(a[1] != b[0] for a, b in zip(ranges, ranges[1:])) or
            any(b - a >= right - left for a, b in ranges)):
        raise ValueError('Recovery split did not partition the original PCM')
    return ranges


def _join_without_spaces(language, results):
    language = language.lower().split('-')[0]
    if language in ('ja', 'zh'):
        return True
    if language != 'auto':
        return False
    letters = [c for r in results for c in r.text if c.isalpha()]
    cjk = sum(unicodedata.name(c, '').startswith(
        ('CJK ', 'HIRAGANA ', 'KATAKANA ')) for c in letters)
    return cjk * 2 > len(letters)


def recover_request(model, weights, request, work, options, cancel, progress,
                    max_bytes, original_error, infer_once):
    """Retry a failed file in bounded windows, then only retry failing windows.

    Every sample belongs to exactly one window. Token times remain native to
    that window, with only the source offset added. All attempts are retained.
    A terminal failed window aborts the entire result, never a partial export.
    """
    from .speech_cpp import RetryableSpeechError

    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    info = wave_info(request.audio)
    rate = info.sample_rate
    if (rate, info.channels, info.bits, info.format_tag) != (16000, 1, 16, 1):
        raise ValueError('Recovery requires 16 kHz mono PCM16')
    if info.frames < MIN_SPLIT_SECONDS * rate:
        raise ValueError('Input is too short for bounded recovery')
    pending = _split(request.audio, 0, info.frames, rate, cancel)
    complete = {}
    attempts = []
    manifest = dict(strategy='bounded_nonoverlapping_pcm_retry', sample_rate=rate,
                    source_frames=info.frames, initial_error=str(original_error),
                    max_window_seconds=MAX_WINDOW_SECONDS,
                    min_split_seconds=MIN_SPLIT_SECONDS, attempts=attempts,
                    status='in_progress')
    record_path = work / 'recovery.json'
    _write(record_path, manifest)
    progress(f'Cohere: retrying failed recognition in {len(pending)} bounded PCM windows')
    with tempfile.TemporaryDirectory(prefix='pcm-', dir=work) as temp:
        try:
            round_no = 0
            while pending:
                checkpoint(cancel)
                folder = work / f'round-{round_no:03d}'
                folder.mkdir(exist_ok=True)
                reqs = []
                records = []
                for index, (left, right) in enumerate(pending):
                    checkpoint(cancel)
                    key = f'r{index:06d}'
                    path = Path(temp) / f'{round_no:03d}-{key}.wav'
                    length = slice_pcm(request.audio, path, left / rate, (right - left) / rate, cancel)
                    if round(length * rate) != right - left:
                        raise ValueError('Recovery PCM slice was truncated')
                    reqs.append(Request(key, path))
                    records.append(dict(id=key, start_frame=left, end_frame=right,
                                        status='pending'))
                attempts.append(dict(round=round_no, windows=records))
                _write(record_path, manifest)
                batch = infer_once(model, weights, reqs, folder, options,
                                   cancel, progress, max_bytes)
                next_pending = []
                failures = []
                for rec in records:
                    checkpoint(cancel)
                    key = rec['id']
                    left, right = rec['start_frame'], rec['end_frame']
                    if key in batch.errors or key not in batch.results:
                        error = batch.errors.get(key, ValueError('Missing native result'))
                        rec.update(status='failed', error=str(error))
                        if (isinstance(error, RetryableSpeechError) and
                                right - left >= MIN_SPLIT_SECONDS * rate):
                            next_pending.extend(_split(request.audio, left, right, rate, cancel))
                            rec['status'] = 'split_again'
                        else:
                            failures.append(f'{left / rate:.3f}-{right / rate:.3f}s: {error}')
                    else:
                        rec['status'] = 'complete'
                        complete[left, right] = (batch.results[key], round_no, key)
                _write(record_path, manifest)
                if failures:
                    raise ValueError('; '.join(failures[:3]))
                pending = next_pending
                if pending:
                    progress(f'Cohere: subdividing {len(pending)} retry windows')
                round_no += 1

            ordered = sorted(complete.items())
            if (not ordered or ordered[0][0][0] != 0 or
                    ordered[-1][0][1] != info.frames or
                    any(a[0][1] != b[0][0] for a, b in zip(ordered, ordered[1:]))):
                raise ValueError('Recovered windows do not cover the whole recording')
            language = options.get('language') or model.defaults.get('language', 'ja')
            compact = _join_without_spaces(language, [value[0] for _, value in ordered])
            units, text, warnings, windows = [], '', [], []
            for (left, right), (result, number, key) in ordered:
                checkpoint(cancel)
                sep = (' ' if not compact and text and result.text and
                       not text[-1].isspace() and not result.text[0].isspace() else '')
                for index, unit in enumerate(result.units):
                    units.append(replace(unit, start=unit.start + left / rate,
                                         end=unit.end + left / rate,
                                         joins_previous=False if index == 0 and sep
                                         else unit.joins_previous))
                text += sep + result.text
                warnings.extend(result.warnings or [])
                windows.append(dict(start_frame=left, end_frame=right,
                                    round=number, id=key, separator=sep, native=result.raw))
            manifest['status'] = 'complete'
            _write(record_path, manifest)
            warnings.append('Cohere model-limit/timing recovery used independent PCM windows; '
                            'native times were offset to the original timeline. '
                            'Recognition at split boundaries may differ.')
            raw = dict(kind='speech_cpp_bounded_recovery', stop='complete', text=text,
                       sample_rate=rate, source_frames=info.frames, windows=windows)
            return Result(units, raw, text, list(dict.fromkeys(warnings)))
        except Exception:
            manifest['status'] = 'failed'
            _write(record_path, manifest)
            raise
