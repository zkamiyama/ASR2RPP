"""Reproducible character and timing scores for paired ASR predictions.

No audio, model, tokenizer, or third-party package is needed. Missing and failed
predictions remain in every applicable corpus denominator. Timing eligibility
is selected by a deterministic text alignment, never by the closest timestamp.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import math
import random
import unicodedata
from typing import Any, Mapping, Sequence


THRESHOLDS_MS = (50, 100, 200)
DEFAULT_SEED = 20261210
FINE_GRANULARITIES = frozenset({'word', 'token'})


def normalize_text(text: str) -> str:
    """NFKC, casefold, then remove whitespace and Unicode P* punctuation.

    Symbols, kana, kanji, and spelling differences are retained. This is a
    code-point CER, not a tokenizer-based, phonetic, or grapheme-cluster score.
    """
    return ''.join(char for char in unicodedata.normalize('NFKC', text).casefold()
                   if not char.isspace() and not unicodedata.category(char).startswith('P'))


@dataclass(frozen=True)
class EditAlignment:
    substitutions: int
    deletions: int
    insertions: int
    # Only exact equal-character matches have a hypothesis index.
    reference_to_hypothesis: tuple[int | None, ...]

    def counts(self, reference: str, hypothesis: str) -> dict[str, Any]:
        errors = self.substitutions + self.deletions + self.insertions
        return {'reference_characters': len(reference), 'hypothesis_characters': len(hypothesis),
                'substitutions': self.substitutions, 'deletions': self.deletions,
                'insertions': self.insertions, 'errors': errors,
                'cer': errors / len(reference) if reference else None,
                'exact_match': reference == hypothesis}


def align_characters(reference: str, hypothesis: str) -> EditAlignment:
    """Unit-cost Levenshtein alignment, with ties diagonal > deletion > insertion.

    Backtracking starts at the string ends. A diagonal is an exact match when
    the characters agree and a substitution otherwise. The byte traceback
    matrix needs O(len(reference) * len(hypothesis)) memory; costs use two rows.
    """
    width = len(hypothesis) + 1
    trace = [bytearray(width) for _ in range(len(reference) + 1)]
    trace[0][1:] = bytes([2]) * len(hypothesis)
    previous = list(range(width))
    for i, ref_char in enumerate(reference, 1):
        current = [i] + [0] * len(hypothesis)
        trace[i][0] = 1
        for j, hyp_char in enumerate(hypothesis, 1):
            diagonal = previous[j - 1] + (ref_char != hyp_char)
            deletion, insertion = previous[j] + 1, current[j - 1] + 1
            if diagonal <= deletion and diagonal <= insertion:
                current[j], trace[i][j] = diagonal, 0
            elif deletion <= insertion:
                current[j], trace[i][j] = deletion, 1
            else:
                current[j], trace[i][j] = insertion, 2
        previous = current
    matches: list[int | None] = [None] * len(reference)
    substitutions = deletions = insertions = 0
    i, j = len(reference), len(hypothesis)
    while i or j:
        action = trace[i][j]
        if action == 0:
            i, j = i - 1, j - 1
            if reference[i] == hypothesis[j]:
                matches[i] = j
            else:
                substitutions += 1
        elif action == 1:
            i -= 1
            deletions += 1
        else:
            j -= 1
            insertions += 1
    return EditAlignment(substitutions, deletions, insertions, tuple(matches))


def _object(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f'{label} must be an object')
    return value


def _string(value: Any, label: str, *, nonempty: bool = False) -> str:
    if not isinstance(value, str) or (nonempty and not value.strip()):
        raise ValueError(f'{label} must be a {"nonempty " if nonempty else ""}string')
    return value


def _time(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{label} must be a finite nonnegative number of seconds')
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f'{label} must be finite') from exc
    if not math.isfinite(result) or result < 0:
        raise ValueError(f'{label} must be a finite nonnegative number of seconds')
    return result


def _interval(value: Mapping[str, Any], label: str) -> None:
    start, end = _time(value.get('start'), f'{label}.start'), _time(value.get('end'), f'{label}.end')
    if end < start:
        raise ValueError(f'{label} has a reversed time interval')


def _version(document: Mapping[str, Any], label: str) -> None:
    if type(document.get('schema_version')) is not int or document['schema_version'] != 1:
        raise ValueError(f'{label}.schema_version must be 1')


def validate_manifest(manifest: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    manifest = _object(manifest, 'manifest')
    _version(manifest, 'manifest')
    samples = manifest.get('samples')
    if not isinstance(samples, list) or not samples:
        raise ValueError('manifest.samples must be a nonempty array')
    seen: set[str] = set()
    for index, value in enumerate(samples):
        label = f'manifest.samples[{index}]'
        sample = _object(value, label)
        sample_id = _string(sample.get('id'), f'{label}.id', nonempty=True)
        if sample_id in seen:
            raise ValueError(f'duplicate manifest id: {sample_id}')
        seen.add(sample_id)
        for field in ('audio', 'speaker'):
            _string(sample.get(field), f'{label}.{field}', nonempty=True)
        context_id = sample.get('context_id')
        if type(context_id) is not int and not (isinstance(context_id, str) and context_id.strip()):
            raise ValueError(f'{label}.context_id must be a nonempty string or integer (not bool)')
        reference = normalize_text(_string(sample.get('reference_text'), f'{label}.reference_text'))
        target = _object(sample.get('target'), f'{label}.target')
        target_text = normalize_text(_string(target.get('text'), f'{label}.target.text'))
        if not reference or not target_text:
            raise ValueError(f'{label} reference and target must be nonempty after normalization')
        first = reference.find(target_text)
        if first < 0:
            raise ValueError(f'{label} target is absent after normalization')
        if reference.find(target_text, first + 1) >= 0:
            raise ValueError(f'{label} target is ambiguous (repeated after normalization)')
        _interval(target, f'{label}.target')
        if sample.get('utterance_onset') is not None:
            _time(sample['utterance_onset'], f'{label}.utterance_onset')
            if first != 0:
                raise ValueError(f'{label}.utterance_onset requires target at text beginning')
    return samples


def validate_predictions(predictions: Mapping[str, Any],
                         sample_ids: set[str]) -> dict[str, Mapping[str, Any]]:
    predictions = _object(predictions, 'predictions')
    _version(predictions, 'predictions')
    _string(predictions.get('system'), 'predictions.system', nonempty=True)
    _object(predictions.get('metadata', {}), 'predictions.metadata')
    records = predictions.get('records')
    if not isinstance(records, list):
        raise ValueError('predictions.records must be an array')
    result: dict[str, Mapping[str, Any]] = {}
    for index, value in enumerate(records):
        label = f'predictions.records[{index}]'
        record = _object(value, label)
        sample_id = _string(record.get('id'), f'{label}.id', nonempty=True)
        if sample_id in result:
            raise ValueError(f'duplicate prediction id: {sample_id}')
        if sample_id not in sample_ids:
            raise ValueError(f'unknown prediction id: {sample_id}')
        if record.get('status') not in ('ok', 'error'):
            raise ValueError(f'{label}.status must be ok or error')
        _string(record.get('text', '' if record['status'] == 'error' else None), f'{label}.text')
        if 'asr_status' in record:
            if record['asr_status'] not in ('ok', 'error', 'missing'):
                raise ValueError(f'{label}.asr_status must be ok, error, or missing')
            if record['asr_status'] == 'ok':
                _string(record.get('asr_text'), f'{label}.asr_text')
                _string(record.get('asr_text_source'), f'{label}.asr_text_source', nonempty=True)
        if 'asr_text' in record:
            _string(record['asr_text'], f'{label}.asr_text')
        units = record.get('units', [] if record['status'] == 'error' else None)
        if not isinstance(units, list):
            raise ValueError(f'{label}.units must be an array')
        for unit_index, unit_value in enumerate(units):
            unit_label = f'{label}.units[{unit_index}]'
            unit = _object(unit_value, unit_label)
            _interval(unit, unit_label)
            _string(unit.get('text'), f'{unit_label}.text')
            _string(unit.get('granularity'), f'{unit_label}.granularity', nonempty=True)
        result[sample_id] = record
    return result


def _target_span(alignment: EditAlignment, start: int, end: int) -> tuple[int, int] | None:
    positions = alignment.reference_to_hypothesis[start:end]
    if not positions or positions[0] is None:
        return None
    first = positions[0]
    if any(position != first + offset for offset, position in enumerate(positions)):
        return None
    return first, first + len(positions)


def _score_record(sample: Mapping[str, Any], record: Mapping[str, Any] | None) -> dict[str, Any]:
    status = record['status'] if record is not None else 'missing'
    provided_text = record.get('text', '') if record is not None else ''
    hypothesis = provided_text if status == 'ok' else ''
    reference = sample['reference_text']
    ref_normalized, hyp_normalized = normalize_text(reference), normalize_text(hypothesis)
    raw_alignment = align_characters(reference, hypothesis)
    normalized_alignment = align_characters(ref_normalized, hyp_normalized)
    explicit_asr_status = record is not None and 'asr_status' in record
    asr_status = record['asr_status'] if explicit_asr_status else status
    provided_asr_text = record.get('asr_text', '') if explicit_asr_status else provided_text
    asr_hypothesis = provided_asr_text if asr_status == 'ok' else ''
    asr_normalized = normalize_text(asr_hypothesis)
    asr_source = (record.get('asr_text_source') if explicit_asr_status
                  else 'record.text (asr_status omitted)' if record is not None else None)
    target_text = normalize_text(sample['target']['text'])
    ref_start = ref_normalized.index(target_text)
    ref_end = ref_start + len(target_text)
    hyp_span = _target_span(normalized_alignment, ref_start, ref_end)
    units = record.get('units', []) if record is not None and status == 'ok' else []
    unit_spans = []
    pieces = []
    offset = 0
    for index, unit in enumerate(units):
        text = normalize_text(unit['text'])
        pieces.append(text)
        if text:
            unit_spans.append((offset, offset + len(text), index, unit))
        offset += len(text)
    units_text = ''.join(pieces)
    compatible = units_text == hyp_normalized
    target: dict[str, Any] = {
        'text': sample['target']['text'], 'normalized_text': target_text,
        'reference_start': sample['target']['start'], 'reference_end': sample['target']['end'],
        'reference_span': [ref_start, ref_end],
        'recognized': hyp_span is not None,
        'hypothesis_span': list(hyp_span) if hyp_span is not None else None,
        'fine_boundaries_available': False, 'start_boundary_available': False,
        'end_boundary_available': False, 'predicted_start': None, 'predicted_end': None,
        'start_abs_error_ms': None, 'end_abs_error_ms': None,
        'start_signed_error_ms': None, 'end_signed_error_ms': None, 'unit_indices': [],
        'unavailable_reason': None,
    }
    if status != 'ok':
        target['unavailable_reason'] = 'missing_prediction' if status == 'missing' else 'prediction_error'
    elif hyp_span is None:
        target['unavailable_reason'] = 'target_not_recognized'
    elif not unit_spans:
        target['unavailable_reason'] = 'no_nonempty_units'
    elif not compatible:
        target['unavailable_reason'] = 'incompatible_units_text'
    else:
        first, last = hyp_span
        covered = [span for span in unit_spans if span[0] < last and span[1] > first]
        target['unit_indices'] = [span[2] for span in covered]
        start_ok = bool(covered and covered[0][0] == first
                        and covered[0][3]['granularity'] in FINE_GRANULARITIES)
        end_ok = bool(covered and covered[-1][1] == last
                      and covered[-1][3]['granularity'] in FINE_GRANULARITIES)
        target['start_boundary_available'], target['end_boundary_available'] = start_ok, end_ok
        if any(span[3]['granularity'] not in FINE_GRANULARITIES for span in covered):
            target['unavailable_reason'] = 'non_word_or_token_units'
        elif not (start_ok and end_ok):
            target['unavailable_reason'] = 'target_boundary_inside_unit'
        else:
            start, end = float(covered[0][3]['start']), float(covered[-1][3]['end'])
            if end < start:
                target['unavailable_reason'] = 'reversed_target_boundaries'
            else:
                target['fine_boundaries_available'] = True
                target['predicted_start'], target['predicted_end'] = start, end
                for boundary, value in (('start', start), ('end', end)):
                    error = (value - float(sample['target'][boundary])) * 1000
                    target[f'{boundary}_signed_error_ms'] = error
                    target[f'{boundary}_abs_error_ms'] = abs(error)
    onset: dict[str, Any] = {'reference': sample.get('utterance_onset'), 'available': False,
                             'predicted': None, 'abs_error_ms': None, 'signed_error_ms': None,
                             'unit_index': None, 'granularity': None}
    if onset['reference'] is not None and status == 'ok' and unit_spans:
        unit_index, unit = unit_spans[0][2:]
        error = (float(unit['start']) - float(onset['reference'])) * 1000
        onset.update(available=True, predicted=unit['start'], abs_error_ms=abs(error),
                     signed_error_ms=error, unit_index=unit_index, granularity=unit['granularity'])
    return {
        'id': sample['id'], 'speaker': sample['speaker'], 'context_id': sample['context_id'],
        'audio': sample['audio'], 'status': status, 'reference_text': reference,
        'provided_text': provided_text, 'scored_text': hypothesis,
        'normalized_reference': ref_normalized, 'normalized_hypothesis': hyp_normalized,
        'delivered_cer': {'raw': raw_alignment.counts(reference, hypothesis),
                          'normalized': normalized_alignment.counts(ref_normalized, hyp_normalized)},
        'asr_status': asr_status, 'provided_asr_text': provided_asr_text,
        'scored_asr_text': asr_hypothesis, 'normalized_asr_hypothesis': asr_normalized,
        'asr_text_source': asr_source,
        'asr_text_supplied_without_status': record is not None and 'asr_text' in record and not explicit_asr_status,
        'asr_cer': {'raw': align_characters(reference, asr_hypothesis).counts(reference, asr_hypothesis),
                    'normalized': align_characters(ref_normalized, asr_normalized).counts(ref_normalized, asr_normalized)},
        'units_normalized_text': units_text, 'units_text_compatible': compatible,
        'incompatible_units_text': status == 'ok' and not compatible,
        'target': target, 'utterance_onset': onset,
        'error': record.get('error') if record is not None else None,
        'artifact': record.get('artifact') if record is not None else None,
    }


def _fraction(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _percentile(values: Sequence[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower, upper = math.floor(position), math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _statistics(values: Sequence[float]) -> dict[str, Any]:
    return {'count': len(values), 'mae_ms': sum(values) / len(values) if values else None,
            'p50_ms': _percentile(values, .5), 'p95_ms': _percentile(values, .95)}


def _success(values: Sequence[float], denominator: int, threshold: int) -> dict[str, Any]:
    # Numerical tolerance is one trillionth of a second, not a relaxed threshold.
    count = sum(value <= threshold + 1e-9 for value in values)
    return {'count': count, 'denominator': denominator, 'fraction': _fraction(count, denominator)}


def _text_totals(records: Sequence[Mapping[str, Any]], kind: str,
                 stream: str = 'delivered_cer') -> dict[str, Any]:
    fields = ('reference_characters', 'hypothesis_characters', 'substitutions', 'deletions', 'insertions', 'errors')
    totals = {field: sum(record[stream][kind][field] for record in records) for field in fields}
    exact = sum(record[stream][kind]['exact_match'] for record in records)
    totals.update(cer=_fraction(totals['errors'], totals['reference_characters']),
                  exact_match_count=exact, exact_match_fraction=_fraction(exact, len(records)))
    return totals


def _timing_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    fine = [record for record in records if record['target']['fine_boundaries_available']]
    starts = [record['target']['start_abs_error_ms'] for record in fine]
    ends = [record['target']['end_abs_error_ms'] for record in fine]
    both = [max(start, end) for start, end in zip(starts, ends)]
    recognized = [record['id'] for record in records if record['target']['recognized']]
    incompatible = [record['id'] for record in records if record['incompatible_units_text']]
    reasons: dict[str, int] = {}
    for record in records:
        reason = record['target']['unavailable_reason']
        if reason is not None:
            reasons[reason] = reasons.get(reason, 0) + 1
    return {'target_count': len(records), 'recognized_count': len(recognized),
            'recognized_fraction': _fraction(len(recognized), len(records)), 'recognized_ids': recognized,
            'fine_boundary_count': len(fine), 'fine_boundary_fraction': _fraction(len(fine), len(records)),
            'fine_boundary_ids': [record['id'] for record in fine],
            'incompatible_units_text_count': len(incompatible), 'incompatible_units_text_ids': incompatible,
            'unavailable_reasons': reasons, 'start': _statistics(starts), 'end': _statistics(ends),
            'success_within_ms': {str(threshold): {
                'start': _success(starts, len(records), threshold),
                'end': _success(ends, len(records), threshold),
                'both': _success(both, len(records), threshold)} for threshold in THRESHOLDS_MS}}


def _onset_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    eligible = [record for record in records if record['utterance_onset']['reference'] is not None]
    available = [record for record in eligible if record['utterance_onset']['available']]
    errors = [record['utterance_onset']['abs_error_ms'] for record in available]
    return {'target_count': len(eligible), 'reference_ids': [record['id'] for record in eligible],
            'available_count': len(available), 'available_ids': [record['id'] for record in available],
            'coverage': _fraction(len(available), len(eligible)), **_statistics(errors),
            'success_within_ms': {str(threshold): _success(errors, len(eligible), threshold)
                                  for threshold in THRESHOLDS_MS}}


def _bootstrap_values(records: Sequence[Mapping[str, Any]]) -> dict[str, float | None]:
    timing, onset = _timing_summary(records), _onset_summary(records)
    result = {'delivered_raw_cer': _text_totals(records, 'raw')['cer'],
              'delivered_normalized_cer': _text_totals(records, 'normalized')['cer'],
              'asr_raw_cer': _text_totals(records, 'raw', 'asr_cer')['cer'],
              'asr_normalized_cer': _text_totals(records, 'normalized', 'asr_cer')['cer'],
              'recognized_target_fraction': timing['recognized_fraction'],
              'fine_boundary_fraction': timing['fine_boundary_fraction'],
              'fine_start_mae_ms': timing['start']['mae_ms'], 'fine_end_mae_ms': timing['end']['mae_ms'],
              'utterance_onset_coverage': onset['coverage'], 'utterance_onset_mae_ms': onset['mae_ms']}
    for threshold in THRESHOLDS_MS:
        result[f'fine_both_success_{threshold}ms'] = timing['success_within_ms'][str(threshold)]['both']['fraction']
        result[f'utterance_onset_success_{threshold}ms'] = onset['success_within_ms'][str(threshold)]['fraction']
    return result


def _bootstrap(records: Sequence[Mapping[str, Any]], iterations: int, seed: int) -> dict[str, Any]:
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for record in records:
        groups.setdefault(record['speaker'], []).append(record)
    speakers = sorted(groups)
    estimates = _bootstrap_values(records)
    draws: dict[str, list[float]] = {key: [] for key in estimates}
    reason = 'disabled' if not iterations else 'fewer_than_two_speakers' if len(speakers) < 2 else None
    if reason is None:
        rng = random.Random(seed)
        for _ in range(iterations):
            sampled = [record for _ in speakers for record in groups[rng.choice(speakers)]]
            for key, value in _bootstrap_values(sampled).items():
                if value is not None:
                    draws[key].append(value)
    return {'unit': 'speaker', 'speaker_count': len(speakers), 'seed': seed,
            'requested_resamples': iterations, 'completed_resamples': iterations if reason is None else 0,
            'method': 'percentile cluster bootstrap, all records per sampled speaker',
            'random_generator': 'Python random.Random (MT19937)',
            'confidence_level': .95, 'unavailable_reason': reason,
            'conditional_metric_note': 'MAE intervals exclude resamples with no available timings; check valid_resamples.',
            'intervals': {key: {'estimate': estimate, 'lower': _percentile(draws[key], .025),
                                'upper': _percentile(draws[key], .975), 'valid_resamples': len(draws[key])}
                          for key, estimate in estimates.items()}}


def scoring_method() -> dict[str, Any]:
    return {'normalization': 'NFKC; casefold; remove whitespace and Unicode P* punctuation; retain symbols',
            'unicode_database_version': unicodedata.unidata_version,
            'character_unit': 'Unicode code point', 'cer_aggregation': 'sum(S+D+I) / sum(reference characters)',
            'delivered_cer': 'export status ok uses record.text; error/missing uses empty hypothesis and full reference deletions',
            'asr_cer': 'explicit asr_status ok uses asr_text with asr_text_source provenance; error/missing uses empty hypothesis; absent asr_status defaults to export status/text',
            'missing_or_error_prediction': 'all corpus denominators retained; failed export timings never scored even when ASR text was recovered',
            'alignment': 'unit-cost Levenshtein; ties diagonal, deletion, insertion; backtrack from end; time-blind',
            'target_recognition': 'all reference target characters match a contiguous exact delivered-hypothesis span; export error/missing is unrecognized',
            'fine_timing': 'normalized transcript equals concatenated normalized unit texts; both boundaries on word/token unit edges; no interpolation',
            'fine_timing_denominator': 'all manifest targets for coverage and threshold success; both-boundary available targets for MAE/percentiles',
            'utterance_onset': 'first normalized nonempty returned unit.start, including segment/VAD units; no utterance-end ground truth',
            'utterance_onset_denominator': 'all manifest samples with non-null utterance_onset',
            'thresholds_ms': list(THRESHOLDS_MS), 'percentiles': 'linear interpolation at (n - 1) * probability'}


def score_quality(manifest: Mapping[str, Any], predictions: Mapping[str, Any], *,
                  bootstrap_samples: int = 1000, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Validate one paired corpus and score every manifest sample in its order."""
    if type(bootstrap_samples) is not int or bootstrap_samples < 0:
        raise ValueError('bootstrap_samples must be a nonnegative integer')
    if type(seed) is not int:
        raise ValueError('seed must be an integer')
    samples = validate_manifest(manifest)
    predictions_by_id = validate_predictions(predictions, {sample['id'] for sample in samples})
    records = [_score_record(sample, predictions_by_id.get(sample['id'])) for sample in samples]
    failures = {status: [record['id'] for record in records if record['status'] == status]
                for status in ('ok', 'error', 'missing')}
    asr_statuses = {status: [record['id'] for record in records if record['asr_status'] == status]
                    for status in ('ok', 'error', 'missing')}
    return {'schema_version': 1, 'system': predictions['system'], 'metadata': dict(predictions.get('metadata', {})),
            'scoring': scoring_method(), 'sample_count': len(samples),
            'prediction_status': {f'{status}_{suffix}': len(ids) if suffix == 'count' else ids
                                  for status, ids in failures.items() for suffix in ('count', 'ids')},
            'asr_status': {f'{status}_{suffix}': len(ids) if suffix == 'count' else ids
                           for status, ids in asr_statuses.items() for suffix in ('count', 'ids')},
            'delivered_cer': {kind: _text_totals(records, kind) for kind in ('raw', 'normalized')},
            'asr_cer': {kind: _text_totals(records, kind, 'asr_cer') for kind in ('raw', 'normalized')},
            'target_timing': _timing_summary(records), 'utterance_onset': _onset_summary(records),
            'bootstrap': _bootstrap(records, bootstrap_samples, seed), 'records': records}


def _common_eligible(reports: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    selectors = {'recognized_target_ids': lambda record: record['target']['recognized'],
                 'fine_boundary_ids': lambda record: record['target']['fine_boundaries_available'],
                 'utterance_onset_ids': lambda record: record['utterance_onset']['available']}
    common: dict[str, Any] = {}
    for key, selector in selectors.items():
        sets = [{record['id'] for record in report['records'] if selector(record)} for report in reports]
        ids = set.intersection(*sets)
        common[key] = [record['id'] for record in reports[0]['records'] if record['id'] in ids]
    fine_ids, onset_ids = set(common['fine_boundary_ids']), set(common['utterance_onset_ids'])
    common['conditional_timing_by_system'] = {}
    for report in reports:
        fine = [record for record in report['records'] if record['id'] in fine_ids]
        onset = [record for record in report['records'] if record['id'] in onset_ids]
        common['conditional_timing_by_system'][report['system']] = {
            'fine_target_count': len(fine),
            'start': _statistics([record['target']['start_abs_error_ms'] for record in fine]),
            'end': _statistics([record['target']['end_abs_error_ms'] for record in fine]),
            'utterance_onset': _statistics([record['utterance_onset']['abs_error_ms'] for record in onset])}
    return common


def compare_quality(manifest: Mapping[str, Any], predictions: Sequence[Mapping[str, Any]], *,
                    bootstrap_samples: int = 1000, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Score systems and expose all-system and pairwise identical timing subsets."""
    if not predictions:
        raise ValueError('at least one prediction document is required')
    reports = [score_quality(manifest, prediction, bootstrap_samples=bootstrap_samples, seed=seed)
               for prediction in predictions]
    names = [report['system'] for report in reports]
    if len(set(names)) != len(names):
        raise ValueError('duplicate system name in comparison')
    return {'schema_version': 1, 'scoring': scoring_method(),
            'systems': {report['system']: report for report in reports},
            'common_eligible': _common_eligible(reports),
            'pairs': [{'systems': [left['system'], right['system']], **_common_eligible([left, right])}
                      for left, right in combinations(reports, 2)]}
