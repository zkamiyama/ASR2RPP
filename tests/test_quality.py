"""Quality metrics must preserve failures and distinguish coarse from fine time."""
import copy
import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

from asr2rpp.quality import align_characters, compare_quality, normalize_text, score_quality


def sample(sample_id='a', text='今日は晴れ', target='今日', speaker='s1', onset=1.0):
    return {'id': sample_id, 'audio': f'{sample_id}.wav', 'reference_text': text,
            'target': {'text': target, 'start': 1.0, 'end': 1.4}, 'speaker': speaker,
            'context_id': f'context-{sample_id}', 'utterance_onset': onset}


def manifest(*samples):
    return {'schema_version': 1, 'samples': list(samples or [sample()])}


def unit(text, start=1.0, end=1.4, granularity='word'):
    return {'text': text, 'start': start, 'end': end, 'granularity': granularity}


def record(sample_id='a', text='今日は晴れ', units=None, status='ok'):
    return {'id': sample_id, 'status': status, 'text': text,
            'units': units if units is not None else [unit('今日'), unit('は晴れ', 1.4, 2.0)]}


def predictions(*records, system='test'):
    return {'schema_version': 1, 'system': system, 'metadata': {}, 'records': list(records)}


def score(samples=None, preds=None, **kwargs):
    return score_quality(samples or manifest(), preds or predictions(record()), bootstrap_samples=0, **kwargs)


def test_unicode_normalization_retains_symbols_kana_and_kanji():
    assert normalize_text(' ＡＢＣ、ｶﾞ\n猫。＋★!? ') == 'abcガ猫+★'
    result = score(manifest(sample(text='Ａ、ガ 猫＋★', target='Ａ', onset=1.0)),
                   predictions(record(text='aガ猫+★', units=[unit('a'), unit('ガ猫+★', 1.4, 2)])))
    assert result['delivered_cer']['normalized']['cer'] == 0
    assert result['delivered_cer']['raw']['cer'] > 0
    assert result['delivered_cer']['normalized']['exact_match_count'] == 1
    assert result['delivered_cer']['raw']['exact_match_count'] == 0


def test_hallucinated_insertion_in_target_does_not_count_as_recognized():
    result = score(manifest(sample(text='今日は晴れ', target='今日')),
                   predictions(record(text='今猫日は晴れ', units=[unit('今猫日'), unit('は晴れ', 1.4, 2)])))
    assert result['delivered_cer']['normalized']['insertions'] == 1
    assert result['delivered_cer']['normalized']['cer'] == pytest.approx(1 / 5)
    assert result['target_timing']['recognized_count'] == 0
    assert result['target_timing']['fine_boundary_count'] == 0


def test_alignment_tie_break_is_deterministic_and_time_blind():
    alignment = align_characters('今日', '今日今日')
    assert alignment.insertions == 2
    assert alignment.reference_to_hypothesis == (2, 3)
    result = score(manifest(sample(text='今日', target='今日')),
                   predictions(record(text='今日今日', units=[unit('今日'), unit('今日', 3.0, 3.4)])))
    assert result['records'][0]['target']['hypothesis_span'] == [2, 4]
    assert result['target_timing']['start']['mae_ms'] == 2000


def test_substitution_is_counted_and_only_exact_characters_are_mapped():
    alignment = align_characters('猫が鳴く', '犬が鳴く')
    assert (alignment.substitutions, alignment.deletions, alignment.insertions) == (1, 0, 0)
    assert alignment.reference_to_hypothesis == (None, 1, 2, 3)


def test_corpus_micro_cer_counts_errors_and_missing_as_deletions():
    samples = manifest(sample('a', text='今日', target='今日'),
                       sample('b', text='明日', target='明日'),
                       sample('c', text='昨日晴れ', target='昨日'))
    preds = predictions(record('a', text='今日猫', units=[unit('今日'), unit('猫', 1.4, 2)]),
                        record('b', text='明日', status='error'))
    result = score(samples, preds)
    assert result['delivered_cer']['normalized']['reference_characters'] == 8
    assert result['delivered_cer']['normalized']['deletions'] == 6
    assert result['delivered_cer']['normalized']['insertions'] == 1
    assert result['delivered_cer']['normalized']['cer'] == 7 / 8
    assert result['prediction_status']['error_ids'] == ['b']
    assert result['prediction_status']['missing_ids'] == ['c']
    assert result['records'][1]['provided_text'] == '明日'
    assert result['records'][1]['scored_text'] == ''
    assert result['target_timing']['recognized_fraction'] == 1 / 3
    assert result['target_timing']['success_within_ms']['50']['both']['fraction'] == 1 / 3
    assert result['utterance_onset']['success_within_ms']['50']['fraction'] == 1 / 3


def test_empty_prediction_corpus_keeps_all_denominators():
    result = score(preds=predictions())
    assert result['delivered_cer']['normalized']['cer'] == 1
    assert result['target_timing']['start']['mae_ms'] is None
    assert result['target_timing']['success_within_ms']['200']['both']['fraction'] == 0
    assert result['utterance_onset']['coverage'] == 0


def test_valid_asr_text_survives_export_failure_but_timing_does_not():
    failed = record(status='error')
    failed.update(asr_status='ok', asr_text='今日は晴れ',
                  asr_text_source='asr/native-result.json:raw.text', error='timing validation failed')
    result = score(preds=predictions(failed))
    assert result['asr_cer']['normalized']['cer'] == 0
    assert result['asr_cer']['raw']['cer'] == 0
    assert result['delivered_cer']['normalized']['cer'] == 1
    assert result['asr_status']['ok_ids'] == ['a']
    assert result['prediction_status']['error_ids'] == ['a']
    assert result['records'][0]['asr_text_source'] == 'asr/native-result.json:raw.text'
    assert result['target_timing']['recognized_count'] == 0
    assert result['target_timing']['fine_boundary_count'] == 0
    assert result['utterance_onset']['available_count'] == 0


@pytest.mark.parametrize('asr_status', ['error', 'missing'])
def test_asr_errors_and_missing_text_keep_all_reference_deletions(asr_status):
    samples = manifest(sample('a'), sample('b'))
    failed = record('b', status='error')
    failed.update(asr_status=asr_status, asr_text='', error='raw result malformed or no transcript')
    result = score(samples, predictions(record('a'), failed))
    assert result['asr_cer']['normalized']['reference_characters'] == 10
    assert result['asr_cer']['normalized']['deletions'] == 5
    assert result['asr_cer']['normalized']['cer'] == .5


def test_optional_asr_text_without_explicit_ok_does_not_rescue_an_error():
    failed = record(status='error')
    failed.update(asr_text='今日は晴れ', asr_text_source='unverified raw result')
    result = score(preds=predictions(failed))
    assert result['asr_cer']['normalized']['cer'] == 1
    assert result['records'][0]['asr_text_supplied_without_status']


@pytest.mark.parametrize('field,value', [('asr_text', None), ('asr_text', {'malformed': True}),
                                         ('asr_text_source', '')])
def test_claimed_valid_asr_requires_text_and_provenance(field, value):
    claimed = record(status='error')
    claimed.update(asr_status='ok', asr_text='今日は晴れ', asr_text_source='native raw.text')
    claimed[field] = value
    with pytest.raises(ValueError, match='asr_text'):
        score(preds=predictions(claimed))


@pytest.mark.parametrize('change,match', [
    (lambda m, p: m['samples'].append(copy.deepcopy(m['samples'][0])), 'duplicate manifest'),
    (lambda m, p: p['records'].append(copy.deepcopy(p['records'][0])), 'duplicate prediction'),
    (lambda m, p: p['records'][0].update(id='unknown'), 'unknown prediction'),
])
def test_duplicate_and_unknown_ids_are_invalid(change, match):
    samples, preds = manifest(), predictions(record())
    change(samples, preds)
    with pytest.raises(ValueError, match=match):
        score(samples, preds)


@pytest.mark.parametrize('context_id', [0, 45, 'context-a'])
def test_native_integer_and_string_context_ids_are_preserved(context_id):
    samples = manifest()
    samples['samples'][0]['context_id'] = context_id
    assert score(samples)['records'][0]['context_id'] == context_id


@pytest.mark.parametrize('context_id', [True, False, None, 1.5, '', '  '])
def test_invalid_context_ids_are_rejected(context_id):
    samples = manifest()
    samples['samples'][0]['context_id'] = context_id
    with pytest.raises(ValueError, match='context_id'):
        score(samples)


@pytest.mark.parametrize('start,end', [(math.nan, 2), (0, math.inf), (2, 1), (-1, 1), (True, 1)])
def test_invalid_predicted_times_are_rejected(start, end):
    with pytest.raises(ValueError, match='finite|reversed'):
        score(preds=predictions(record(units=[unit('今日は晴れ', start, end)])))


@pytest.mark.parametrize('field,value', [('start', math.inf), ('end', -1)])
def test_invalid_reference_times_are_rejected(field, value):
    samples = manifest()
    samples['samples'][0]['target'][field] = value
    with pytest.raises(ValueError, match='finite|reversed'):
        score(samples)


@pytest.mark.parametrize('text,target', [('今日、今日', '今日'), ('aaa', 'aa'), ('Ａa', 'a')])
def test_repeated_target_after_normalization_is_ambiguous(text, target):
    with pytest.raises(ValueError, match='ambiguous'):
        score(manifest(sample(text=text, target=target)))


def test_absent_target_and_onset_for_noninitial_target_are_invalid():
    with pytest.raises(ValueError, match='absent'):
        score(manifest(sample(target='明日')))
    with pytest.raises(ValueError, match='text beginning'):
        score(manifest(sample(target='晴れ')))


def test_multi_token_target_requires_both_exact_boundaries():
    result = score(preds=predictions(record(units=[unit('今', 1, 1.2, 'token'),
                                                   unit('日', 1.2, 1.4, 'token'),
                                                   unit('は晴れ', 1.4, 2, 'token')])))
    assert result['target_timing']['fine_boundary_count'] == 1
    assert result['records'][0]['target']['unit_indices'] == [0, 1]
    result = score(preds=predictions(record(units=[unit('今日は', 1, 1.6, 'token'),
                                                   unit('晴れ', 1.6, 2, 'token')])))
    target = result['records'][0]['target']
    assert target['recognized'] and target['start_boundary_available']
    assert not target['end_boundary_available']
    assert target['start_abs_error_ms'] is None  # Do not score one available side as a full interval.
    assert target['unavailable_reason'] == 'target_boundary_inside_unit'
    assert result['target_timing']['success_within_ms']['200']['start']['fraction'] == 0


def test_transcript_and_units_mismatch_is_flagged_without_erasing_cer():
    result = score(preds=predictions(record(units=[unit('明日'), unit('は晴れ', 1.4, 2)])))
    assert result['delivered_cer']['normalized']['cer'] == 0
    assert result['target_timing']['recognized_count'] == 1
    assert result['target_timing']['incompatible_units_text_ids'] == ['a']
    assert result['target_timing']['fine_boundary_count'] == 0
    assert result['records'][0]['target']['unavailable_reason'] == 'incompatible_units_text'
    assert result['utterance_onset']['available_count'] == 1


def test_normalization_across_token_boundary_is_not_used_to_invent_times():
    result = score(manifest(sample(text='ガ', target='ガ')),
                   predictions(record(text='ガ', units=[unit('カ'), unit('\u3099', 1.4, 1.6)])))
    assert result['target_timing']['incompatible_units_text_count'] == 1
    assert result['target_timing']['fine_boundary_count'] == 0


def test_vad_segments_have_onset_but_never_fine_word_timestamps():
    result = score(preds=predictions(record(units=[unit('今日は晴れ', 1.05, 2, 'segment')])))
    assert result['target_timing']['recognized_count'] == 1
    assert result['target_timing']['fine_boundary_count'] == 0
    assert result['target_timing']['unavailable_reasons'] == {'non_word_or_token_units': 1}
    assert result['utterance_onset']['mae_ms'] == pytest.approx(50)
    assert result['utterance_onset']['success_within_ms']['50']['fraction'] == 1


def test_conditional_error_percentiles_and_all_target_success_denominators():
    samples = manifest(sample('a'), sample('b'), sample('c'))
    preds = predictions(record('a', units=[unit('今日', .95, 1.6), unit('は晴れ', 1.6, 2)]),
                        record('b', units=[unit('今日', 1.15, 1.35), unit('は晴れ', 1.4, 2)]))
    timing = score(samples, preds)['target_timing']
    assert timing['start']['count'] == timing['end']['count'] == 2
    assert timing['start']['mae_ms'] == pytest.approx(100)
    assert timing['end']['mae_ms'] == pytest.approx(125)
    assert timing['start']['p50_ms'] == pytest.approx(100)
    assert timing['start']['p95_ms'] == pytest.approx(145)
    assert timing['end']['p95_ms'] == pytest.approx(192.5)
    assert timing['success_within_ms']['50']['start']['fraction'] == 1 / 3
    assert timing['success_within_ms']['50']['end']['fraction'] == 1 / 3
    assert timing['success_within_ms']['100']['both']['fraction'] == 0
    assert timing['success_within_ms']['200']['both']['fraction'] == 2 / 3


def test_onset_uses_first_nonempty_unit_and_no_utterance_end_is_inferred():
    samples = manifest(sample(), sample('b', text='猫今日は晴れ', target='今日', onset=None))
    preds = predictions(record(units=[unit('。', 0, .1), unit('今日', 1.1, 1.4), unit('は晴れ', 1.4, 2)]),
                        record('b', text='猫今日は晴れ', units=[unit('猫', 0, 1), unit('今日'), unit('は晴れ', 1.4, 2)]))
    result = score(samples, preds)
    assert result['utterance_onset']['target_count'] == 1
    assert result['utterance_onset']['mae_ms'] == pytest.approx(100)
    assert result['records'][0]['utterance_onset']['unit_index'] == 1
    assert result['records'][1]['utterance_onset']['reference'] is None
    assert 'utterance_end' not in result


def test_three_way_common_onset_and_pairwise_fine_subsets():
    docs = [predictions(record(units=[unit('今日は晴れ', .9, 2, 'segment')]), system='anime'),
            predictions(record(), system='anime_qwen'),
            predictions(record(units=[unit('今日', 1.1, 1.5, 'token'), unit('は晴れ', 1.5, 2, 'token')]), system='cohere')]
    result = compare_quality(manifest(), docs, bootstrap_samples=0)
    assert result['common_eligible']['utterance_onset_ids'] == ['a']
    assert result['common_eligible']['fine_boundary_ids'] == []
    pair = next(pair for pair in result['pairs'] if pair['systems'] == ['anime_qwen', 'cohere'])
    assert pair['fine_boundary_ids'] == ['a']
    assert pair['conditional_timing_by_system']['cohere']['start']['mae_ms'] == pytest.approx(100)
    with pytest.raises(ValueError, match='duplicate system'):
        compare_quality(manifest(), [docs[0], docs[0]], bootstrap_samples=0)


def test_speaker_bootstrap_is_reproducible_and_discloses_missing_conditional_draws():
    samples = manifest(sample('a', speaker='s1'), sample('b', speaker='s2'))
    preds = predictions(record('a'))
    first = score_quality(samples, preds, bootstrap_samples=80, seed=42)
    second = score_quality(samples, preds, bootstrap_samples=80, seed=42)
    assert first['bootstrap'] == second['bootstrap']
    bootstrap = first['bootstrap']
    assert bootstrap['unit'] == 'speaker' and bootstrap['speaker_count'] == 2
    assert bootstrap['intervals']['delivered_normalized_cer']['estimate'] == .5
    assert bootstrap['intervals']['delivered_normalized_cer']['lower'] == 0
    assert bootstrap['intervals']['delivered_normalized_cer']['upper'] == 1
    assert 0 < bootstrap['intervals']['fine_start_mae_ms']['valid_resamples'] < 80
    one = score_quality(manifest(), predictions(record()), bootstrap_samples=80)
    assert one['bootstrap']['unavailable_reason'] == 'fewer_than_two_speakers'
    assert one['bootstrap']['intervals']['delivered_normalized_cer']['lower'] is None


def test_cli_scores_json_and_rejects_duplicate_json_keys(tmp_path):
    manifest_path, predictions_path, output = tmp_path/'manifest.json', tmp_path/'predictions.json', tmp_path/'scores.json'
    manifest_path.write_text(json.dumps(manifest(), ensure_ascii=False), encoding='utf-8')
    predictions_path.write_text(json.dumps(predictions(record()), ensure_ascii=False), encoding='utf-8')
    command = [sys.executable, str(Path(__file__).resolve().parents[1]/'tools'/'score_asr_quality.py'),
               str(manifest_path), str(predictions_path), '--bootstrap-samples', '0', '--output', str(output)]
    completed = subprocess.run(command, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    assert json.loads(output.read_text(encoding='utf-8'))['systems']['test']['delivered_cer']['normalized']['cer'] == 0
    predictions_path.write_text('{"schema_version":1,"schema_version":1}', encoding='utf-8')
    completed = subprocess.run(command, capture_output=True, text=True)
    assert completed.returncode != 0
    assert 'duplicate JSON object key' in completed.stderr
