"""Synthetic audio.cpp v0.9.8 contracts; no model or accuracy claims."""
from dataclasses import replace
from pathlib import Path
import copy
import json
import threading
import wave

import pytest

from asr2rpp.catalog import load_catalog
from asr2rpp.cohere_transcribe import parse_result, validate_duration
from asr2rpp.providers import Request, preflight
from asr2rpp.timing import TimingSettings, plan_for


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def model():
    # Retain the historical parser contract without offering a second Cohere
    # choice in the shipped catalog.
    catalog, errors = load_catalog(ROOT / 'tests/fixtures/cohere-audio-legacy')
    assert not errors
    return catalog['cohere-transcribe-2']


@pytest.fixture
def raw():
    return {'id': 'one', 'text': '今日は。ASRのテストです。', 'language': 'ja',
            'word_timestamps': [
                {'start_sample': 800 + i * 3200, 'end_sample': 3200 + i * 3200,
                 'word': word, 'confidence': 0}
                for i, word in enumerate(('今日は', 'AS', 'R', 'の', 'テスト', 'です'))]}


def pcm(path, seconds=3):
    with wave.open(str(path), 'wb') as stream:
        stream.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
        stream.writeframes(b'\0\0' * 16000 * seconds)
    return path


def test_historical_2b_audio_model_contract(model):
    from asr2rpp.native_profile import profile
    from asr2rpp.parameter_specs import specs_for
    assert model.family == 'cohere_asr2' and model.runtime == 'audio_cpp'
    assert model.source['revision'] == '445cb2157d72040b54cff1809424bd072fa9707b'
    assert model.source['files'] == ['Cohere-Transcribe-2-GGUF/cohere-transcribe-2.0-q8_0.gguf']
    assert profile(model).output == 'words' and profile(model).mode == 'offline'
    assert model.capabilities == {'timestamps': 'token', 'speakers': False}
    assert plan_for(model, TimingSettings()).mode == 'native'
    assert plan_for(model, TimingSettings(mode='vad')).segmented
    assert plan_for(model, TimingSettings(mode='alignment', segment_before_alignment=True), True).segmented
    specs = {item['key']: item for item in specs_for(model)}
    assert specs['transcript_mode']['default'] == 'verbatim'
    assert specs['num_beams']['default'] == 1
    assert specs['max_tokens']['max'] == 4090
    assert 'return_timestamps' not in specs  # selected by timing, not a decoder UI switch


def test_native_ja_pieces_preserve_text_sample_clock_and_granularity(raw):
    from asr2rpp.transcript import group_units
    original = copy.deepcopy(raw)
    result = parse_result(raw, 16000)
    assert result.raw == original == raw
    assert result.text == original['text'] == ''.join(u.text for u in result.units)
    assert result.units[0].start == .05 and result.units[0].end == .2
    assert all(u.granularity == 'token' and u.method == 'native_interval' for u in result.units)
    assert 'tokenizer-piece' in result.warnings[0]
    assert [u.text for u in group_units(result.units)] == ['今日は。', 'ASRのテストです。']
    assert parse_result(raw, 48000).units[0].end == pytest.approx(3200 / 48000)


def test_english_words_and_auto_japanese_are_distinguished(raw):
    en = dict(raw, text='Hello, world!', language='en', word_timestamps=[
        {'word': 'Hello,', 'start_sample': 0, 'end_sample': 1000},
        {'word': 'world!', 'start_sample': 1000, 'end_sample': 2000}])
    result = parse_result(en, 16000)
    assert all(u.granularity == 'word' for u in result.units)
    assert ''.join(u.text for u in result.units) == en['text']
    assert not result.warnings
    raw['language'] = 'auto'
    assert all(u.granularity == 'token' for u in parse_result(raw, 16000).units)
    en['language'] = 'auto'
    result = parse_result(en, 16000)
    assert all(u.granularity == 'token' for u in result.units)
    assert 'detected languages are absent' in result.warnings[0]


def test_normalized_native_spelling_keeps_original_transcript(raw):
    raw.update(text='ＡＢＣ。', word_timestamps=[
        {'word': 'ABC', 'start_sample': 0, 'end_sample': 1000}])
    result = parse_result(raw, 16000)
    assert result.text == 'ＡＢＣ。' and result.units[0].text == 'ABC'
    assert 'original transcript' in result.warnings[-1]


@pytest.mark.parametrize('diagnostics', [
    {'alignment_error': 'The last word could not be aligned', 'unaligned_words': [{'text': 'です', 'index': 5}]},
    {'alignment_error': "Infeasible word boundary placement; retaining the CTC head's timestamps", 'unaligned_words': []},
    {'alignment_error': '', 'unaligned_words': [{'text': 'です', 'index': 5}]},
])
def test_partial_and_ctc_fallback_diagnostics_refuse_timed_export(raw, diagnostics):
    raw['custom_schema_output'] = {'schema': 'cohere_asr2.alignment.v1', 'data': diagnostics}
    with pytest.raises(ValueError, match='timed export refused'):
        parse_result(raw, 16000)


@pytest.mark.parametrize('custom', [
    {'schema': 'cohere_asr2.alignment.v2', 'data': {}},
    {'schema': 'cohere_asr2.alignment.v1', 'data': {'alignment_error': 'error'}},
    {'schema': 'cohere_asr2.alignment.v1', 'data': []},
    'not a diagnostic object',
])
def test_unknown_or_malformed_diagnostics_cannot_be_ignored(raw, custom):
    raw['custom_schema_output'] = custom
    with pytest.raises(ValueError):
        parse_result(raw, 16000)


def test_sparse_alignment_is_detected_without_native_error(raw):
    raw['word_timestamps'].pop()
    with pytest.raises(ValueError, match='coverage'):
        parse_result(raw, 16000)
    with pytest.raises(ValueError, match='batch manifest'):
        parse_result(raw['word_timestamps'], 16000)


@pytest.mark.parametrize('bad', [-1, True, .5, float('nan'), '0'])
def test_sample_intervals_are_nonnegative_integers(raw, bad):
    raw['word_timestamps'][0]['start_sample'] = bad
    with pytest.raises(ValueError, match='sample interval'):
        parse_result(raw, 16000)


def test_zero_length_and_out_of_audio_intervals_cannot_be_cleaned_away(raw):
    raw['word_timestamps'][0]['end_sample'] = raw['word_timestamps'][0]['start_sample']
    with pytest.raises(ValueError, match='sample interval'):
        parse_result(raw, 16000)
    raw['word_timestamps'][0]['end_sample'] += 1
    result = parse_result(raw, 16000)
    with pytest.raises(ValueError, match='duration'):
        validate_duration(result, 1)
    assert validate_duration(result, 3) is result


def test_empty_speech_and_text_only_results_do_not_invent_times(raw):
    silent = dict(raw, text='', word_timestamps=[])
    assert not parse_result(silent, 16000).units
    raw['word_timestamps'] = []
    assert parse_result(raw, 16000, text_only=True).text == raw['text']
    with pytest.raises(ValueError, match='coverage'):
        parse_result(raw, 16000)


def mock_native(tmp_path, monkeypatch, raw, *, omit_words=False):
    from asr2rpp import adapters
    calls = []
    monkeypatch.setattr(adapters, 'executable', lambda *a: tmp_path / 'audiocpp_cli')
    def run(argv, cancel, progress, log):
        calls.append(argv)
        seq = json.loads(Path(argv[argv.index('--request-sequence') + 1]).read_text())
        folder = Path(log).parent
        Path(log).write_text('custom_schema_output=not-json\ntext_output=not-the-transcript\n')
        records = []
        for req in seq['requests']:
            key = req['id']
            record = {'id': key}
            if 'custom_schema_output' in raw:
                record['custom_schema_output'] = raw['custom_schema_output']
            records.append(record)
            (folder / f'text_{key}.txt').write_text(raw['text'], encoding='utf-8')
            if not omit_words and '--words-out' in argv:
                (folder / f'words_{key}.json').write_text(json.dumps(raw['word_timestamps']), encoding='utf-8')
        (folder / 'manifest.json').write_text(json.dumps({'requests': records}), encoding='utf-8')
    monkeypatch.setattr(adapters, 'run_process', run)
    return calls


def test_single_and_batch_use_manifest_text_and_native_words(tmp_path, monkeypatch, model, raw):
    from asr2rpp import adapters, native_batches
    calls = mock_native(tmp_path, monkeypatch, raw)
    audio = pcm(tmp_path / 'source.wav')
    single = adapters.infer(model, tmp_path / 'weights', audio, tmp_path / 'single', {},
                            threading.Event(), lambda _: None)
    batch = native_batches.audio_many(model, tmp_path / 'weights',
        [Request('one', audio), Request('two', audio)], tmp_path / 'batch', {},
        threading.Event(), lambda _: None, 1024**2)
    assert len(calls) == 2 and not batch.errors
    assert single.text == raw['text'] == batch.results['two'].text
    for argv in calls:
        assert '--words-out' in argv and '--batch-manifest-out' in argv and '--text-out' in argv
    assert batch.results['two'].raw['id'] == 'two'
    assert (tmp_path / 'batch/two/native/manifest.json').is_file()
    assert (tmp_path / 'batch/two/native/words_two.json').is_file()


def test_vad_text_requests_skip_native_alignment_and_preserve_full_text(tmp_path, monkeypatch, model, raw):
    from asr2rpp.text_requests import infer_text_requests
    calls = mock_native(tmp_path, monkeypatch, raw)
    audio = pcm(tmp_path / 'source.wav')
    results = infer_text_requests(model, tmp_path / 'weights', [{'id': 'one', 'audio': audio}],
        tmp_path / 'vad', {}, threading.Event(), lambda _: None)
    assert len(calls) == 1 and '--words-out' not in calls[0]
    seq = json.loads(Path(calls[0][calls[0].index('--request-sequence') + 1]).read_text())
    assert seq['requests'][0]['options']['return_timestamps'] is False
    assert results['one'].text == raw['text'] and not results['one'].units


def test_direct_forced_alignment_keeps_request_transcript_and_errors(tmp_path, monkeypatch, model, raw):
    from asr2rpp.alignment import AlignmentInput, infer_requests
    from asr2rpp.pipeline import Stage
    calls = mock_native(tmp_path, monkeypatch, raw)
    audio = pcm(tmp_path / 'source.wav')
    aligner = replace(model, task='align')
    requests = [AlignmentInput('one', audio, 0, 3, raw['text'])]
    result = infer_requests(aligner, tmp_path / 'weights', Stage(aligner.id), requests,
                            tmp_path / 'align', threading.Event(), lambda _: None)
    assert all(u.method == 'forced_alignment' for u in result['one'].units)
    seq = json.loads(Path(calls[0][calls[0].index('--request-sequence') + 1]).read_text())
    assert seq['requests'][0]['text'] == raw['text']


def test_alignment_error_keeps_all_native_evidence_even_after_cleanup(tmp_path, monkeypatch, model, raw):
    from asr2rpp import native_batches
    from asr2rpp.diagnostics import persist_tree
    raw['custom_schema_output'] = {'schema': 'cohere_asr2.alignment.v1', 'data': {
        'alignment_error': 'unaligned tail', 'unaligned_words': [{'text': 'です', 'index': 5}]}}
    mock_native(tmp_path, monkeypatch, raw)
    audio = pcm(tmp_path / 'source.wav')
    work = tmp_path / 'work'
    batch = native_batches.audio_many(model, tmp_path / 'weights', [Request('one', audio)],
        work, {}, threading.Event(), lambda _: None, 1024**2)
    assert not batch.results and 'timed export refused' in str(batch.errors['one'])
    saved = json.loads((work / 'one/raw.json').read_text())
    assert saved['text'] == raw['text'] and saved['custom_schema_output'] == raw['custom_schema_output']
    report = tmp_path / 'report'
    persist_tree(work / 'one', report)
    assert json.loads((report / 'native/manifest.json').read_text())['requests'][0]['custom_schema_output']
    assert (report / 'native/text_one.txt').read_text() == raw['text']


@pytest.mark.parametrize('filename,payload', [('manifest.json', b'{broken'),
    ('text_one.txt', b'bad \xff text'), ('words_one.json', b'{partial')])
def test_malformed_evidence_is_retained(tmp_path, monkeypatch, model, raw, filename, payload):
    from asr2rpp import adapters, native_batches
    mock_native(tmp_path, monkeypatch, raw)
    original = adapters.run_process
    def corrupt(argv, cancel, progress, log):
        original(argv, cancel, progress, log)
        (Path(log).parent / filename).write_bytes(payload)
    monkeypatch.setattr(adapters, 'run_process', corrupt)
    batch = native_batches.audio_many(model, tmp_path / 'weights',
        [Request('one', pcm(tmp_path / 'source.wav'))], tmp_path / 'work', {},
        threading.Event(), lambda _: None, 1024**2)
    assert not batch.results and 'one' in batch.errors
    assert (tmp_path / 'work/one/native' / filename).read_bytes() == payload


def test_silent_native_sink_can_omit_words_file(tmp_path, monkeypatch, model, raw):
    from asr2rpp import native_batches
    raw.update(text='', word_timestamps=[])
    mock_native(tmp_path, monkeypatch, raw, omit_words=True)
    batch = native_batches.audio_many(model, tmp_path / 'weights',
        [Request('one', pcm(tmp_path / 'source.wav'))], tmp_path / 'work', {},
        threading.Event(), lambda _: None, 1024**2)
    assert not batch.errors and not batch.results['one'].units


@pytest.mark.parametrize('options', [
    {'parameters': {'return_timestamps': False}},
    {'_text_only': True, 'parameters': {'return_timestamps': True}},
    {'parameters': {'return_timestamps': 1}},
])
def test_timestamp_override_conflicts_fail_before_launch(tmp_path, monkeypatch, model, options):
    from asr2rpp.cohere_transcribe import infer_many
    with pytest.raises(ValueError, match='return_timestamps'):
        infer_many(model, tmp_path / 'weights', [], tmp_path / 'work', options,
                   threading.Event(), lambda _: None, 1024**2)


def test_old_native_runtime_is_rejected_before_weights(monkeypatch, model):
    from asr2rpp import runtime_registry
    from asr2rpp.pipeline import Stage
    monkeypatch.setattr(runtime_registry, 'probe', lambda *a: {'capabilities': {
        'loaders': {'cohere_asr': {'tasks': {'asr': ['offline']}}}}})
    with pytest.raises(ValueError, match='not compiled'):
        preflight(model, Stage(model.id))


@pytest.mark.parametrize('overrides', [{'transcript_mode': 'translate'}, {'num_beams': 0},
    {'max_tokens': 4091}, {'audio_chunk_duration_sec': 35.01}, {'audio_chunk_mode': 'vad'}])
def test_native_decoder_options_reject_invalid_or_unbundled_values(model, overrides):
    from asr2rpp.adapters import split_engine_parameters
    with pytest.raises(ValueError, match='Invalid parameter'):
        split_engine_parameters(model, overrides)
