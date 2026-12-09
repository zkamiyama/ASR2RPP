"""Corpus selection, blind queue inputs, and failure-preserving evidence."""
from array import array
from collections import Counter
import io
from pathlib import Path
import random
import shutil
import wave

import pytest

from tools import benchmark_quality as benchmark


def metadata_rows():
    rows = []
    for speaker in benchmark.SPEAKERS:
        for context in range(4):
            for label, target in enumerate(('二字', '虹')):
                text = f'{target} の ポスター が ある' if context < 2 else f'大きな {target} が 見える'
                rows.append({'id': f'{speaker}_{context}_{label}', 'speaker': speaker,
                             'context_id': context, 'label': label, 'surface_kana': 'にじ',
                             'text': text, 'target': target,
                             'target_onset': 0.2 if context < 2 else 0.4,
                             'target_offset': 0.6})
    return rows


def wave_bytes(rate=16000):
    """One second, including 200 ms of leading and trailing silence."""
    buffer = io.BytesIO()
    values = array('h', (10000 if rate // 5 <= i < 4 * rate // 5 else 0 for i in range(rate)))
    with wave.open(buffer, 'wb') as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(rate)
        output.writeframes(values.tobytes())
    return buffer.getvalue()


def prepared_sample(tmp_path, key='sample'):
    audio = tmp_path / f'{key}.wav'
    audio.write_bytes(wave_bytes())
    return {'id': key, 'audio_path': audio.resolve(), 'audio_sha256': benchmark.digest(audio),
            'duration': 1.0, 'reference_text': 'TARGET_SECRET REFERENCE_SECRET',
            'target': {'text': 'TARGET_SECRET', 'start': 0.2, 'end': 0.6}}


def unit(text='虹', start=0.2, end=0.6, granularity='word'):
    return {'start': start, 'end': end, 'text': text, 'granularity': granularity}


def export_document(sample):
    return {'schema': 'asr2rpp.export', 'schema_version': 1,
            'media': {'source': {'path': str(sample['audio_path']), 'sha256': sample['audio_sha256']}},
            'provenance': {'status': 'completed', 'source_unchanged': True,
                           'models': {'asr': {'sha256': 'model-hash'}},
                           'runtimes': {'asr': {'sha256': 'runtime-hash'}}},
            'transcript': {'units': [unit()], 'warnings': []},
            'results': {'asr/raw.json': {'encoding': 'json', 'data': {'text': '虹。'}, 'sha256': 'raw-hash'},
                        'history/asr_normalized.json': {'encoding': 'json', 'data': [unit('虹！')], 'sha256': 'snapshot-hash'}}}


def retained_report(output_dir, sample, *, raw=None, checksum=None):
    report_dir = output_dir / f'{sample["id"]}.asr2rpp'
    (report_dir / 'asr').mkdir(parents=True)
    report = {'source': str(sample['audio_path']), 'source_sha256': checksum or sample['audio_sha256'],
              'status': 'failed', 'source_unchanged': None, 'error': 'Timing rejected',
              'models': {'asr': {'sha256': 'model-hash'}}, 'runtimes': {'asr': {'sha256': 'runtime-hash'}}}
    benchmark.write_json(report_dir / 'manifest.json', report)
    if raw is not None:
        benchmark.write_json(report_dir / 'asr/raw.json', raw)
    return report_dir


def test_selection_keeps_complete_pairs_and_is_order_independent():
    rows = metadata_rows()
    selected = benchmark.select_pairs(rows)
    shuffled = list(rows)
    random.Random(17).shuffle(shuffled)
    assert [r['id'] for r in selected] == [r['id'] for r in benchmark.select_pairs(shuffled)]
    assert len(selected) == len({r['id'] for r in selected}) == 40
    assert Counter(r['speaker'] for r in selected) == {s: 4 for s in benchmark.SPEAKERS}
    assert all(count == 2 for count in Counter((r['speaker'], r['context_id']) for r in selected).values())
    for speaker in benchmark.SPEAKERS:
        assert Counter(r['text'].startswith(r['target']) for r in selected if r['speaker'] == speaker) == {True: 2, False: 2}


def test_selection_ignores_incomplete_pairs_and_rejects_missing_strata():
    rows = [r for r in metadata_rows() if not (r['speaker'] == 'JP_S001' and r['context_id'] == 0 and r['label'] == 1)]
    selected = benchmark.select_pairs(rows)
    assert {r['context_id'] for r in selected if r['speaker'] == 'JP_S001' and r['context_id'] < 2} == {1}
    rows = [r for r in rows if not (r['speaker'] == 'JP_S001' and r['context_id'] == 1)]
    with pytest.raises(ValueError, match='no complete initial'):
        benchmark.select_pairs(rows)


@pytest.mark.parametrize('change', [
    {'id': '../escape'}, {'target': '不存在'}, {'target_onset': float('nan')},
    {'target_onset': True}, {'target_offset': -1},
])
def test_selection_rejects_invalid_reference_metadata(change):
    rows = metadata_rows()
    rows[0].update(change)
    with pytest.raises(ValueError):
        benchmark.select_pairs(rows)


def test_prepare_refuses_unpinned_parquet_before_creating_output(tmp_path, monkeypatch):
    source = tmp_path / 'input.parquet'
    source.write_bytes(b'wrong bytes')
    monkeypatch.setattr(benchmark, 'parquet_metadata', lambda _: pytest.fail('Unverified parquet was read'))
    destination = tmp_path / 'prepared'
    with pytest.raises(ValueError, match='SHA-256 mismatch'):
        benchmark.prepare(source, destination)
    assert not destination.exists()


@pytest.mark.skipif(not shutil.which('ffmpeg'), reason='FFmpeg not installed')
def test_resampling_preserves_full_timeline_and_silence(tmp_path):
    destination = tmp_path / 'converted.wav'
    info = benchmark.transcode_audio(wave_bytes(48000), destination, shutil.which('ffmpeg'))
    assert info['frames'] == 16000
    assert info['duration_seconds'] == info['original_wave']['duration_seconds'] == 1.0
    assert info['original_wave']['sample_rate'] == 48000
    with wave.open(str(destination), 'rb') as source:
        values = array('h', source.readframes(source.getnframes()))
    assert max(abs(v) for v in values[:3000]) == 0
    assert max(abs(v) for v in values[13000:]) == 0
    assert min(values[4000:12000]) > 9000


def test_prepare_manifest_retains_reference_axes_and_frozen_selection(tmp_path, monkeypatch):
    parquet = tmp_path / 'input.parquet'
    parquet.write_bytes(b'pinned test parquet')
    monkeypatch.setattr(benchmark, 'DATASET_SHA256', benchmark.digest(parquet))
    rows = metadata_rows()
    monkeypatch.setattr(benchmark, 'parquet_metadata', lambda _: (None, rows))
    monkeypatch.setattr(benchmark, 'ffmpeg_binary', lambda _: '/installed/ffmpeg')
    monkeypatch.setattr(benchmark.subprocess, 'check_output', lambda *args, **kwargs: 'ffmpeg test\n')
    monkeypatch.setattr(benchmark, 'selected_audio', lambda _, ids: ((key, wave_bytes()) for key in reversed(list(ids))))

    def transcode(data, destination, executable):
        destination.write_bytes(data)
        return dict(benchmark.pcm_info(destination), sha256=benchmark.digest(destination))

    monkeypatch.setattr(benchmark, 'transcode_audio', transcode)
    path = benchmark.prepare(parquet, tmp_path / 'prepared')
    manifest, samples = benchmark.load_manifest(path)
    assert len(samples) == 40
    assert manifest['provenance']['selection']['seed'] == 20261210
    assert manifest['provenance']['audio']['trimmed'] is False
    assert manifest['provenance']['audio']['time_origin_seconds'] == 0
    assert 'First reference word onset' in manifest['provenance']['onset_definition']
    assert sum(s['utterance_onset'] is not None for s in samples) == 20
    assert all(s['target']['start'] == s['utterance_onset'] for s in samples if s['target_position'] == 'initial')
    assert all(s['utterance_onset'] is None for s in samples if s['target_position'] == 'medial')
    assert all('utterance_end' not in s for s in samples)
    samples[0]['audio_path'].write_bytes(wave_bytes(48000))
    with pytest.raises(ValueError, match='16 kHz'):
        benchmark.load_manifest(path)


def test_selected_audio_requires_embedded_bytes_and_all_requested_ids():
    class Batch:
        def __init__(self, rows):
            self.rows = rows
        def to_pylist(self):
            return self.rows

    class Parquet:
        def __init__(self, rows):
            self.rows = rows
        def iter_batches(self, **kwargs):
            yield Batch(self.rows)

    with pytest.raises(ValueError, match='embedded audio bytes'):
        list(benchmark.selected_audio(Parquet([{'id': 'a', 'audio': {'path': '/do/not/read'}}]), {'a'}))
    with pytest.raises(ValueError, match='Missing selected audio'):
        list(benchmark.selected_audio(Parquet([{'id': 'a', 'audio': {'bytes': b'bytes'}}]), {'a', 'b'}))


def test_three_systems_use_whole_audio_batch_without_reference_leakage(tmp_path):
    samples = [prepared_sample(tmp_path, key) for key in ('a', 'b')]
    for system in benchmark.SYSTEMS:
        args = benchmark.system_arguments(system, samples, tmp_path / system, '/ffmpeg', '/whisper', '/audio')
        assert args[:3] == ['run', *(str(s['audio_path']) for s in samples)]
        assert 'REFERENCE_SECRET' not in ' '.join(args)
        assert 'TARGET_SECRET' not in ' '.join(args)
        assert args[args.index('--threads') + 1] == '8'
        assert args[args.index('--asr-language') + 1] == 'ja'
        assert args[args.index('--asr-device') + 1] == 'cpu'
        assert args[args.index('--timing') + 1] == 'auto'
        assert args[args.index('--format') + 1] == 'json'
        assert ('--align' in args) == (system == 'anime-qwen')
        if system == 'anime-qwen':
            assert args[args.index('--align') + 1] == 'qwen-forced-aligner'
            assert args[args.index('--align-device') + 1] == 'cpu'


def test_raw_asr_normalized_snapshot_and_delivered_text_remain_separate(tmp_path):
    sample = prepared_sample(tmp_path)
    document = export_document(sample)
    artifact = tmp_path / 'output.json'
    benchmark.write_json(artifact, document)
    result = benchmark.record_from_document(document, sample, artifact)
    assert result['text'] == result['final_text'] == '虹'
    assert result['asr_status'] == 'ok'
    assert result['asr_text'] == result['native_asr_text'] == '虹。'
    assert result['normalized_asr_text'] == '虹！'
    assert result['asr_text_source'] == 'results/asr/raw.json:text'
    assert result['asr_artifact_sha256'] == 'raw-hash'


@pytest.mark.parametrize('raw', [{'segments': [{'text': '虹'}, {'text': '。'}]},
                                 {'transcription': [{'text': '虹。'}]}])
def test_native_anime_text_is_preserved_without_reference_or_timing_dependency(raw):
    result = benchmark.asr_evidence({'asr/raw.json': {'data': raw}})
    assert result['asr_status'] == 'ok'
    assert result['asr_text'] == '虹。'


def test_missing_raw_uses_pre_alignment_snapshot_not_final_units():
    result = benchmark.asr_evidence({'history/asr_normalized.json': {'data': [unit('二字')]},
                                    'align/raw.json': {'data': {'text': 'REFERENCE_SECRET'}}})
    assert result['asr_status'] == 'ok'
    assert result['asr_text'] == '二字'
    assert result['asr_text_source'] == 'results/history/asr_normalized.json'
    assert benchmark.asr_evidence({'align/raw.json': {'data': {'text': 'REFERENCE_SECRET'}}})['asr_status'] == 'error'


def test_partial_timing_failure_keeps_asr_and_all_failed_inputs(tmp_path):
    samples = [prepared_sample(tmp_path, key) for key in ('good', 'timing_failed', 'missing')]
    output = tmp_path / 'outputs'
    output.mkdir()
    benchmark.write_json(output / 'good.json', export_document(samples[0]))
    retained_report(output, samples[1], raw={'text': '二字。', 'word_timestamps': []})
    records = benchmark.collect_records(samples, output, 'No completed export')
    assert [r['id'] for r in records] == ['good', 'timing_failed', 'missing']
    assert [r['status'] for r in records] == ['ok', 'error', 'error']
    assert [r['asr_status'] for r in records] == ['ok', 'ok', 'error']
    assert records[1]['text'] == '' and records[1]['units'] == []
    assert records[1]['asr_text'] == '二字。'
    assert records[1]['asr_text_source'].endswith('/asr/raw.json:text')
    assert records[1]['provenance']['status'] == 'failed'


def test_timing_parse_failure_recovers_native_text_file(tmp_path):
    sample = prepared_sample(tmp_path)
    report = retained_report(tmp_path / 'out', sample)
    native = report / 'asr/native'
    native.mkdir()
    (native / 'text_q000000.txt').write_text('虹。\n', encoding='utf-8')
    result = benchmark.collect_records([sample], report.parent, 'missing')[0]
    assert result['status'] == 'error' and result['asr_status'] == 'ok'
    assert result['asr_text'] == '虹。'
    assert 'asr/native/text_q000000.txt' in result['asr_text_source']


def test_unrelated_or_corrupt_retained_artifacts_do_not_receive_asr_credit(tmp_path):
    sample = prepared_sample(tmp_path)
    report = retained_report(tmp_path / 'out', sample, raw={'text': '虹'}, checksum='wrong-source')
    result = benchmark.collect_records([sample], report.parent, 'missing')[0]
    assert result['asr_status'] == 'error'
    assert 'checksum mismatch' in result['asr_recovery_error']
    assert benchmark.asr_evidence({'asr/raw.json': {'data': {'text': '虹\x00'}}})['asr_status'] == 'error'


@pytest.mark.parametrize('bad_unit', [unit(start=float('nan')), unit(end=1.5), unit(start=0.6),
                                    unit(granularity='unknown'), None])
def test_invalid_delivered_times_fail_closed_without_losing_raw_asr(tmp_path, bad_unit):
    sample = prepared_sample(tmp_path)
    document = export_document(sample)
    document['transcript']['units'] = [bad_unit]
    with pytest.raises(ValueError, match='Invalid'):
        benchmark.record_from_document(document, sample, tmp_path / 'not-needed.json')
    assert benchmark.asr_evidence(document['results'])['asr_text'] == '虹。'


def test_duplicate_exports_are_errors_instead_of_choosing_a_favorable_result(tmp_path):
    sample = prepared_sample(tmp_path)
    output = tmp_path / 'out'
    output.mkdir()
    benchmark.write_json(output / 'one.json', export_document(sample))
    benchmark.write_json(output / 'two.json', export_document(sample))
    record = benchmark.collect_records([sample], output, 'missing')[0]
    assert record['status'] == 'error'
    assert record['asr_status'] == 'error'
    assert 'Multiple exports' in record['error']


def test_runner_invokes_one_real_cli_queue_per_system_and_keeps_failures(tmp_path, monkeypatch):
    samples = [prepared_sample(tmp_path, key) for key in ('a', 'b')]
    manifest = {'schema_version': 1, 'provenance': {'selection': {'seed': 20261210}},
                'samples': [dict(id=s['id'], audio=s['audio_path'].name, reference_text=s['reference_text'],
                                 target=s['target'], speaker='JP_S001', context_id=0,
                                 utterance_onset=0.2, audio_info={'sha256': s['audio_sha256']}) for s in samples]}
    manifest_path = tmp_path / 'manifest.json'
    benchmark.write_json(manifest_path, manifest)
    calls = []

    def invoke(arguments, logfile, timeout_seconds):
        calls.append(arguments)
        assert arguments[0] == 'run'
        output = Path(arguments[arguments.index('--output-dir') + 1])
        benchmark.write_json(output / 'a.json', export_document(samples[0]))
        retained_report(output, samples[1], raw={'text': '二字'})
        return {'command': ['python', '-m', 'asr2rpp.cli', *arguments], 'returncode': 1,
                'timed_out': False, 'elapsed_seconds': 0.1, 'log': str(logfile)}

    monkeypatch.setattr(benchmark, 'invoke_cli', invoke)
    monkeypatch.setattr(benchmark, 'require_existing_vad', lambda _: {'sha256': 'vad-hash'})
    monkeypatch.setattr(benchmark, 'ffmpeg_binary', lambda _: '/installed/ffmpeg')
    monkeypatch.setattr(benchmark, 'source_metadata', lambda: {'test': True})
    paths = benchmark.run(manifest_path, tmp_path / 'runs')
    assert len(calls) == len(paths) == 3
    for path in paths:
        result = benchmark.read_json(path)
        assert len(result['records']) == 2
        assert result['metadata']['counts'] == {'ok': 1, 'error': 1}
        assert result['metadata']['asr_counts'] == {'ok': 2}
        assert result['metadata']['reference_sent_to_inference'] is False
        assert result['metadata']['installation'] is None
        assert result['metadata']['executed_models']['asr']['sha256'] == 'model-hash'
        assert result['metadata']['runtimes']['asr']['sha256'] == 'runtime-hash'
        from asr2rpp.quality import score_quality
        score = score_quality(manifest, result, bootstrap_samples=0)
        assert score['sample_count'] == 2
        assert score['prediction_status']['error_count'] == 1
        assert score['asr_status']['ok_count'] == 2
    for arguments in calls:
        assert arguments[1:3] == [str(s['audio_path']) for s in samples]
        assert 'REFERENCE_SECRET' not in ' '.join(arguments)
        assert 'TARGET_SECRET' not in ' '.join(arguments)
    with pytest.raises(FileExistsError):
        benchmark.run(manifest_path, tmp_path / 'runs')
