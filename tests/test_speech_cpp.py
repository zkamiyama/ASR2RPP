"""speech.cpp result ownership, native timing, and process lifecycle contracts."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import json
import sys
import threading
import wave

import pytest

from asr2rpp import adapters, speech_cpp, text_requests
from asr2rpp.catalog import Cancelled, Model
from asr2rpp.domain import Result
from asr2rpp.providers import Batch, Request, provider_for


INFO = {
    'architecture': 'cohere-transcribe', 'layout': 1,
    'task': 'recognition', 'sample_rate': 16000,
    'options': [
        {'name': 'language', 'type': 'string', 'choices': ['ja', 'en'], 'default': 'auto'},
        {'name': 'timestamps', 'type': 'bool', 'default': False},
        {'name': 'transcript_mode', 'type': 'string', 'choices': ['verbatim', 'clean'], 'default': 'verbatim'},
    ],
}


def model(**changes):
    value = Model('speech-test', 'speech_cpp', 'asr', {'path': 'weights.gguf'},
        family='cohere-transcribe', capabilities={'timestamps': 'token', 'speakers': False},
        defaults={'language': 'ja'}, execution={'mode': 'offline', 'max_batch_items': 8},
        parameters={'transcript_mode': {'type': 'enum', 'default': 'verbatim', 'values': ['verbatim', 'clean']}})
    return replace(value, **changes)


def native(audio=None):
    # The saved JP_S006_08 output: 箸 has no independent timed boundary.
    record = {'text': '箸が長いです。', 'stop': 'complete', 'languages': ['ja'],
        'segments': [{'start': .48, 'end': 1.28, 'text': '箸が長いです。'}],
        'tokens': [
            {'start': .48, 'end': .56, 'text': '箸が'},
            {'start': .56, 'end': .88, 'text': '長'},
            {'start': .88, 'end': .96, 'text': 'い'},
            {'start': .96, 'end': 1.28, 'text': 'です。'},
        ]}
    if audio is not None:
        record['file'] = str(Path(audio).resolve())
    return record


def pcm(path, seconds=2, rate=16000):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), 'wb') as handle:
        handle.setparams((1, 2, rate, 0, 'NONE', 'not compressed'))
        handle.writeframes(b'\0\0' * int(rate * seconds))
    return path


def fake_engine(monkeypatch, *, emit=None, info=None):
    calls = []
    monkeypatch.setattr(speech_cpp, 'executable', lambda *args: Path('/native/speech'))
    monkeypatch.setattr(speech_cpp, 'speech_device', lambda binary, requested, cancel: {'vulkan': 'Vulkan0'}.get(requested, requested))

    def run(argv, cancel, progress, log, timeout=7200, *, stdout_path=None):
        calls.append(argv)
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text('native stderr\n', encoding='utf-8')
        if argv[1] == 'info':
            stdout_path.write_text(json.dumps(INFO if info is None else info), encoding='utf-8')
            return
        audio = [Path(arg) for arg in argv if arg.endswith('.wav')]
        if emit:
            return emit(argv, audio, stdout_path, cancel)
        rows = [native(path) for path in audio]
        if '--timestamps=false' in argv:
            for row in rows:
                del row['tokens'], row['segments']
        stdout_path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), encoding='utf-8')
    monkeypatch.setattr(speech_cpp, 'run_process', run)
    return calls


def infer(tmp_path, requests, options=None, selected=None, cancel=None, max_bytes=64 * 1024**2):
    return speech_cpp.infer_many(selected or model(), tmp_path / 'weights.gguf', requests,
        tmp_path / 'work', options or {}, cancel or threading.Event(), lambda _: None, max_bytes)


def test_native_tokens_keep_joined_character_and_seconds():
    raw = native()
    result = speech_cpp.parse_result(raw, duration=2)
    assert result.raw is raw and result.text == raw['text']
    assert [(u.text, u.start, u.end) for u in result.units] == [
        (t['text'], t['start'], t['end']) for t in raw['tokens']]
    assert result.units[0].text == '箸が' and result.units[0].start == .48
    assert all(u.granularity == 'token' and u.method == 'native_interval' and u.joins_previous for u in result.units)
    assert 'no independent boundary' in result.warnings[0]
    assert raw == native()


def test_text_only_preserves_full_text_without_claiming_times():
    raw = {'text': '箸が長いです。\n次の文。', 'stop': 'complete'}
    result = speech_cpp.parse_result(raw, text_only=True)
    assert result.text == raw['text'] and result.raw is raw and result.units == []


def test_silence_has_no_invented_interval():
    result = speech_cpp.parse_result({'text': '', 'stop': 'complete', 'tokens': []})
    assert result.text == '' and result.units == [] and not result.warnings


@pytest.mark.parametrize('change', [
    {'stop': 'model_limit'}, {'stop': 'unknown'}, {'stop': None},
    {'untimed': 'not enough CTC frames'}, {'tokens': None}, {'tokens': []},
    {'text': '箸\ufffd'}, {'text': '箸\x00'}, {'text': '\ud800'},
])
def test_invalid_or_incomplete_native_result_fails(change):
    with pytest.raises(ValueError):
        speech_cpp.parse_result(dict(native(), **change), duration=2)


@pytest.mark.parametrize('change', [
    {'start': True}, {'start': '0.48'}, {'start': -1}, {'end': float('nan')},
    {'end': float('inf')}, {'end': .48}, {'text': ''}, {'text': '\ud800'}, {'text': 'が'},
])
def test_bad_tokens_are_not_coerced_or_repaired(change):
    raw = native()
    raw['tokens'][0].update(change)
    with pytest.raises(ValueError):
        speech_cpp.parse_result(raw, duration=2)


def test_intervals_outside_audio_are_not_clamped():
    with pytest.raises(ValueError, match='duration'):
        speech_cpp.parse_result(native(), duration=1)
    raw = native()
    raw['tokens'][1]['start'] = .1
    with pytest.raises(ValueError, match='order'):
        speech_cpp.parse_result(raw)


@pytest.mark.parametrize('changes', [
    {'architecture': 'different'}, {'task': 'synthesis'}, {'layout': True},
    {'layout': 3}, {'sample_rate': 24000}, {'options': []},
])
def test_wrong_model_metadata_is_rejected(changes):
    with pytest.raises(ValueError):
        speech_cpp.validate_model_info(dict(INFO, **changes), model(), 'ja', 'verbatim')


def test_model_info_checks_types_choices_and_layout_upgrade():
    speech_cpp.validate_model_info(dict(INFO, layout=2), model(), 'ja-JP', 'clean')
    speech_cpp.validate_model_info(INFO, model(), 'auto', 'verbatim')
    for language, mode in [('zz', 'verbatim'), ('ja', 'translate')]:
        with pytest.raises(ValueError):
            speech_cpp.validate_model_info(INFO, model(), language, mode)
    info = deepcopy(INFO)
    info['options'][1]['type'] = 'string'
    with pytest.raises(ValueError, match='timestamps'):
        speech_cpp.validate_model_info(info, model(), 'ja', 'verbatim')


def test_batch_native_output_and_evidence_are_preserved(tmp_path, monkeypatch):
    calls = fake_engine(monkeypatch)
    requests = [Request('one', pcm(tmp_path / '日本語 path' / '一.wav')),
                Request('two', pcm(tmp_path / 'two.wav'))]
    batch = infer(tmp_path, requests, {'device': 'vulkan', 'threads': 3, 'parameters': {'transcript_mode': 'clean'}})
    assert set(batch.results) == {'one', 'two'} and not batch.errors
    assert [c[1] for c in calls] == ['info', 'asr']
    argv = calls[1]
    assert argv[argv.index('--device') + 1] == 'Vulkan0'
    assert argv[argv.index('--threads') + 1] == '3'
    assert argv[argv.index('--transcript-mode') + 1] == 'clean'
    assert '--timestamps' in argv and str(requests[0].audio.resolve()) in argv
    for req in requests:
        folder = tmp_path / 'work' / req.id
        raw = json.loads((folder / 'native.json').read_bytes())
        assert raw == native(req.audio) == json.loads((folder / 'raw.json').read_bytes())
        assert json.loads((folder / 'model-info.json').read_text()) == INFO
        assert json.loads((folder / 'request.json').read_text())['device'] == 'Vulkan0'
        assert (folder / 'engine.log').read_text() == 'native stderr\n'
        assert json.loads((folder / 'normalized.json').read_text())[0]['text'] == '箸が'


def test_text_only_vad_flags_are_owned_by_host(tmp_path, monkeypatch):
    calls = fake_engine(monkeypatch)
    batch = infer(tmp_path, [Request('one', pcm(tmp_path / 'one.wav'))],
                  {'_text_only': True, 'parameters': {'vad': True, 'vad_model': 'host.bin', 'vad_threshold': .5}})
    assert not batch.errors and batch.results['one'].units == []
    assert '--timestamps=false' in calls[1] and 'host.bin' not in calls[1]
    assert batch.results['one'].text == '箸が長いです。'


@pytest.mark.parametrize('options', [
    {'parameters': {'timestamps': False}},
    {'_text_only': True, 'parameters': {'timestamps': True}},
    {'parameters': {'timestamps': 1}}, {'parameters': {'num_beams': 1}},
    {'parameters': {'return_timestamps': True}}, {'parameters': {'session.any': 1}},
    {'parameters': {'transcript_mode': 'translate'}}, {'threads': True}, {'threads': 0},
])
def test_unsupported_or_conflicting_options_fail_before_native(tmp_path, monkeypatch, options):
    calls = fake_engine(monkeypatch)
    with pytest.raises(ValueError):
        infer(tmp_path, [Request('one', pcm(tmp_path / 'one.wav'))], options)
    assert calls == []


def test_duplicate_audio_paths_are_not_ambiguous(tmp_path, monkeypatch):
    calls = fake_engine(monkeypatch)
    audio = pcm(tmp_path / 'same.wav')
    batch = infer(tmp_path, [Request('one', audio), Request('two', audio)])
    assert set(batch.results) == {'one', 'two'} and not batch.errors
    assert [c[1] for c in calls] == ['info', 'asr', 'asr']


def test_batch_count_and_audio_budget_bound_sessions(tmp_path, monkeypatch):
    calls = fake_engine(monkeypatch)
    requests = [Request(f'r{i}', pcm(tmp_path / f'{i}.wav')) for i in range(3)]
    batch = infer(tmp_path, requests, selected=model(execution={'max_batch_items': 2}), max_bytes=10**6)
    assert len(batch.results) == 3 and len(calls) == 3
    calls.clear()
    batch = infer(tmp_path, requests, max_bytes=requests[0].audio.stat().st_size)
    assert len(batch.results) == 3 and len(calls) == 4


def test_command_length_is_bounded(tmp_path, monkeypatch):
    requests = [Request('a', pcm(tmp_path / 'a.wav')), Request('b', pcm(tmp_path / 'b.wav'))]
    base = ['/native/speech', 'asr', 'model.gguf']
    monkeypatch.setattr(speech_cpp, 'MAX_COMMAND_CHARS', len(speech_cpp.subprocess.list2cmdline(base + [str(requests[0].audio.resolve())])) + 1)
    assert list(speech_cpp._chunks(requests, base, 8, 10**6)) == [[requests[0]], [requests[1]]]


def test_bad_input_does_not_drop_other_requests(tmp_path, monkeypatch):
    fake_engine(monkeypatch)
    requests = [Request('good', pcm(tmp_path / 'good.wav')),
                Request('bad', tmp_path / 'absent.wav')]
    batch = infer(tmp_path, requests)
    assert set(batch.results) == {'good'} and set(batch.errors) == {'bad'}


def test_wrong_model_info_stops_before_inference_and_retains_metadata(tmp_path, monkeypatch):
    calls = fake_engine(monkeypatch, info=dict(INFO, architecture='other'))
    batch = infer(tmp_path, [Request('one', pcm(tmp_path / 'one.wav'))])
    assert not batch.results and set(batch.errors) == {'one'}
    assert [c[1] for c in calls] == ['info']
    assert json.loads((tmp_path / 'work/one/model-info.json').read_text())['architecture'] == 'other'


def test_completed_request_survives_timeout_and_trailing_partial_line(tmp_path, monkeypatch):
    def emit(argv, paths, output, cancel):
        output.write_bytes((json.dumps(native(paths[0]), ensure_ascii=False) + '\n').encode() + b'{"file":')
        raise TimeoutError('Engine timeout exceeded')
    fake_engine(monkeypatch, emit=emit)
    batch = infer(tmp_path, [Request('one', pcm(tmp_path / 'one.wav')), Request('two', pcm(tmp_path / 'two.wav'))])
    assert set(batch.results) == {'one'} and set(batch.errors) == {'two'}
    assert 'timeout' in str(batch.errors['two'])
    assert (tmp_path / 'work/two/native.stdout.jsonl').read_bytes().endswith(b'{"file":')


@pytest.mark.parametrize('problem', ['duplicate', 'foreign', 'invalid_json'])
def test_invalid_output_ownership_is_not_assigned_by_order(tmp_path, monkeypatch, problem):
    def emit(argv, paths, output, cancel):
        row = native(paths[0])
        if problem == 'foreign':
            row['file'] = str(tmp_path / 'unrequested.wav')
        line = json.dumps(row, ensure_ascii=False) + '\n'
        output.write_text(line + (line if problem == 'duplicate' else 'not JSON\n' if problem == 'invalid_json' else ''), encoding='utf-8')
    fake_engine(monkeypatch, emit=emit)
    batch = infer(tmp_path, [Request('one', pcm(tmp_path / 'one.wav'))])
    assert not batch.results and set(batch.errors) == {'one'}
    assert (tmp_path / 'work/one/native.stdout.jsonl').is_file()


def test_model_limit_and_untimed_keep_full_raw_text_but_fail_timing(tmp_path, monkeypatch):
    def emit(argv, paths, output, cancel):
        rows = [dict(native(paths[0]), stop='model_limit'), dict(native(paths[1]), untimed='too few frames')]
        output.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), encoding='utf-8')
        raise RuntimeError('speech exited 3')
    fake_engine(monkeypatch, emit=emit)
    batch = infer(tmp_path, [Request('one', pcm(tmp_path / 'one.wav')), Request('two', pcm(tmp_path / 'two.wav'))])
    assert set(batch.errors) == {'one', 'two'} and not batch.results
    for key in ('one', 'two'):
        assert json.loads((tmp_path / 'work' / key / 'raw.json').read_text())['text'] == '箸が長いです。'


def test_cancellation_is_propagated_with_existing_native_evidence(tmp_path, monkeypatch):
    def emit(argv, paths, output, cancel):
        output.write_text(json.dumps(native(paths[0])) + '\n', encoding='utf-8')
        cancel.set()
        raise Cancelled('cancelled')
    fake_engine(monkeypatch, emit=emit)
    with pytest.raises(Cancelled):
        infer(tmp_path, [Request('one', pcm(tmp_path / 'one.wav'))])
    assert (tmp_path / 'work/one/engine.log').is_file()
    assert json.loads((tmp_path / 'work/one/native.stdout.jsonl').read_bytes())['text'] == '箸が長いです。'


def test_single_and_text_request_routing(tmp_path, monkeypatch):
    calls = []
    def run(selected, weights, requests, work, options, *args):
        calls.append(options)
        return Batch({r.id: Result([], {'text': '全文'}, '全文') for r in requests})
    monkeypatch.setattr(speech_cpp, 'infer_many', run)
    selected = model()
    assert provider_for(selected).native_regions is False
    result = adapters.infer(selected, tmp_path / 'w', tmp_path / 'a.wav', tmp_path / 'single', {}, threading.Event(), lambda _: None)
    assert result.text == '全文'
    result = text_requests.infer_text_requests(selected, tmp_path / 'w', [{'id': 'r', 'audio': tmp_path / 'a.wav'}],
        tmp_path / 'text', {}, threading.Event(), lambda _: None)
    assert result['r'].text == '全文' and calls[-1]['_text_only'] is True


def test_generic_vad_keeps_source_gaps_with_speech_text_only(tmp_path, monkeypatch):
    from asr2rpp import region_batch
    from asr2rpp.vad import SpeechWindow
    calls = fake_engine(monkeypatch)
    monkeypatch.setattr(region_batch, 'detect_windows', lambda *a, **kw: ([SpeechWindow(0, 1, 0, 1), SpeechWindow(2, 3, 2, 3)], {}))
    audio = pcm(tmp_path / 'source.wav', seconds=4)
    batch = region_batch.infer_many(model(), tmp_path / 'w', [Request('file', audio)], tmp_path / 'regions',
        {'timing': {'mode': 'vad'}}, threading.Event(), lambda _: None, 10**6)
    assert not batch.errors
    units = batch.results['file'].units
    assert [(u.start, u.end, u.method, u.granularity) for u in units] == [(0, 1, 'vad_segment', 'segment'), (2, 3, 'vad_segment', 'segment')]
    assert '--timestamps=false' in calls[-1]
    assert all(u.text == '箸が長いです。' for u in units)


def test_alignment_request_retains_native_tokens_without_inventing_times(tmp_path, monkeypatch):
    calls = fake_engine(monkeypatch)
    batch = infer(tmp_path, [Request('one', pcm(tmp_path / 'one.wav'))],
        {'alignment_requested': True, 'timing': {'mode': 'alignment'}})
    assert not batch.errors and '--timestamps' in calls[-1]
    assert batch.results['one'].units[0].text == '箸が'
    assert batch.results['one'].units[0].start == .48


def test_stdout_capture_preserves_bytes_and_logs_stderr_separately(tmp_path):
    out, log = tmp_path / 'native.jsonl', tmp_path / 'engine.log'
    progress = []
    code = 'import sys; sys.stdout.buffer.write("箸が\\n".encode()); sys.stdout.flush(); print("native notice", file=sys.stderr)'
    adapters.run_process([sys.executable, '-c', code], threading.Event(), progress.append, log, stdout_path=out)
    assert out.read_bytes() == '箸が\n'.encode()
    assert progress == ['native notice']
    assert log.read_text().splitlines()[1:] == ['native notice']


def test_stdout_capture_cancellation_kills_process(tmp_path):
    cancel = threading.Event()
    code = 'import sys,time; sys.stdout.buffer.write(b"kept\\n"); sys.stdout.flush(); print("cancel now",file=sys.stderr,flush=True); time.sleep(30)'
    with pytest.raises(Cancelled):
        adapters.run_process([sys.executable, '-c', code], cancel, lambda line: cancel.set(),
            tmp_path / 'engine.log', stdout_path=tmp_path / 'native.jsonl')
    assert (tmp_path / 'native.jsonl').read_bytes() == b'kept\n'


def test_stdout_capture_timeout_retains_output_file(tmp_path):
    with pytest.raises(TimeoutError):
        adapters.run_process([sys.executable, '-c', 'import time; time.sleep(30)'], threading.Event(), lambda _: None,
            tmp_path / 'engine.log', timeout=.1, stdout_path=tmp_path / 'native.jsonl')
    assert (tmp_path / 'native.jsonl').is_file()


@pytest.mark.parametrize('problem', ['model_limit', 'untimed'])
def test_long_failure_recovers_all_pcm_with_native_offsets(tmp_path, monkeypatch, problem):
    from asr2rpp.media import wave_info
    def emit(argv, paths, output, cancel):
        rows = []
        for path in paths:
            row = native(path)
            if wave_info(path).duration > 10:
                if problem == 'model_limit':
                    row.update(stop='model_limit', text='あ' * 503)
                else:
                    row['untimed'] = '430 frames of the CTC head are too few'
            rows.append(row)
        output.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
    calls = fake_engine(monkeypatch, emit=emit)
    audio = pcm(tmp_path / 'long.wav', seconds=42)
    batch = infer(tmp_path, [Request('file', audio)])
    assert not batch.errors
    result = batch.results['file']
    assert result.raw['kind'] == 'speech_cpp_bounded_recovery'
    windows = result.raw['windows']
    assert windows[0]['start_frame'] == 0 and windows[-1]['end_frame'] == 42 * 16000
    assert all(a['end_frame'] == b['start_frame'] for a, b in zip(windows, windows[1:]))
    assert all(w['end_frame'] - w['start_frame'] <= 10 * 16000 for w in windows)
    assert result.text == ''.join(w['native']['text'] for w in windows)
    expected = [(t['text'], w['start_frame'] / 16000 + t['start'],
                 w['start_frame'] / 16000 + t['end'])
                for w in windows for t in w['native']['tokens']]
    assert [(u.text, u.start, u.end) for u in result.units] == expected
    folder = tmp_path / 'work/file'
    assert json.loads((folder / 'native.json').read_text(encoding='utf-8'))['stop'] == (
        'model_limit' if problem == 'model_limit' else 'complete')
    manifest = json.loads((folder / 'recovery/recovery.json').read_text(encoding='utf-8'))
    assert manifest['status'] == 'complete' and len(manifest['attempts']) > 1
    assert not list(folder.rglob('*.wav'))
    assert len(calls) > 2


def test_unrecoverable_window_does_not_export_partial_result(tmp_path, monkeypatch):
    def emit(argv, paths, output, cancel):
        rows = [dict(native(p), stop='model_limit') for p in paths]
        output.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
    fake_engine(monkeypatch, emit=emit)
    batch = infer(tmp_path, [Request('file', pcm(tmp_path / 'long.wav', seconds=8))])
    assert not batch.results and 'bounded recovery failed' in str(batch.errors['file'])
    folder = tmp_path / 'work/file'
    assert not (folder / 'normalized.json').exists()
    assert json.loads((folder / 'recovery/recovery.json').read_text())['status'] == 'failed'
    assert not list(folder.rglob('*.wav'))


def test_text_only_model_limit_recovery_does_not_require_native_times(tmp_path, monkeypatch):
    from asr2rpp.media import wave_info
    def emit(argv, paths, output, cancel):
        rows = [dict(native(p), stop='model_limit' if wave_info(p).duration > 5 else 'complete',
                     untimed='not enough frames', tokens=None) for p in paths]
        output.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
    fake_engine(monkeypatch, emit=emit)
    batch = infer(tmp_path, [Request('file', pcm(tmp_path / 'long.wav', seconds=8))],
                  {'_text_only': True})
    assert not batch.errors and batch.results['file'].units == []
    assert batch.results['file'].text == '箸が長いです。' * len(batch.results['file'].raw['windows'])


def test_invalid_native_schema_does_not_trigger_recovery(tmp_path, monkeypatch):
    def emit(argv, paths, output, cancel):
        rows = [dict(native(p), stop='unknown') for p in paths]
        output.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
    calls = fake_engine(monkeypatch, emit=emit)
    batch = infer(tmp_path, [Request('file', pcm(tmp_path / 'long.wav', seconds=8))])
    assert not batch.results and 'file' in batch.errors
    assert len(calls) == 2 and not (tmp_path / 'work/file/recovery').exists()


def test_recovery_near_minimum_does_not_create_tiny_tail(tmp_path):
    from asr2rpp.speech_recovery import _split
    source = pcm(tmp_path / 'short.wav', seconds=4)
    assert _split(source, 0, 64000, 16000, threading.Event()) == [(0, 32000), (32000, 64000)]


def test_reported_24_minute_duration_recovery_exports_rpp(tmp_path, monkeypatch):
    """Simulated native failure on the reported duration, not a model benchmark."""
    from asr2rpp.media import wave_info
    from asr2rpp.rpp_export import write_reference
    from asr2rpp.transcript import group_units
    from asr2rpp.export_timeline import build_timeline
    def emit(argv, paths, output, cancel):
        rows = []
        for p in paths:
            row = native(p)
            if wave_info(p).duration > 20:
                row.update(stop='model_limit', text='あ' * 503,
                           untimed='430 frames of the CTC head are too few for 503 labels with 470 adjacent repeats')
            rows.append(row)
        output.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
    fake_engine(monkeypatch, emit=emit)
    source = pcm(tmp_path / 'recording.wav', seconds=1439.92)
    frames = wave_info(source).frames
    batch = infer(tmp_path, [Request('long', source)])
    assert not batch.errors
    result = batch.results['long']
    windows = result.raw['windows']
    assert windows[0]['start_frame'] == 0 and windows[-1]['end_frame'] == frames
    assert sum(w['end_frame'] - w['start_frame'] for w in windows) == frames
    assert all(a['end_frame'] == b['start_frame'] for a, b in zip(windows, windows[1:]))
    assert all(0 < w['end_frame'] - w['start_frame'] <= 20 * 16000 for w in windows)
    assert result.units[-1].start > 1400
    units = group_units(result.units)
    duration = wave_info(source).duration
    timeline = build_timeline(source, units, 0, 0, False, reference_duration=duration)
    assert timeline['tracks'][0]['clips'][0]['duration_seconds'] == float(duration)
    assert timeline['tracks'][1]['clips'][-1]['source_start_seconds'] > 1400
    output = tmp_path / 'recording.rpp'
    write_reference(output, source, units, 0, 0, False, reference_duration=duration)
    rpp = output.read_text(encoding='utf-8')
    assert 'REAPER_PROJECT' in rpp and 'ORIGINAL' in rpp and source.name in rpp
    assert wave_info(source).frames == frames
