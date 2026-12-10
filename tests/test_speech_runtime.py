"""Speech provider discovery and shipped-model contracts; no accuracy claims."""
from dataclasses import replace
from pathlib import Path
import json
import threading

import pytest

from asr2rpp import runtime_registry as registry
from asr2rpp.catalog import load_catalog
from asr2rpp.parameter_specs import specs_for


ROOT = Path(__file__).resolve().parents[1]
VERSION = 'speech.cpp 0.15.0, C API 4.6\n'
HELP = 'speech asr MODEL --format json --timestamps --transcript-mode verbatim --device cpu'


@pytest.fixture
def fake_runtime(tmp_path, monkeypatch):
    binary = tmp_path / 'speech'
    binary.write_bytes(b'speech runtime fixture')
    registry._PROBES.clear()
    replies = {('--version',):VERSION, ('asr', '--help'):HELP,
               ('devices', '--json'):json.dumps({'devices':[{'name':'CPU', 'kind':'cpu'}]})}
    monkeypatch.setattr(registry, '_speech_query', lambda path, args, cancel: replies[tuple(args)])
    return binary, replies


def test_shipped_cohere_has_one_model_using_speech_weights():
    models, errors = load_catalog(ROOT / 'models')
    assert not errors
    selected = models['cohere-transcribe-2']
    assert (selected.runtime, selected.family) == ('speech_cpp', 'cohere-transcribe')
    assert selected.source['revision'] == '2216e3e003943341daeebb0bdcd82cf9f749c188'
    filename = 'cohere-transcribe-2.1B-v2.0-Q8_0.gguf'
    assert selected.source['files'] == [filename]
    assert selected.source['sha256'][filename] == '1c4cd29d85424305b0f9b0b16b730a153e36fd0dd80f1e66a0f2f120c31caf7a'
    assert selected.capabilities == {'timestamps':'token', 'speakers':False}
    assert {s['key'] for s in specs_for(selected)} == {'transcript_mode', 'temperature_fallback'}
    assert selected.parameters['temperature_fallback']['default'] is True
    assert [name for name in models if name.startswith('cohere-')] == ['cohere-transcribe-2']
    assert models['anime-whisper'].runtime == 'whisper_cpp'


@pytest.mark.parametrize('changes', [{'task':'align'}, {'family':'qwen3-asr'}, {'sample_rate':48000}])
def test_provider_rejects_contracts_it_does_not_implement(changes):
    models, _ = load_catalog(ROOT / 'models')
    with pytest.raises(ValueError, match='speech_cpp currently supports'):
        replace(models['cohere-transcribe-2'], **changes).validate()


def test_probe_checks_cli_contract_and_records_devices(fake_runtime):
    binary, _ = fake_runtime
    info = registry.probe('speech_cpp', 'cpu', str(binary))
    capability = info['capabilities']
    assert info['binary'] == str(binary)
    assert capability['version'] == VERSION.strip()
    assert capability['loaders']['cohere-transcribe']['devices'] == ['cpu']
    assert capability['loaders']['cohere-transcribe']['tasks'] == {'asr':['offline']}
    assert 'model architecture' in capability['probe_scope']


def test_probe_preserves_downstream_patch_provenance(fake_runtime):
    binary, _ = fake_runtime
    build = {'repository':'nyosegawa/speech.cpp', 'commit':'upstream-pin',
             'patches':[{'path':'native/patches/cohere.patch', 'sha256':'f'*64}],
             'upstream_modified':True, 'upstream_diff_sha256':'e'*64,
             'submodules':{'ggml':'ggml-pin'}, 'cmake_target':'speech-cli',
             'executable':'speech', 'local_only_detail':'omit'}
    (binary.parent / 'build-manifest.json').write_text(json.dumps(build))
    info = registry.probe('speech_cpp', 'cpu', str(binary))
    assert info['build'] == {k:v for k,v in build.items() if k != 'local_only_detail'}


@pytest.mark.parametrize('version', ['unrelated executable', 'speech.cpp 0.14.0, C API 4.5',
                                    'speech.cpp 1.0.0, C API 5.0'])
def test_probe_rejects_unsupported_cli_versions(fake_runtime, version):
    binary, replies = fake_runtime
    replies[('--version',)] = version
    with pytest.raises(ValueError, match='requires speech.cpp'):
        registry.probe('speech_cpp', 'cpu', str(binary))


def test_probe_rejects_missing_timestamp_cli_contract(fake_runtime):
    binary, replies = fake_runtime
    replies[('asr', '--help')] = 'asr --format json --device cpu'
    with pytest.raises(ValueError, match='ASR CLI contract'):
        registry.probe('speech_cpp', 'cpu', str(binary))


@pytest.mark.parametrize('payload', [[], {'devices':None}, {'devices':[]}, {'devices':[{}]},
    {'devices':[{'name':'Vulkan0', 'kind':'gpu'}, {'name':'Vulkan0', 'kind':'gpu'}]}])
def test_invalid_device_lists_fail_closed(fake_runtime, payload):
    binary, replies = fake_runtime
    replies[('devices', '--json')] = json.dumps(payload)
    with pytest.raises(ValueError):
        registry.probe('speech_cpp', 'cpu', str(binary))


def test_explicit_gpu_backend_uses_advertised_name_and_never_cpu(fake_runtime):
    binary, replies = fake_runtime
    # Vulkan is supported on Linux and Windows. The policy under test is the
    # device mapping, independently of the machine running this unit test.
    replies[('devices', '--json')] = json.dumps({'devices':[
        {'name':'CPU', 'kind':'cpu'}, {'name':'Vulkan0', 'kind':'igpu'},
        {'name':'Vulkan1', 'kind':'gpu'}]})
    from unittest.mock import patch
    with patch.object(registry, 'validate_backend', lambda value: None):
        assert registry.speech_device(binary, 'vulkan') == 'Vulkan0'
        assert registry.speech_device(binary, 'cpu') == 'cpu'
        assert registry.speech_device(binary, 'auto') == 'auto'
        with pytest.raises(ValueError, match='no available cuda'):
            registry.speech_device(binary, 'cuda')
    assert registry.probe('speech_cpp', 'cpu', str(binary))['capabilities']['loaders']['cohere-transcribe']['devices'] == ['cpu', 'vulkan']


def test_resolve_finds_speech_in_packaged_runtime(tmp_path, monkeypatch):
    import sys
    import asr2rpp.catalog as catalog
    binary = tmp_path / 'engines' / 'speech_cpp-cpu' / ('speech.exe' if sys.platform == 'win32' else 'speech')
    binary.parent.mkdir(parents=True)
    binary.touch()
    monkeypatch.setattr(catalog, 'package_root', lambda:tmp_path)
    monkeypatch.setattr(registry, '_registered', lambda *args:None)
    assert registry.resolve('speech_cpp', 'cpu') == binary


def test_cancelled_probe_does_not_execute(fake_runtime):
    from asr2rpp.catalog import Cancelled
    binary, _ = fake_runtime
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(Cancelled):
        registry.probe('speech_cpp', 'cpu', str(binary), cancel)
