"""A restored CI samples directory must not block a fresh Git checkout."""
from pathlib import Path
import pytest
from tools.build_native import preserve_restored_samples


@pytest.mark.parametrize('ci,reuse,git_exists,expect_move', [
    ('true', '1', False, True),
    ('true', '1', True, False),
    ('false', '1', False, False),
    ('true', '0', False, False),
])
def test_ci_samples_preserved_without_force_or_deletion(tmp_path, monkeypatch, ci, reuse, git_exists, expect_move):
    source = tmp_path / 'native-source'
    samples = source / 'samples'
    samples.mkdir(parents=True)
    (samples / 'jfk.mp3').write_bytes(b'cached public fixture')
    if git_exists:
        (source / '.git').mkdir()
    monkeypatch.setenv('GITHUB_ACTIONS', ci)
    monkeypatch.setenv('ASR2RPP_REUSE_VERIFIED_NATIVE', reuse)
    backup = preserve_restored_samples(source)
    assert (backup is not None) == expect_move
    target = backup / 'samples' if expect_move else samples
    assert (target / 'jfk.mp3').read_bytes() == b'cached public fixture'
    assert samples.exists() != expect_move
    if expect_move:
        assert preserve_restored_samples(source) is None


def test_native_component_licenses_keep_version_suffix_and_notices(tmp_path):
    from tools.build_native import copy_licenses
    source, target = tmp_path / 'source', tmp_path / 'licenses'
    component = source / 'src/community_models/nemotron_transcribe'
    component.mkdir(parents=True)
    for name in ('LICENSE.apache-2.0', 'THIRD_PARTY_NOTICES.md', 'LICENSE'):
        (component / name).write_text(name)
    (source / 'build').mkdir(); (source / 'build/LICENSE').write_text('exclude')
    (source / '.git').mkdir(); (source / '.git/LICENSE').write_text('exclude')
    copy_licenses(source, target)
    for name in ('LICENSE.apache-2.0', 'THIRD_PARTY_NOTICES.md', 'LICENSE'):
        assert (target / component.relative_to(source) / name).read_text() == name
    assert not (target / 'build').exists() and not (target / '.git').exists()


@pytest.fixture
def declared_native_patch(tmp_path, monkeypatch):
    import hashlib
    import subprocess
    from tools import build_native as builder
    source = tmp_path/'source'
    source.mkdir()
    subprocess.run(['git', 'init', '-q', str(source)], check=True)
    subprocess.run(['git', 'config', 'core.autocrlf', 'false'], cwd=source, check=True)
    (source/'words.cpp').write_text('first\nsecond\n', encoding='utf-8', newline='\n')
    subprocess.run(['git', 'add', 'words.cpp'], cwd=source, check=True)
    subprocess.run(['git', '-c', 'user.name=Native Test', '-c', 'user.email=native@example.invalid',
                    '-c', 'commit.gpgsign=false', 'commit', '-qm', 'base'], cwd=source, check=True)
    patch = tmp_path/'fix.patch'
    patch.write_text('--- a/words.cpp\n+++ b/words.cpp\n@@ -1,2 +1,2 @@\n first\n-second\n+fixed\n', encoding='utf-8', newline='\n')
    entry = {'path': 'fix.patch', 'sha256': hashlib.sha256(patch.read_bytes()).hexdigest()}
    monkeypatch.setattr(builder, 'ROOT', tmp_path)
    monkeypatch.setattr(builder, 'LOCK', {'example': {'patches': [entry]}})
    return builder, source, patch


@pytest.mark.parametrize('autocrlf', [False, True])
def test_native_patch_is_verified_and_repeated_builds_are_idempotent(declared_native_patch, autocrlf):
    import subprocess
    builder, source, patch = declared_native_patch
    if autocrlf:
        subprocess.run(['git', 'config', 'core.autocrlf', 'true'], cwd=source, check=True)
        (source/'words.cpp').write_bytes(b'first\r\nsecond\r\n')
        assert b'\r\n' in (source/'words.cpp').read_bytes()
    base = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=source)
    specs = builder.patches_for('example')
    result = builder.apply_source_patches(source, specs)
    assert isinstance(result, str) and len(result) == 64
    assert (source/'words.cpp').read_text() == 'first\nfixed\n'
    assert builder.apply_source_patches(source, specs) == result
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=source) == base
    assert not subprocess.check_output(['git', 'diff', '--cached'], cwd=source)
    patch.write_text(patch.read_text().replace('+fixed', '+other'), encoding='utf-8', newline='\n')
    with pytest.raises(ValueError, match='patch checksum mismatch'):
        builder.patches_for('example')


@pytest.mark.parametrize('change', ['unstaged', 'staged', 'untracked'])
def test_native_patch_refuses_unrelated_source_changes(declared_native_patch, change):
    import subprocess
    builder, source, _ = declared_native_patch
    path = source/('new.cpp' if change == 'untracked' else 'words.cpp')
    path.write_text('keep my work\n')
    if change == 'staged':
        subprocess.run(['git', 'add', 'words.cpp'], cwd=source, check=True)
    with pytest.raises(RuntimeError, match='Native source'):
        builder.apply_source_patches(source, builder.patches_for('example'))
    assert path.read_text() == 'keep my work\n'


def test_unpatched_native_sources_keep_untracked_ci_fixtures(declared_native_patch):
    builder, source, _ = declared_native_patch
    samples = source/'samples'
    samples.mkdir()
    sample = samples/'smoke.wav'
    sample.write_bytes(b'CI audio fixture')
    assert builder.apply_source_patches(source, []) is None
    assert sample.read_bytes() == b'CI audio fixture'


@pytest.mark.parametrize('platform,os_name,backend,suffix', [
    ('linux', 'posix', 'cpu', ''), ('win32', 'nt', 'vulkan', '.exe'), ('darwin', 'posix', 'metal', ''),
])
def test_speech_build_uses_cli_target_output_name_and_verified_cache(tmp_path, monkeypatch, platform, os_name, backend, suffix):
    import hashlib
    import json
    import os
    from types import SimpleNamespace
    from tools import build_native as builder
    work, engines = tmp_path/'work', tmp_path/'engines'
    source = work/'speech_cpp'
    source.mkdir(parents=True)
    for name in ('LICENSE', 'ggml/LICENSE', 'vendor/cpp-httplib/LICENSE', 'vendor/miniaudio/LICENSE'):
        path = source/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('component notice')
    calls = []
    def run(*args, cwd=None):
        calls.append(tuple(map(str, args)))
        if args[:2] == ('cmake', '--build'):
            output = Path(args[2])
            output.mkdir(parents=True, exist_ok=True)
            (output/('speech' + suffix)).write_bytes(b'native executable')
    def check_output(args, **kwargs):
        if args[:3] == ['git', 'diff', '--name-only']:
            return ''
        if args[:3] == ['git', 'submodule', 'status']:
            return ' ' + 'a'*40 + ' ggml (pinned)\n'
        if args[-1] == '--version':
            return 'speech.cpp 0.15.0, C API 4.6\n'
        if args[-2:] == ['devices', '--json']:
            return '{"devices":[{"name":"CPU","kind":"cpu"}]}\n'
        raise AssertionError(args)
    monkeypatch.setattr(builder, 'WORK', work)
    monkeypatch.setattr(builder, 'ENGINES', engines)
    monkeypatch.setattr(builder, 'os', SimpleNamespace(name=os_name, getenv=os.getenv, environ=os.environ))
    monkeypatch.setattr(builder, 'sys', SimpleNamespace(platform=platform))
    monkeypatch.setattr(builder, 'recipe_digest', lambda: 'test-recipe')
    monkeypatch.setattr(builder, 'apply_source_patches', lambda source, patches: 'b'*64)
    monkeypatch.setattr(builder, 'run', run)
    monkeypatch.setattr(builder.subprocess, 'run', lambda *a, **k: SimpleNamespace(returncode=0))
    monkeypatch.setattr(builder.subprocess, 'check_output', check_output)
    builder.build('speech_cpp', backend)
    build = next(call for call in calls if call[:2] == ('cmake', '--build'))
    assert build[build.index('--target') + 1] == 'speech-cli'
    configure = next(call for call in calls if call[:2] == ('cmake', '-S'))
    assert '-DSPEECH_INSTALLED_GGML=OFF' in configure
    assert '-DBUILD_SHARED_LIBS=OFF' in configure and '-DGGML_OPENMP=OFF' in configure
    assert not any('WHISPER_' in arg or 'AUDIOCPP_' in arg or 'SPEECH_WASM_FAMILIES' in arg for arg in configure)
    if os_name == 'nt':
        assert '-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded' in configure
    assert any(call[:4] == ('git', 'submodule', 'update', '--init') for call in calls)
    pack = engines/('speech_cpp-' + backend)
    manifest = json.loads((pack/'build-manifest.json').read_text())
    assert manifest['executable'] == 'speech' + suffix
    assert manifest['submodules'] == {'ggml': 'a'*40}
    assert manifest['upstream_modified'] is True
    assert manifest['upstream_diff_sha256'] == 'b'*64
    assert manifest['patches'] == builder.patches_for('speech_cpp')
    for patch in manifest['patches']:
        assert manifest['files']['patches/' + Path(patch['path']).name] == patch['sha256']
    assert manifest['files']['speech' + suffix] == hashlib.sha256(b'native executable').hexdigest()
    for name in ('LICENSE', 'ggml/LICENSE', 'vendor/cpp-httplib/LICENSE', 'vendor/miniaudio/LICENSE'):
        assert 'licenses/' + name in manifest['files']
    monkeypatch.setenv('ASR2RPP_REUSE_VERIFIED_NATIVE', '1')
    calls.clear()
    builder.build('speech_cpp', backend)
    assert not calls
    manifest['patches'][0]['sha256'] = '0'*64
    (pack/'build-manifest.json').write_text(json.dumps(manifest))
    builder.build('speech_cpp', backend)
    assert any(call[:2] == ('cmake', '--build') for call in calls)
    calls.clear()
    (pack/('speech' + suffix)).write_bytes(b'changed')
    builder.build('speech_cpp', backend)
    assert any(call[:2] == ('cmake', '--build') for call in calls)
