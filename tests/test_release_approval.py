"""Release publication requires approved evidence and exact package provenance."""
from copy import deepcopy
import pytest
from tools.publish_release import verify_approval, verify_ci_artifact


def fixtures():
    package=dict(artifact_id=12,run_id=34,sha256='a'*64)
    approval=dict(schema_version=1,tag='v0.3.0',source_commit='b'*40,
                  packages=dict(windows=package,macos=deepcopy(package)))
    validation=dict(passed=True,validation_mode='frozen-package',package_commit='b'*40,
                    package_sha256='a'*64,source_unchanged=True,
                    cases={str(i):dict(passed=True,exports=dict(passed=True)) for i in range(20)})
    return approval,validation


def test_exact_frozen_matrix_required():
    a,v=fixtures();assert verify_approval(a,v)==a['source_commit']


@pytest.mark.parametrize('key,value', [('passed',False),('validation_mode','source-with-native-binaries'),
    ('source_unchanged',False),('package_sha256','c'*64),('package_commit','d'*40),('cases',{})])
def test_incomplete_or_wrong_package_cannot_publish(key,value):
    a,v=fixtures();v[key]=value
    with pytest.raises(ValueError):verify_approval(a,v)


def test_boolean_schema_is_not_a_version():
    a,v=fixtures();a['schema_version']=True
    with pytest.raises(ValueError):verify_approval(a,v)


def versioned_fixtures():
    a, v = fixtures()
    ids = ['model-' + str(i) for i in range(21)]
    a.update(schema_version=2, tag='v0.4.0', expected_model_ids=ids)
    v.update(package_version='0.4.0', platform='windows', physical_hardware=True,
             hardware='Physical Windows Vulkan acceptance computer',
             cases={model_id: dict(passed=True, exports=dict(passed=True)) for model_id in ids},
             definition_hashes={model_id: 'e' * 64 for model_id in ids})
    return a, v


def test_versioned_catalog_is_not_fixed_to_twenty_models():
    a, v = versioned_fixtures()
    assert verify_approval(a, v) == a['source_commit']


@pytest.mark.parametrize('key,value', [
    ('package_version', '0.3.0'), ('package_version', None),
    ('platform', 'linux'), ('physical_hardware', False), ('physical_hardware', 1),
    ('hardware', ''), ('hardware', None), ('definition_hashes', {}),
    ('package_commit', 'd' * 40), ('package_sha256', 'd' * 64),
    ('passed', False), ('validation_mode', 'source-with-native-binaries'),
    ('source_unchanged', False),
])
def test_versioned_evidence_rejects_stale_or_unverified_metadata(key, value):
    a, v = versioned_fixtures()
    v[key] = value
    with pytest.raises(ValueError):
        verify_approval(a, v)


@pytest.mark.parametrize('field', ['cases', 'definition_hashes'])
@pytest.mark.parametrize('change', ['missing', 'extra', 'replacement'])
def test_versioned_evidence_requires_exact_catalog_membership(field, change):
    a, v = versioned_fixtures()
    original = v[field]['model-0']
    if change in ('missing', 'replacement'):
        del v[field]['model-0']
    if change in ('extra', 'replacement'):
        v[field]['unexpected-model'] = original
    with pytest.raises(ValueError):
        verify_approval(a, v)


@pytest.mark.parametrize('ids', [[], None, ['model-0', 'model-0'], ['../escape'], [True]])
def test_invalid_approved_catalog_is_rejected(ids):
    a, v = versioned_fixtures()
    a['expected_model_ids'] = ids
    with pytest.raises(ValueError):
        verify_approval(a, v)


@pytest.mark.parametrize('change', ['failed', 'export-failed', 'skip', 'invalid-hash'])
def test_incomplete_versioned_case_is_rejected(change):
    a, v = versioned_fixtures()
    if change == 'failed':
        v['cases']['model-0']['passed'] = False
    elif change == 'export-failed':
        v['cases']['model-0']['exports']['passed'] = False
    elif change == 'skip':
        v['cases']['model-0']['skipped'] = True
    else:
        v['definition_hashes']['model-0'] = 'not-a-sha256'
    with pytest.raises(ValueError):
        verify_approval(a, v)


def test_new_releases_cannot_downgrade_to_legacy_approval():
    a, v = fixtures()
    a['tag'] = 'v0.4.0'
    with pytest.raises(ValueError):
        verify_approval(a, v)


def test_existing_published_approval_and_evidence_remain_compatible():
    import json
    from pathlib import Path
    from tools.publish_release import load_validation
    root = Path(__file__).resolve().parents[1]
    # Historical approval remains independent of any future release-ready.json.
    a = json.loads('''
{
  "schema_version": 1,
  "tag": "v0.3.0",
  "source_commit": "af5dca873ab5d44c779f2c3e079ed81b132cefdb",
  "validation_sha256": "f25f54e5f8ac8e0e38b4e3bf010d7e5c465ef97ff73c2c544d40520e3584ebb2",
  "packages": {
    "windows": {
      "artifact_id": 11125020774,
      "run_id": 36773381932,
      "sha256": "80fc00d07aa0867103881f0317ed5b4a5572119bb5b9048e2892e78546b44219"
    },
    "macos": {
      "artifact_id": 11124753686,
      "run_id": 36773381932,
      "sha256": "8d58b7e41bf7a1b0706d88f036a5f2086a240c9bfe5702b5c46b1e27b22a8285"
    }
  }
}
''')
    path, v = load_validation(a, root)
    assert path.name == 'windows-0.3.0.json'
    assert verify_approval(a, v) == a['source_commit']


def test_versioned_file_is_loaded_and_evidence_hash_is_enforced(tmp_path):
    import hashlib
    import json
    from tools.publish_release import load_validation
    a, v = versioned_fixtures()
    directory = tmp_path / 'docs' / 'validation'
    directory.mkdir(parents=True)
    target = directory / 'windows-0.4.0.json'
    target.write_text(json.dumps(v), encoding='utf-8')
    (directory / 'windows-0.3.0.json').write_text('{}', encoding='utf-8')
    a['validation_sha256'] = hashlib.sha256(target.read_bytes()).hexdigest()
    path, loaded = load_validation(a, tmp_path)
    assert path == target and loaded == v
    target.write_text(json.dumps(dict(v, package_version='0.3.0')), encoding='utf-8')
    with pytest.raises(ValueError, match='changed after approval'):
        load_validation(a, tmp_path)


@pytest.mark.parametrize('tag', ['v0.4.0/../0.3.0', '../0.3.0', '0.4.0', None])
def test_evidence_path_cannot_be_overridden_with_invalid_tag(tag, tmp_path):
    from tools.publish_release import load_validation
    a, _ = versioned_fixtures()
    a['tag'] = tag
    with pytest.raises(ValueError):
        load_validation(a, tmp_path)


@pytest.mark.parametrize('filename', ['windows-0.3.0.json', 'ci-0.5.0.json'])
def test_signed_evidence_stays_lf_with_windows_git_checkout(tmp_path, filename):
    import json
    import shutil
    import subprocess
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    git = shutil.which('git')
    assert git, 'Git is required to verify release-evidence checkout integrity'
    evidence = Path('docs/validation') / filename
    expected = ((json.dumps(ci_fixtures()[1], indent=2) + '\n').encode('utf-8')
                if filename.startswith('ci-') else (root / evidence).read_bytes())
    assert b'\r' not in expected
    (tmp_path / evidence).parent.mkdir(parents=True)
    (tmp_path / evidence).write_bytes(expected)
    (tmp_path / '.gitattributes').write_bytes((root / '.gitattributes').read_bytes())
    def run(*args):
        subprocess.run([git, '-c', 'core.autocrlf=true', *args], cwd=tmp_path,
                       check=True, capture_output=True)
    run('init')
    run('add', '.gitattributes', str(evidence))
    (tmp_path / evidence).unlink()
    run('checkout', '--', str(evidence))
    assert (tmp_path / evidence).read_bytes() == expected


def test_approval_still_rejects_line_ending_change(tmp_path):
    import hashlib
    import json
    from tools.publish_release import load_validation
    approval, validation = versioned_fixtures()
    path = tmp_path / 'docs/validation/windows-0.4.0.json'
    path.parent.mkdir(parents=True)
    original = (json.dumps(validation, indent=2) + '\n').encode('utf-8')
    path.write_bytes(original)
    approval['validation_sha256'] = hashlib.sha256(original).hexdigest()
    load_validation(approval, tmp_path)
    path.write_bytes(original.replace(b'\n', b'\r\n'))
    with pytest.raises(ValueError, match='changed after approval'):
        load_validation(approval, tmp_path)


def ci_fixtures():
    packages = {
        'windows': dict(artifact_id=12, run_id=34, sha256='a' * 64),
        'macos': dict(artifact_id=13, run_id=34, sha256='c' * 64),
    }
    ids = ['anime-whisper', 'cohere-transcribe-2']
    approval = dict(schema_version=3, tag='v0.5.0', source_commit='b' * 40,
                    expected_model_ids=ids, packages=packages)
    validation = dict(passed=True, validation_mode='ci-package',
                      package_commit=approval['source_commit'], package_version='0.5.0',
                      packages=deepcopy(packages), physical_hardware=False,
                      full_catalog_inference=False,
                      definition_hashes={model_id: 'e' * 64 for model_id in ids})
    return approval, validation


def test_ci_approval_does_not_require_or_claim_physical_catalog_inference():
    a, v = ci_fixtures()
    assert 'cases' not in v and 'source_unchanged' not in v
    assert verify_approval(a, v) == a['source_commit']


@pytest.mark.parametrize('key,value', [
    ('passed', False), ('passed', 1), ('validation_mode', 'frozen-package'),
    ('package_commit', 'd' * 40), ('package_version', '0.4.0'),
    ('physical_hardware', True), ('physical_hardware', None), ('physical_hardware', 0),
    ('full_catalog_inference', True), ('full_catalog_inference', None),
    ('full_catalog_inference', 0), ('packages', {}), ('definition_hashes', {}),
])
def test_ci_approval_rejects_stale_or_misleading_evidence(key, value):
    a, v = ci_fixtures()
    v[key] = value
    with pytest.raises(ValueError):
        verify_approval(a, v)


@pytest.mark.parametrize('platform', ['windows', 'macos'])
@pytest.mark.parametrize('field,value', [
    ('artifact_id', 99), ('run_id', 99), ('sha256', 'd' * 64),
])
def test_ci_evidence_identifies_both_exact_approved_archives(platform, field, value):
    a, v = ci_fixtures()
    v['packages'][platform][field] = value
    with pytest.raises(ValueError, match='exact packages'):
        verify_approval(a, v)


@pytest.mark.parametrize('field,value', [
    ('artifact_id', True), ('run_id', 0), ('sha256', 'not-a-sha256'),
])
def test_ci_approval_retains_package_metadata_requirements(field, value):
    a, v = ci_fixtures()
    a['packages']['windows'][field] = value
    v['packages'] = deepcopy(a['packages'])
    with pytest.raises(ValueError):
        verify_approval(a, v)


@pytest.mark.parametrize('ids', [[], None, ['anime-whisper', 'anime-whisper'], ['../escape']])
def test_ci_approval_requires_valid_catalog_ids(ids):
    a, v = ci_fixtures()
    a['expected_model_ids'] = ids
    with pytest.raises(ValueError):
        verify_approval(a, v)


@pytest.mark.parametrize('change', ['missing', 'extra', 'replacement', 'invalid-hash'])
def test_ci_approval_preserves_exact_catalog_definition_hashes(change):
    a, v = ci_fixtures()
    hashes = v['definition_hashes']
    if change in {'missing', 'replacement'}:
        del hashes['cohere-transcribe-2']
    if change in {'extra', 'replacement'}:
        hashes['unexpected-model'] = 'e' * 64
    if change == 'invalid-hash':
        hashes['cohere-transcribe-2'] = 'invalid'
    with pytest.raises(ValueError):
        verify_approval(a, v)


def test_ci_evidence_uses_separate_versioned_file_with_digest(tmp_path):
    import hashlib
    import json
    from tools.publish_release import load_validation
    a, v = ci_fixtures()
    directory = tmp_path / 'docs' / 'validation'
    directory.mkdir(parents=True)
    path = directory / 'ci-0.5.0.json'
    path.write_text(json.dumps(v), encoding='utf-8')
    (directory / 'windows-0.5.0.json').write_text('{}', encoding='utf-8')
    a['validation_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    assert load_validation(a, tmp_path) == (path, v)
    path.write_text(json.dumps(dict(v, package_version='0.4.0')), encoding='utf-8')
    with pytest.raises(ValueError, match='changed after approval'):
        load_validation(a, tmp_path)


def ci_run_fixtures(platform='windows'):
    approval, _ = ci_fixtures()
    record = approval['packages'][platform]
    run = dict(id=record['run_id'], head_sha=approval['source_commit'],
               status='completed', conclusion='success', path='.github/workflows/app.yml',
               head_branch='main', event='push')
    jobs = [dict(name=name, conclusion='success')
            for name in ['test', 'windows', 'macos-arm64', 'linux-native']]
    name = 'Windows-x64' if platform == 'windows' else 'macOS-arm64'
    artifact = dict(id=record['artifact_id'], name=f'ASR2RPP-{name}-{record["run_id"]}',
                    expired=False,
                    workflow_run=dict(id=record['run_id'], head_sha=approval['source_commit']))
    return approval, run, jobs, artifact


@pytest.mark.parametrize('platform', ['windows', 'macos'])
@pytest.mark.parametrize('event', ['push', 'workflow_dispatch'])
def test_live_ci_accepts_successful_main_packages(platform, event):
    a, run, jobs, artifact = ci_run_fixtures(platform)
    run['event'] = event
    assert verify_ci_artifact(a, platform, run, jobs, artifact) is None


@pytest.mark.parametrize('key,value', [
    ('id', 99), ('head_sha', 'd' * 40), ('status', 'in_progress'),
    ('conclusion', 'failure'), ('path', '.github/workflows/other.yml'),
    ('head_branch', 'feature'), ('event', 'pull_request'),
])
def test_live_ci_rejects_wrong_or_unsuccessful_run(key, value):
    a, run, jobs, artifact = ci_run_fixtures()
    run[key] = value
    with pytest.raises(ValueError):
        verify_ci_artifact(a, 'windows', run, jobs, artifact)


@pytest.mark.parametrize('job_name', ['test', 'windows', 'macos-arm64', 'linux-native'])
@pytest.mark.parametrize('state', ['missing', 'failure', 'skipped'])
def test_live_ci_requires_every_application_job(job_name, state):
    a, run, jobs, artifact = ci_run_fixtures()
    if state == 'missing':
        jobs = [job for job in jobs if job['name'] != job_name]
    else:
        next(job for job in jobs if job['name'] == job_name)['conclusion'] = state
    with pytest.raises(ValueError):
        verify_ci_artifact(a, 'windows', run, jobs, artifact)


@pytest.mark.parametrize('key,value', [
    ('id', 99), ('name', 'ASR2RPP-macOS-arm64-34'), ('expired', True),
    ('workflow_run', dict(id=99, head_sha='b' * 40)),
    ('workflow_run', dict(id=34, head_sha='d' * 40)),
])
def test_live_ci_rejects_swapped_or_expired_artifact(key, value):
    a, run, jobs, artifact = ci_run_fixtures()
    artifact[key] = value
    with pytest.raises(ValueError):
        verify_ci_artifact(a, 'windows', run, jobs, artifact)


def test_historical_live_ci_keeps_original_platform_check():
    a, _ = versioned_fixtures()
    run = dict(head_sha=a['source_commit'])
    jobs = [dict(name='windows', conclusion='success')]
    artifact = dict(expired=False, workflow_run=dict(head_sha=a['source_commit']))
    assert verify_ci_artifact(a, 'windows', run, jobs, artifact) is None
    jobs[0]['conclusion'] = 'failure'
    with pytest.raises(ValueError, match='Platform CI job'):
        verify_ci_artifact(a, 'windows', run, jobs, artifact)
