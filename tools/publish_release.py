"""Publish exact CI ZIPs with an approved, versioned validation record.

This workflow is activated by release-ready.json, never by a successful build
alone. Schema 3 accepts successful package CI; historical physical-Windows
validation records retain their original schema 1/2 requirements.
"""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import urllib.error
import urllib.parse
import urllib.request
import zipfile

REPOSITORY = 'zkamiyama/ASR2RPP'
API = 'https://api.github.com/repos/' + REPOSITORY
CI_REQUIRED_JOBS = {'test', 'windows', 'macos-arm64', 'linux-native'}


class RedirectWithoutCredentials(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, url):
        redirected = super().redirect_request(request, fp, code, msg, headers, url)
        if redirected and urllib.parse.urlparse(request.full_url).netloc != urllib.parse.urlparse(url).netloc:
            redirected.remove_header('Authorization')
        return redirected


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def approval_version(approval):
    schema = approval.get('schema_version')
    if type(schema) is not int or schema not in (1, 2, 3):
        raise ValueError('Invalid release approval schema')
    tag = approval.get('tag', '')
    if not isinstance(tag, str) or not re.fullmatch(r'v\d+\.\d+\.\d+', tag):
        raise ValueError('Invalid release tag')
    # Schema 1 is retained only for recovery of the already published release.
    # New versions cannot opt out of the versioned evidence/catalog contract.
    if schema == 1 and tag != 'v0.3.0':
        raise ValueError('New releases require approval schema 2 or 3')
    return tag[1:]


def load_validation(approval, root=Path('.')):
    version = approval_version(approval)
    prefix = 'ci-' if approval['schema_version'] == 3 else 'windows-'
    evidence_path = root / 'docs' / 'validation' / (prefix + version + '.json')
    if sha(evidence_path) != approval.get('validation_sha256'):
        raise ValueError('Validation record changed after approval')
    return evidence_path, json.loads(evidence_path.read_text(encoding='utf-8'))


def verify_catalog(approval, validation):
    ids = approval.get('expected_model_ids')
    if (not isinstance(ids, list) or not ids
            or any(not isinstance(model_id, str) or not re.fullmatch(r'[a-z0-9][a-z0-9_-]*', model_id) for model_id in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError('Expected catalog IDs must be nonempty and unique')
    hashes = validation.get('definition_hashes')
    if not isinstance(hashes, dict) or set(hashes) != set(ids):
        raise ValueError('Evidence must cover exactly the approved catalog IDs')
    if any(not isinstance(digest, str) or not re.fullmatch(r'[a-f0-9]{64}', digest)
           for digest in hashes.values()):
        raise ValueError('Missing model definition digest')


def verify_approval(approval, validation):
    version = approval_version(approval)
    commit = approval.get('source_commit', '')
    if not isinstance(commit, str) or not re.fullmatch(r'[a-f0-9]{40}', commit):
        raise ValueError('Invalid source commit')
    packages = approval.get('packages', {})
    if not isinstance(packages, dict) or set(packages) != {'windows', 'macos'}:
        raise ValueError('Both platform packages are required')
    for package in packages.values():
        if not isinstance(package, dict) or any(
                type(package.get(key)) is not int or package[key] <= 0
                for key in ('artifact_id', 'run_id')):
            raise ValueError('Invalid CI artifact/run ID')
        digest = package.get('sha256', '')
        if not isinstance(digest, str) or not re.fullmatch(r'[a-f0-9]{64}', digest):
            raise ValueError('Missing archive digest')
    if approval['schema_version'] == 3:
        if validation.get('passed') is not True or validation.get('validation_mode') != 'ci-package':
            raise ValueError('Successful package CI evidence is required')
        if validation.get('package_commit') != commit or validation.get('package_version') != version:
            raise ValueError('CI evidence belongs to a different source or release version')
        if validation.get('packages') != packages:
            raise ValueError('CI evidence does not describe these exact packages')
        if (validation.get('physical_hardware') is not False
                or validation.get('full_catalog_inference') is not False):
            raise ValueError('CI evidence must not claim physical or full-catalog inference validation')
        verify_catalog(approval, validation)
        return commit
    if validation.get('passed') is not True or validation.get('validation_mode') != 'frozen-package':
        raise ValueError('Physical Windows frozen-package validation is required')
    if validation.get('package_commit') != commit or validation.get('package_sha256') != packages['windows']['sha256']:
        raise ValueError('Windows validation does not describe this exact package')
    cases = validation.get('cases', {})
    if not isinstance(cases, dict) or not cases or not all(
            isinstance(case, dict) and case.get('passed') is True
            and isinstance(case.get('exports'), dict) and case['exports'].get('passed') is True
            and case.get('skipped', False) is False for case in cases.values()):
        raise ValueError('All catalog cases and exporters must pass without skips')
    if validation.get('source_unchanged') is not True:
        raise ValueError('Source integrity was not verified')
    if approval['schema_version'] == 1:
        if len(cases) != 20:
            raise ValueError('All 20 legacy catalog cases and exporters must pass')
    else:
        if validation.get('package_version') != version:
            raise ValueError('Windows evidence belongs to a different release version')
        if (validation.get('platform') != 'windows' or validation.get('physical_hardware') is not True
                or not isinstance(validation.get('hardware'), str) or not validation['hardware'].strip()):
            raise ValueError('Explicit physical Windows hardware evidence is required')
        verify_catalog(approval, validation)
        if set(cases) != set(approval['expected_model_ids']):
            raise ValueError('Evidence must cover exactly the approved catalog IDs')
    return commit


def verify_ci_artifact(approval, key, run, jobs, artifact):
    """Check live GitHub provenance before downloading an approved archive."""
    record = approval['packages'][key]
    commit = approval['source_commit']
    if run.get('head_sha') != commit:
        raise ValueError('CI source commit mismatch')
    required_job = 'windows' if key == 'windows' else 'macos-arm64'
    if not any(j['name'] == required_job and j.get('conclusion') == 'success' for j in jobs):
        raise ValueError('Platform CI job did not pass')
    if artifact.get('expired') or artifact.get('workflow_run', {}).get('head_sha') != commit:
        raise ValueError('Expired or mismatched artifact')
    if approval['schema_version'] == 3:
        if (run.get('id') != record['run_id'] or run.get('status') != 'completed'
                or run.get('conclusion') != 'success'):
            raise ValueError('The approved CI run must have completed successfully')
        if (run.get('path') != '.github/workflows/app.yml'
                or run.get('head_branch') != 'main'
                or run.get('event') not in {'push', 'workflow_dispatch'}):
            raise ValueError('Release CI must build main with the application workflow')
        passed_jobs = {j['name'] for j in jobs if j.get('conclusion') == 'success'}
        if not CI_REQUIRED_JOBS <= passed_jobs:
            raise ValueError('All required application CI jobs must pass')
        platform = 'Windows-x64' if key == 'windows' else 'macOS-arm64'
        if (artifact.get('id') != record['artifact_id']
                or artifact.get('workflow_run', {}).get('id') != record['run_id']
                or artifact.get('name') != f'ASR2RPP-{platform}-{record["run_id"]}'):
            raise ValueError('Artifact does not belong to the approved platform CI run')


def main():
    if os.environ.get('GITHUB_REPOSITORY') != REPOSITORY:
        raise ValueError('Publication is restricted to the project repository')
    token = os.environ['GITHUB_TOKEN']
    opener = urllib.request.build_opener(RedirectWithoutCredentials())

    def request(url, *, method='GET', data=None, content_type='application/json'):
        payload = json.dumps(data).encode() if data is not None and content_type == 'application/json' else data
        req = urllib.request.Request(url, data=payload, method=method, headers={
            'Authorization': 'Bearer ' + token, 'Accept': 'application/vnd.github+json',
            'X-GitHub-Api-Version': '2022-11-28', 'Content-Type': content_type,
            'User-Agent': 'ASR2RPP-release-verifier'})
        with opener.open(req, timeout=600) as response:
            return json.load(response)

    approval = json.loads(Path('release-ready.json').read_text(encoding='utf-8'))
    evidence_path, validation = load_validation(approval)
    commit = verify_approval(approval, validation)
    output = Path('release-files')
    output.mkdir(exist_ok=False)
    files = []
    for key, record in approval['packages'].items():
        run = request(f'{API}/actions/runs/{record["run_id"]}')
        jobs = request(f'{API}/actions/runs/{record["run_id"]}/jobs?per_page=100')['jobs']
        artifact = request(f'{API}/actions/artifacts/{record["artifact_id"]}')
        verify_ci_artifact(approval, key, run, jobs, artifact)
        name = 'ASR2RPP-Windows-x64.zip' if key == 'windows' else 'ASR2RPP-macOS-arm64.zip'
        wrapper = output/(key+'-artifact.zip')
        req = urllib.request.Request(artifact['archive_download_url'], headers={'Authorization': 'Bearer '+token})
        with opener.open(req, timeout=300) as response, wrapper.open('xb') as target:
            shutil.copyfileobj(response, target, 1024**2)
        if artifact.get('digest') and artifact['digest'] != 'sha256:' + sha(wrapper):
            raise ValueError('GitHub artifact digest mismatch')
        archive = output/name
        with zipfile.ZipFile(wrapper) as z:
            matches = [n for n in z.namelist() if PurePosixPath(n).name == name and '..' not in PurePosixPath(n).parts]
            if len(matches) != 1:
                raise ValueError('Missing or ambiguous release archive')
            with z.open(matches[0]) as source, archive.open('xb') as target:
                shutil.copyfileobj(source, target, 1024**2)
        wrapper.unlink()
        if sha(archive) != record['sha256']:
            raise ValueError('Archive differs from approved, tested bytes')
        with zipfile.ZipFile(archive) as z:
            if z.testzip() is not None:
                raise ValueError('Corrupt release ZIP')
            prefix = 'ASR2RPP' if key == 'windows' else 'ASR2RPP.app/Contents/Resources'
            metadata = json.loads(z.read(prefix+'/version.json'))
            if metadata['commit'] != commit or metadata['version'] != approval['tag'][1:]:
                raise ValueError('Packaged application provenance mismatch')
            if metadata.get('output_formats') != ['rpp','otio','json']:
                raise ValueError('Output formats missing')
            for name_in_zip in z.namelist():
                lower = name_in_zip.lower()
                if Path(lower).suffix in {'.ttf','.otf','.ttc','.woff','.woff2'}:
                    raise ValueError('Unexpected font in package')
                if any(p in lower for p in ('cublas','cudnn','cudart','ggml-cuda','ctranslate2.dll')):
                    raise ValueError('Forbidden GPU dependency in package')
            if key == 'windows' or approval['schema_version'] == 3:
                hashes = {Path(n).stem: hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()
                          if n.startswith(prefix+'/models/') and n.endswith('.toml')}
                if hashes != validation['definition_hashes']:
                    raise ValueError('Shipped TOMLs differ from the verified catalog')
        files.append(archive)
    checksum = output/'SHA256SUMS.txt'
    checksum.write_text(''.join(sha(f)+'  '+f.name+'\n' for f in files), encoding='utf-8')
    evidence = output/('VALIDATION-CI.json' if approval['schema_version'] == 3 else 'VALIDATION-Windows.json')
    shutil.copy2(evidence_path, evidence)
    files.extend([checksum, evidence])
    try:
        release = request(API+'/releases/tags/'+approval['tag'])
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            raise
        release = request(API+'/releases', method='POST', data=dict(
            tag_name=approval['tag'], target_commitish=commit,
            name='ASR2RPP '+approval['tag'][1:], draft=True, prerelease=False,
            body=Path('docs/release-notes.md').read_text(encoding='utf-8')))
    assets = {v['name']: v for v in release.get('assets', [])}
    for file in files:
        expected = 'sha256:' + sha(file)
        if file.name in assets:
            if assets[file.name].get('digest') != expected:
                raise ValueError('Refusing to replace a different existing release asset: '+file.name)
            continue
        if not release['draft']:
            raise ValueError('Refusing to change a published release')
        url = release['upload_url'].split('{')[0]+'?'+urllib.parse.urlencode({'name':file.name})
        asset = request(url, method='POST', data=file.read_bytes(), content_type='application/octet-stream')
        if asset.get('digest') != expected or asset['size'] != file.stat().st_size:
            raise ValueError('Uploaded release asset failed verification')
    if release['draft']:
        release = request(release['url'], method='PATCH', data=dict(draft=False, prerelease=False, make_latest='true'))
    print(release['html_url'])


if __name__ == '__main__':
    main()
