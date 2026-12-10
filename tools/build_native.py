"""Build native engines in CI. No model weights are bundled in the Windows app."""
import hashlib
import json
import os
import platform
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent
WORK = Path(os.environ['ASR2RPP_NATIVE_WORK']) if os.getenv('ASR2RPP_NATIVE_WORK') else ROOT / 'build' / 'native'
ENGINES = ROOT / 'engines'
LOCK = json.loads((ROOT / 'native/versions.json').read_text(encoding='utf-8'))
SOURCES = {name: (entry['repository'], entry['commit'], entry['target'])
           for name, entry in LOCK.items() if isinstance(entry, dict)}


def patches_for(name):
    """Only the local patches declared and hashed in the native lock may be applied."""
    patches = []
    for entry in LOCK[name].get('patches', []):
        relative = Path(entry['path'])
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Native patch path must be inside the repository')
        path = ROOT / relative
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != entry['sha256']:
            raise ValueError('Native patch checksum mismatch: ' + str(relative))
        patches.append({'path': relative.as_posix(), 'sha256': actual})
    return patches


def apply_source_patches(source, patches):
    """Accept a clean checkout or exactly the declared patch set, never other edits.

    A private Git index computes the expected diff without modifying the real
    index or the working tree. Reusing the same source for CPU/GPU is idempotent.
    """
    diff_args = ['git', 'diff', '--binary', '--no-ext-diff', '--no-textconv', '--no-color',
                 '--no-renames', '--src-prefix=a/', '--dst-prefix=b/']
    staged = subprocess.check_output([*diff_args, '--cached', 'HEAD', '--'], cwd=source)
    if staged:
        raise RuntimeError('Native source has staged changes; use a clean build directory')
    # Cached Whisper sources may carry CI-only sample fixtures. The strict
    # untracked-file guard belongs to patched sources; other engines retain
    # the existing tracked-source check and the fixture-preservation policy.
    if patches:
        untracked = subprocess.check_output(['git', 'ls-files', '--others', '--exclude-standard'], cwd=source)
        if untracked:
            raise RuntimeError('Native source has untracked files; use a clean build directory')
    expected = b''
    if patches:
        with tempfile.TemporaryDirectory(prefix='asr2rpp-native-patch-') as directory:
            environment = dict(os.environ, GIT_INDEX_FILE=str(Path(directory) / 'index'))
            subprocess.run(['git', 'read-tree', 'HEAD'], cwd=source, env=environment, check=True)
            for patch in patches:
                subprocess.run(['git', 'apply', '--cached', '--whitespace=error', str(ROOT / patch['path'])],
                               cwd=source, env=environment, check=True)
            expected = subprocess.check_output([*diff_args, '--cached', 'HEAD', '--'], cwd=source, env=environment)
    actual = subprocess.check_output([*diff_args, 'HEAD', '--'], cwd=source)
    if actual and actual != expected:
        raise RuntimeError('Native source differs from the declared patches; use a clean build directory')
    if not actual:
        for patch in patches:
            run('git', 'apply', '--whitespace=error', ROOT / patch['path'], cwd=source)
    actual = subprocess.check_output([*diff_args, 'HEAD', '--'], cwd=source)
    if actual != expected:
        raise RuntimeError('Native source patch verification failed')
    return hashlib.sha256(actual).hexdigest() if actual else None



def copy_licenses(source, licenses):
    """Retain component notices and licenses such as LICENSE.apache-2.0."""
    licenses.mkdir(parents=True, exist_ok=True)
    for file in source.rglob('*'):
        relative = file.relative_to(source)
        if (file.is_file() and
                file.name.lower().startswith(('license', 'copying', 'notice', 'third_party_notices')) and
                not any(part.startswith('build') or part == '.git' for part in relative.parts)):
            target = licenses / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(file, target)

def recipe_digest():
    paths = [Path(__file__), ROOT/'native/versions.json', ROOT/'native/pcm_plan.h',
             ROOT/'native/whisper_regions.cpp', ROOT/'native/whisper/CMakeLists.txt']
    for name in SOURCES:
        paths.extend(ROOT / entry['path'] for entry in patches_for(name))
    h = hashlib.sha256()
    for path in paths:
        h.update(path.read_bytes())
    for key in ('ASR2RPP_CUDA_ARCHS', 'CMAKE_GENERATOR', 'ASR2RPP_MSVC_TOOLSET', 'MACOSX_DEPLOYMENT_TARGET'):
        h.update((key + '=' + os.getenv(key, '')).encode())
    h.update((sys.platform + '/' + platform.machine()).encode())
    return h.hexdigest()


def run(*args, cwd=None):
    print('+', *map(str, args), flush=True)
    subprocess.run(list(map(str, args)), cwd=cwd, check=True)


def preserve_restored_samples(source: Path):
    """Move CI-only cached fixtures aside before an initial source checkout.

    Cache archives contain samples but not .git. An initial checkout would
    otherwise fail on untracked samples/jfk.mp3. Never force checkout or remove
    a developer's working files; this path requires both explicit CI switches.
    """
    if (os.getenv('GITHUB_ACTIONS') != 'true'
            or os.getenv('ASR2RPP_REUSE_VERIFIED_NATIVE') != '1'
            or (source / '.git').exists()):
        return None
    samples = source / 'samples'
    if not samples.is_dir():
        return None
    backup = Path(tempfile.mkdtemp(prefix=source.name + '-restored-', dir=source.parent))
    shutil.move(str(samples), str(backup / 'samples'))
    print('Preserved restored CI fixtures:', backup, flush=True)
    return backup


def build(name, backend='cpu'):
    allowed = {'cpu', 'metal'} if sys.platform == 'darwin' else {'cpu', 'vulkan'} if os.name == 'nt' else {'cpu', 'vulkan', 'cuda'}
    if backend not in allowed:
        raise ValueError(f'Unsupported packaged backend {backend} on {sys.platform}')
    repo, revision, target = SOURCES[name]
    executable = LOCK[name].get('binary', target)
    patches = patches_for(name)
    extension = recipe_digest()
    destination = ENGINES / (name + '-' + backend)
    required = [executable + ('.exe' if os.name == 'nt' else '')]
    required += ['patches/' + Path(entry['path']).name for entry in patches]
    if name == 'whisper_cpp' and backend == 'cpu':
        required.append('whisper-vad-speech-segments' + ('.exe' if os.name == 'nt' else ''))
    if name == 'audio_cpp' and backend == 'cpu':
        required.append('audiocpp_gguf' + ('.exe' if os.name == 'nt' else ''))
    if name == 'whisper_cpp':
        required.append('asr2rpp-whisper-regions' + ('.exe' if os.name == 'nt' else ''))
    # OPT-IN for CI restored caches only. Normal builds are never skipped.
    manifest = destination / 'build-manifest.json'
    if os.getenv('ASR2RPP_REUSE_VERIFIED_NATIVE') == '1' and manifest.is_file():
        try:
            prior = json.loads(manifest.read_text(encoding='utf-8'))
            reusable = (prior['commit'] == revision and prior['backend'] == backend
                        and prior['repository'] == repo and prior['files']
                        and prior.get('build_recipe_sha256') == extension
                        and prior.get('patches', []) == patches
                        and prior.get('upstream_modified', False) == bool(patches)
                        and (not patches or prior.get('upstream_diff_sha256'))
                        and all(prior['files'].get('patches/' + Path(entry['path']).name) == entry['sha256']
                                for entry in patches)
                        and all(filename in prior['files'] for filename in required))
            for filename, expected in prior['files'].items():
                relative = Path(filename)
                if relative.is_absolute() or '..' in relative.parts:
                    reusable = False
                    break
                file = destination / relative
                if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest() != expected:
                    reusable = False
                    break
            if reusable:
                print('Using manifest-verified cached runtime:', destination, flush=True)
                return
        except (KeyError, ValueError, OSError):
            pass
    source = WORK / name
    source.mkdir(parents=True, exist_ok=True)
    preserve_restored_samples(source)
    run('git', 'init', source)
    if subprocess.run(['git', 'remote', 'get-url', 'origin'], cwd=source, capture_output=True).returncode:
        run('git', 'remote', 'add', 'origin', 'https://github.com/' + repo, cwd=source)
    run('git', 'fetch', '--depth', '1', 'origin', revision, cwd=source)
    run('git', 'checkout', '--detach', 'FETCH_HEAD', cwd=source)
    # At the pinned audio.cpp revision, ggml is vendored. Its only submodule is
    # the optional server frontend (SSH URL), which a standalone CLI does not use.
    if name != 'audio_cpp':
        run('git', 'submodule', 'update', '--init', '--recursive', '--depth', '1', cwd=source)
    submodules = {}
    if name == 'speech_cpp':
        state = subprocess.check_output(['git', 'submodule', 'status', '--recursive'], cwd=source, text=True)
        for line in state.splitlines():
            if not line.startswith(' '):
                raise RuntimeError('speech.cpp submodule does not match its pinned commit: ' + line)
            commit, path, *_ = line.split()
            submodules[path] = commit
        if 'ggml' not in submodules:
            raise RuntimeError('speech.cpp requires its pinned ggml submodule')
    upstream_diff_sha256 = apply_source_patches(source, patches)
    output = source / ('build-' + backend + ('-' + os.environ['ASR2RPP_BUILD_SUFFIX'] if os.getenv('ASR2RPP_BUILD_SUFFIX') else ''))
    vulkan = 'ON' if backend == 'vulkan' else 'OFF'
    cuda = 'ON' if backend == 'cuda' else 'OFF'
    metal = 'ON' if backend == 'metal' else 'OFF'
    flags = ['-DCMAKE_BUILD_TYPE=Release', '-DGGML_NATIVE=OFF', '-DGGML_CCACHE=OFF',
             '-DCMAKE_C_COMPILER_LAUNCHER=', '-DCMAKE_CXX_COMPILER_LAUNCHER=',
             f'-DGGML_CUDA={cuda}', f'-DGGML_METAL={metal}', f'-DGGML_VULKAN={vulkan}']
    if os.name == 'nt':
        # Upstream prompts contain CJK literals. Do not interpret source bytes
        # using the developer machine's ANSI codepage (CP932/CP1252).
        flags += ['-DCMAKE_C_FLAGS=/utf-8', '-DCMAKE_CXX_FLAGS=/utf-8 /EHsc']
    if sys.platform == 'darwin':
        flags += ['-DCMAKE_OSX_ARCHITECTURES=arm64',
                  '-DCMAKE_OSX_DEPLOYMENT_TARGET=' + os.getenv('MACOSX_DEPLOYMENT_TARGET', '14.0'),
                  '-DBUILD_SHARED_LIBS=OFF', '-DGGML_METAL_EMBED_LIBRARY=ON',
                  '-DGGML_OPENMP=OFF', '-DENGINE_ENABLE_OPENMP=OFF']
    if backend == 'cuda':
        flags.append('-DCMAKE_CUDA_ARCHITECTURES=' + os.getenv('ASR2RPP_CUDA_ARCHS', '86;89'))
        if os.name == 'nt' and os.getenv('ASR2RPP_CUDA_HOST_COMPAT') == '1':
            flags.append('-DCMAKE_CUDA_FLAGS=-allow-unsupported-compiler')
    if name == 'audio_cpp':
        flags += ['-DAUDIOCPP_DEPLOYMENT_BUILD=ON',
                  '-DAUDIOCPP_MODEL_SET=custom',
                  '-DAUDIOCPP_MODELS=' + ','.join(LOCK['audio_cpp']['models']),
                  '-DENGINE_ENABLE_NATIVE_CPU=OFF',
                  f'-DENGINE_ENABLE_CUDA={cuda}', f'-DENGINE_ENABLE_VULKAN={vulkan}', f'-DENGINE_ENABLE_METAL={metal}',
                  '-DENGINE_BUILD_TESTS=OFF', '-DENGINE_BUILD_EXAMPLES=OFF',
                  '-DAUDIOCPP_BUILD_SERVER_FRONTENDS=OFF']
    elif name == 'speech_cpp':
        # Non-WASM upstream builds include every family. The CLI links
        # speech-static; disabling shared ggml/OpenMP avoids extra runtime DLLs.
        flags += ['-DSPEECH_INSTALLED_GGML=OFF', '-DBUILD_SHARED_LIBS=OFF', '-DGGML_OPENMP=OFF']
        if os.name == 'nt':
            flags.append('-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded')
    else:
        flags += ['-DWHISPER_BUILD_EXAMPLES=ON', '-DWHISPER_BUILD_TESTS=OFF', '-DWHISPER_BUILD_SERVER=OFF', '-DWHISPER_CURL=OFF']
    if os.name == 'nt' and os.getenv('CMAKE_GENERATOR', '').lower() != 'ninja':
        flags += ['-A', 'x64']
        if os.getenv('ASR2RPP_MSVC_TOOLSET'):
            flags += ['-T', os.environ['ASR2RPP_MSVC_TOOLSET']]
    project = source
    if name == 'whisper_cpp':
        project = ROOT / 'native/whisper'
        flags.append('-DASR2RPP_WHISPER_SOURCE=' + str(source))
    run('cmake', '-S', project, '-B', output, *flags)
    run('cmake', '--build', output, '--config', 'Release', '--target', target, '--parallel', os.getenv('ASR2RPP_BUILD_JOBS', '4'))
    if name == 'whisper_cpp':
        run('cmake', '--build', output, '--config', 'Release', '--target', 'asr2rpp-whisper-regions', '--parallel', os.getenv('ASR2RPP_BUILD_JOBS', '4'))
    if name == 'whisper_cpp' and backend == 'cpu':
        run('cmake', '--build', output, '--config', 'Release', '--target', 'whisper-vad-speech-segments', '--parallel', os.getenv('ASR2RPP_BUILD_JOBS', '4'))
    if name == 'audio_cpp' and backend == 'cpu':
        run('cmake', '--build', output, '--config', 'Release', '--target', 'audiocpp_gguf', '--parallel', os.getenv('ASR2RPP_BUILD_JOBS', '4'))
    destination = ENGINES / (name + '-' + backend)
    destination.mkdir(parents=True, exist_ok=True)
    binary_name = executable + ('.exe' if os.name == 'nt' else '')
    binaries = list(output.rglob(binary_name))
    if not binaries:
        raise RuntimeError('Missing built executable: ' + binary_name)
    binary = binaries[0]
    shutil.copy2(binary, destination / binary.name)
    if name == 'whisper_cpp':
        helper = 'asr2rpp-whisper-regions' + ('.exe' if os.name == 'nt' else '')
        built = list(output.rglob(helper))
        if not built: raise RuntimeError('Missing public API helper')
        shutil.copy2(built[0], destination / helper)
    if name == 'whisper_cpp' and backend == 'cpu':
        vad_name = 'whisper-vad-speech-segments' + ('.exe' if os.name == 'nt' else '')
        vad_binaries = list(output.rglob(vad_name))
        if not vad_binaries:
            raise RuntimeError('Missing built VAD helper: ' + vad_name)
        shutil.copy2(vad_binaries[0], destination / vad_name)
    if name == 'audio_cpp' and backend == 'cpu':
        converter_name = 'audiocpp_gguf' + ('.exe' if os.name == 'nt' else '')
        converters = list(output.rglob(converter_name))
        if not converters:
            raise RuntimeError('Missing built executable: ' + converter_name)
        shutil.copy2(converters[0], destination / converter_name)
    for suffix in ('*.dll', '*.so', '*.so.*', '*.dylib'):
        for library in output.rglob(suffix):
            shutil.copy2(library, destination / library.name)
    copy_licenses(source, destination / 'licenses')
    patch_directory = destination / 'patches'
    if patch_directory.exists():
        shutil.rmtree(patch_directory)
    if patches:
        patch_directory.mkdir()
        for patch in patches:
            shutil.copy2(ROOT / patch['path'], patch_directory / Path(patch['path']).name)
    for filename in ('LICENSE', 'NOTICE', 'THIRD_PARTY_NOTICES.md'):
        if (source / filename).is_file():
            shutil.copy2(source / filename, destination / filename)
    if name == 'audio_cpp' and (source / 'model_specs').exists():
        shutil.copytree(source / 'model_specs', destination / 'model_specs', dirs_exist_ok=True)
    metadata = {'repository': repo, 'commit': revision, 'backend': backend, 'platform': sys.platform, 'architecture': platform.machine(), 'files': {},
                'build_recipe_sha256': extension, 'upstream_modified': bool(patches),
                'patches': patches, 'upstream_diff_sha256': upstream_diff_sha256,
                'cmake_target': target, 'executable': binary_name, 'submodules': submodules,
                'pcm_plan_version': 1 if name == 'whisper_cpp' else None,
                'cuda_architectures': os.getenv('ASR2RPP_CUDA_ARCHS', '86;89') if backend == 'cuda' else None,
                'cmake_flags': flags}
    if name == 'audio_cpp':
        data = subprocess.check_output([str(destination / binary.name), '--list-loaders', '--json'], text=True, encoding='utf-8')
        (destination/'capabilities.json').write_text(data, encoding='utf-8')
    if name == 'speech_cpp':
        version = subprocess.check_output([str(destination / binary.name), '--version'], text=True, encoding='utf-8').strip()
        devices = subprocess.check_output([str(destination / binary.name), 'devices', '--json'], text=True, encoding='utf-8')
        if not isinstance(json.loads(devices).get('devices'), list):
            raise RuntimeError('speech.cpp returned an invalid device inventory')
        (destination/'version.txt').write_text(version + '\n', encoding='utf-8')
        (destination/'devices.json').write_text(devices, encoding='utf-8')
        metadata.update(version=version, families='all (upstream non-WASM default)')
    for file in destination.rglob('*'):
        if file.is_file() and file != destination / 'build-manifest.json':
            metadata['files'][file.relative_to(destination).as_posix()] = hashlib.sha256(file.read_bytes()).hexdigest()
    (destination / 'build-manifest.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    run(destination / binary.name, '--help')


if __name__ == '__main__':
    for spec in sys.argv[1:] or ['whisper_cpp:cpu', 'audio_cpp:cpu', 'speech_cpp:cpu']:
        name, separator, backend = spec.partition(':')
        build(name, backend or 'cpu')
