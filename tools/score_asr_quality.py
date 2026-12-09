"""Score saved ASR predictions without rerunning models or reading audio.

Example:
    python tools/score_asr_quality.py manifest.json anime.json aligned.json cohere.json --output scores.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from asr2rpp.quality import DEFAULT_SEED, compare_quality


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'duplicate JSON object key: {key}')
        result[key] = value
    return result


def read_json(path: Path):
    with path.open(encoding='utf-8') as stream:
        return json.load(stream, object_pairs_hook=_unique_keys)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('predictions', type=Path, nargs='+', help='one JSON file per uniquely named system')
    parser.add_argument('--output', type=Path, help='save JSON here; default: standard output')
    parser.add_argument('--bootstrap-samples', type=int, default=1000, help='speaker bootstrap draws; 0 disables intervals')
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    try:
        report = compare_quality(read_json(args.manifest), [read_json(path) for path in args.predictions],
                                 bootstrap_samples=args.bootstrap_samples, seed=args.seed)
        report['input_files'] = {'manifest': str(args.manifest),
                                 'predictions': [str(path) for path in args.predictions]}
        serialized = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
        if args.output is None:
            sys.stdout.write(serialized)
        else:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(serialized, encoding='utf-8')
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
