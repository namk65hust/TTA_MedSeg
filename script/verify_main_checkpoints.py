#!/usr/bin/env python3
"""Check the selected main-result artifacts without loading PyTorch pickles."""
import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sha256', action='store_true', help='Read all artifact bytes and verify hashes.')
    parser.add_argument('--require-exact', action='store_true',
                        help='Also fail if an original checkpoint path recorded in a main-run log is missing.')
    args = parser.parse_args()
    manifest = json.loads((ROOT / 'artifacts/main_checkpoints.json').read_text())
    errors = []
    for item in manifest['artifacts']:
        path = ROOT / item['path']
        if not path.is_file():
            errors.append('{}: missing; run git lfs pull'.format(item['path']))
            continue
        if path.stat().st_size != item['size_bytes']:
            errors.append('{}: wrong size (possibly an LFS pointer); run git lfs pull'.format(item['path']))
            continue
        if args.sha256:
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                    digest.update(chunk)
            if digest.hexdigest() != item['sha256']:
                errors.append('{}: SHA-256 mismatch'.format(item['path']))
    for message in errors:
        print('ERROR:', message)
    missing = [item['path'] for item in manifest['missing'] if not (ROOT / item['path']).is_file()]
    print('Selected artifacts: {}; verification errors: {}'.format(len(manifest['artifacts']), len(errors)))
    print('Original paths from main-run logs still missing: {}'.format(len(missing)))
    for path in missing:
        print('  ' + path)
    print('See MAIN_CHECKPOINTS.md for unverified alternatives and reproduction limits.')
    if errors:
        return 1
    if args.require_exact and missing:
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
