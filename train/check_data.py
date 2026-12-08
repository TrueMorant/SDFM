"""Check manifests and the first-20 dark-frame selection without creating caches."""

import argparse

from datasets.dark_frames import DarkFrames
from datasets.raw_io import FrameStore
from utils.runtime import load_config, read_manifest, relative_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-f', '--config', default='configs/standard.yml')
    args = parser.parse_args()
    config = load_config(args.config)
    root = relative_path(config['paths']['data'])
    failures = []
    checks = [('train', config['paths']['train_manifest'])]
    checks += [('eval', value) for value in config['paths']['eval_manifests']]
    rows = []
    for kind, path in checks:
        records = read_manifest(relative_path(path))
        rows.extend((kind, row) for row in records)
        for row in records:
            for key in ('long', 'short'):
                if key in row and not relative_path(row[key], root).is_file():
                    failures.append(row[key])
        print(f'{kind}: {len(records)} records in {path}')
    try:
        dark = DarkFrames(relative_path(config['paths']['dark']), FrameStore(), count=20)
        print(f'{len(dark.isos)} dark ISOs; exactly 20 selected files per ISO')
        for kind, row in rows:
            if kind == 'eval' and int(row['iso']) not in dark.paths:
                failures.append(f"same-ISO reference missing: ISO{row['iso']}")
    except (FileNotFoundError, ValueError) as error:
        failures.append(str(error))
    if failures:
        for message in sorted(set(failures))[:12]:
            print(f'MISSING: {message}')
        raise SystemExit(f'Data check failed: {len(failures)} missing paths/requirements. No cache was created.')
    print('Data check passed. RAW decoding and dimensions are checked when reading samples.')


if __name__ == '__main__':
    main()
