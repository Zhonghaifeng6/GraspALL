"""Configure the copied source tree and optional local data/garment links."""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ORIGINAL = '/home/hanwenshuo/code/GraspALL'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--source-root', type=Path, help='Existing checkout containing Data, Assets and checkpoints')
args = parser.parse_args()
marker = ROOT / '.configured_root'
previous = marker.read_text().strip() if marker.exists() else ORIGINAL
count = 0
for path in ROOT.rglob('*'):
    if path.is_symlink() or not path.is_file() or path.name == 'prepare_local.py':
        continue
    if path.suffix not in {'.py', '.sh', '.yaml', '.yml', '.json', '.toml', '.cfg', '.ini'}:
        continue
    # Do not traverse external assets/data linked below.
    if path.relative_to(ROOT).parts[0] in {'Assets', 'Data'}:
        continue
    try:
        text = path.read_text()
    except (UnicodeError, OSError):
        continue
    updated = text.replace(previous, str(ROOT))
    if updated != text:
        path.write_text(updated)
        count += 1
marker.write_text(str(ROOT))
if args.source_root:
    source = args.source_root.resolve()
    for relative in ['Data', 'Assets/Garment', 'Assets/Garment_New', 'Model_PLC2/checkpoints_100epoch', 'pretrained']:
        origin, target = source / relative, ROOT / relative
        if origin.exists() and not target.exists() and not target.is_symlink():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(origin, target_is_directory=origin.is_dir())
            print(f'Linked {relative} -> {origin}')
print(f'Configured {count} source files for {ROOT}')
