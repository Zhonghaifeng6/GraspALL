"""Validate and collect the furniture-labeled dataset with Isaac Sim 4.5."""
import argparse
from collections import Counter, deque
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

import numpy as np
from PIL import Image

from furniture_labels import CLASSES, decode

ROOT = Path(__file__).resolve().parent
MODALITIES = {
    'RGB': ('rgb', 'png'),
    'Depth': ('depth', 'png'),
    'Label': ('label', 'png'),
    'LabelID': ('label', 'png'),
    'Json': ('json', 'json'),
}


def files(group_id):
    for light in range(1, 13):
        yield {
            folder: Path(folder) / f'{prefix}_{light}_{group_id}.{extension}'
            for folder, (prefix, extension) in MODALITIES.items()
        }


def validate(root, scene, group_id=0, preview=False):
    counts = Counter()
    support = CLASSES.index(scene.lower())
    reference = None
    for light, paths in enumerate(files(group_id), 1):
        mapping = json.loads((root / paths['Json']).read_text())
        arrays = {}
        for key in MODALITIES.keys() - {'Json'}:
            with Image.open(root / paths[key]) as image:
                arrays[key] = np.array(image)
        rgb, depth, color, ids = (arrays[key] for key in ('RGB', 'Depth', 'Label', 'LabelID'))
        decoded, canonical = decode(color, mapping)
        if mapping != canonical or not np.array_equal(decoded, ids):
            raise ValueError(f'{scene} light {light}: JSON and LabelID disagree')
        if rgb.shape != (*ids.shape, 3) or depth.shape != ids.shape or not rgb.any() or not depth.any():
            raise ValueError(f'{scene} light {light}: invalid or misaligned RGB-D')
        if reference is None:
            reference = (ids, depth, rgb)
        else:
            reference_ids, reference_depth, reference_rgb = reference
            if not np.array_equal(ids, reference_ids) or not np.array_equal(depth, reference_depth):
                raise ValueError(f'{scene} light {light}: labels or depth drift across lighting')
            if np.array_equal(rgb, reference_rgb):
                raise ValueError(f'{scene} light {light}: RGB unchanged from light 1')
        labels, pixels = np.unique(ids, return_counts=True)
        if support not in labels or 0 not in labels or not any(1 <= label <= 8 for label in labels):
            raise ValueError(f'{scene} light {light}: expected furniture, clothes and background')
        counts.update({CLASSES[label]: int(count) for label, count in zip(labels, pixels)})
        if preview and light == 7:
            overlay = rgb.copy()
            overlay[ids == support] = (0, 220, 235)
            overlay[(ids > 0) & (ids < 9)] = (235, 150, 0)
            overlay = (rgb.astype(np.uint16) * 3 + overlay.astype(np.uint16) * 2) // 5
            Image.fromarray(np.concatenate((rgb, overlay.astype(np.uint8)), axis=1)).save(root / 'preview.png')
    return dict(counts)


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def gpu_free():
    rows = subprocess.check_output([
        'nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits',
    ], text=True)
    return dict(tuple(map(int, row.split(','))) for row in rows.splitlines())


def stop(process):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sig)
            process.wait(timeout=5)
            return
        except subprocess.TimeoutExpired:
            continue
        except ProcessLookupError:
            return


def shutdown(signum, frame):
    raise KeyboardInterrupt


def run(args):
    signal.signal(signal.SIGTERM, shutdown)
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'collection.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        collect(args)


def collect(args):
    root = args.output
    scenes = ('Bed', 'Sofa')
    smoke = {scene: validate(root / 'smoke' / scene, scene, preview=True) for scene in scenes}
    write_json(root / 'classes.json', dict(enumerate(CLASSES)))
    write_json(root / 'smoke' / 'validated.json', smoke)
    staging = root / '.staging'
    staging.mkdir(exist_ok=True)
    logs = root / 'logs'
    logs.mkdir(exist_ok=True)
    completed = {scene: 0 for scene in scenes}
    pending = deque()
    for group in range(args.groups):
        for scene in scenes:
            if (logs / f'{scene}-{group}.json').exists():
                completed[scene] += 1
            else:
                pending.append((scene, group, 0))
    active = {}
    cooldown = {}
    failed = []
    state = 'running'
    try:
        while pending or active:
            for gpu, jobs in list(active.items()):
                for job in jobs[:]:
                    process, scene, group, attempt, folder, started = job
                    code = process.poll()
                    if code is None and time.monotonic() - started < args.timeout:
                        continue
                    jobs.remove(job)
                    try:
                        if code is None:
                            stop(process)
                            raise RuntimeError('timed out')
                        if code:
                            raise RuntimeError(f'Isaac Sim exited with {code}')
                        counts = validate(folder, scene)
                        for src, dest in zip(files(0), files(group)):
                            for key in MODALITIES:
                                target = root / scene / dest[key]
                                target.parent.mkdir(parents=True, exist_ok=True)
                                (folder / src[key]).replace(target)
                        write_json(logs / f'{scene}-{group}.json', {
                            'scene': scene, 'group': group, 'seed': 10000 + group,
                            'gpu': gpu, 'seconds': round(time.monotonic() - started), 'pixels': counts,
                        })
                        completed[scene] += 1
                        print('Completed', scene, group, 'GPU', gpu, flush=True)
                    except (ValueError, OSError, RuntimeError) as exc:
                        print('Failed', scene, group, 'GPU', gpu, str(exc), flush=True)
                        cooldown[gpu] = time.monotonic() + 15
                        if attempt < 2:
                            pending.appendleft((scene, group, attempt + 1))
                        else:
                            failed.append([scene, group])
                    finally:
                        shutil.rmtree(folder)
            if pending:
                room_on_disk = shutil.disk_usage(root).free >= args.reserve_gib * 1024**3
                if not room_on_disk and not any(active.values()):
                    state = 'disk_limit'
                    break
                free = gpu_free()
                # Fill empty cards before testing a second slot on the same card.
                for gpu in sorted(args.gpus, key=lambda gpu: (len(active.get(gpu, [])), -free[gpu])):
                    jobs = active.setdefault(gpu, [])
                    if (not pending or not room_on_disk or len(jobs) >= args.per_gpu
                            or free[gpu] < args.min_free_mib
                            or time.monotonic() < cooldown.get(gpu, 0)):
                        continue
                    scene, group, attempt = pending.popleft()
                    run_name = f'{scene}-{group}-{attempt}'
                    folder = staging / run_name
                    if folder.exists():
                        shutil.rmtree(folder)
                    folder.mkdir()
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), GRASPALL_GPU=str(gpu),
                               GRASPALL_FURNITURE_LABELS='1', GRASPALL_SEED=str(10000 + group),
                               COLLECTION_DIR=str(folder), PYTHONUNBUFFERED='1')
                    command = [args.isaac_python, f'Release/Env_Data_Collection/{scene}_Data_Collection.py',
                               'True', 'None', 'True', 'False']
                    with (logs / f'{run_name}.log').open('w') as log:
                        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log,
                                                   stderr=subprocess.STDOUT, start_new_session=True)
                    now = time.monotonic()
                    jobs.append((process, scene, group, attempt, folder, now))
                    cooldown[gpu] = now + 150
                    print('Started', run_name, 'GPU', gpu, flush=True)
            write_json(root / 'progress.json', {
                'state': state, 'completed': completed, 'target_per_scene': args.groups,
                'pending': len(pending), 'running': {gpu: len(jobs) for gpu, jobs in active.items()},
                'failed': failed,
            })
            if pending or any(active.values()):
                time.sleep(5)
            elif not any(active.values()):
                break
    except KeyboardInterrupt:
        state = 'stopped'
        pending.extend((scene, group, attempt) for jobs in active.values()
                       for _, scene, group, attempt, _, _ in jobs)
    finally:
        for jobs in active.values():
            for process, *_ in jobs:
                stop(process)
    write_json(root / 'progress.json', {
        'state': ('completed_with_failures' if failed else 'completed') if state == 'running' else state,
        'completed': completed, 'target_per_scene': args.groups, 'pending': len(pending), 'failed': failed,
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=lambda value: Path(value).resolve())
    parser.add_argument('--groups', type=int, default=500, help='Number of layouts per scene')
    parser.add_argument('--gpus', nargs='+', type=int, default=[0, 2, 3])
    parser.add_argument('--per-gpu', type=int, default=2)
    parser.add_argument('--min-free-mib', type=int, default=15000)
    parser.add_argument('--reserve-gib', type=float, default=3)
    parser.add_argument('--timeout', type=float, default=450)
    parser.add_argument('--isaac-python', default=str(Path.home() / 'isaacsim_4.5.0/python.sh'))
    run(parser.parse_args())
