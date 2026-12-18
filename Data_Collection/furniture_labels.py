"""Write aligned RGB, depth, color labels and fixed class IDs for each light."""
import ast
import json
from pathlib import Path

import numpy as np
from PIL import Image

CLASSES = ('background','hat','scarf','sock','tie','top','trousers','underpants','glove','bed','sofa')
ALIASES = {'socks':'sock','brief':'underpants','unlabelled':'background','unlabeled':'background'}

def decode(colors, mapping):
    ids = np.full(colors.shape[:2], 255, np.uint8)
    normalized = {}
    for key, entry in mapping.items():
        rgba = tuple(ast.literal_eval(key))
        names = {ALIASES.get(x.strip().lower(), x.strip().lower())
                 for x in entry.get('class','').split(',')}
        known = names.intersection(CLASSES[1:])
        if len(known) > 1:
            raise ValueError(f'Ambiguous label: {entry}')
        name = next(iter(known), 'background')
        ids[np.all(colors == rgba, axis=-1)] = CLASSES.index(name)
        normalized[str(rgba)] = dict(class_id=CLASSES.index(name), **{'class':name})
    if (ids == 255).any():
        raise ValueError("Pixels missing from annotator JSON")
    return ids, normalized

def capture(env, scene):
    from isaacsim.core.utils.semantics import add_update_semantics
    from pxr import Usd, UsdGeom
    if scene == 'bed':
        prims = [env.stage.GetPrimAtPath(env.bed._bed_prim_path)]
        camera = env.camera
        light = '/World/Room/Room/SphereLight'
        levels = [12000,9000,6000,5000,4000,3000,2000,1500,1000,700,500,300]
    else:
        room = env.stage.GetPrimAtPath(env.room._room_prim_path)
        prims = [p for p in Usd.PrimRange(room) if p.GetName().lower() in {'sofa','dutchtown_sofa'}
                 and p.IsA(UsdGeom.Imageable)]
        camera = env.point_cloud_camera
        light = '/Replicator/SphereLight_Xform/SphereLight'
        levels = [25000,20000,15000,10000,8000,6000,5000,4000,3000,2300,1800,1300]
    if not prims or not all(p.IsValid() for p in prims):
        raise ValueError(f'Missing {scene} prim')
    for p in prims:
        print('SUPPORT_LABEL',scene,p.GetPath(),flush=True)
        add_update_semantics(p,scene)
    light_attr = env.stage.GetPrimAtPath(light).GetAttribute('inputs:intensity')
    root = Path(env.collection_root)
    for folder in ('RGB','Depth','Label','LabelID','Json'):
        (root/folder).mkdir(parents=True, exist_ok=True)
    # Let the cloth settle before capturing this layout.
    for _ in range(120):
        env.world.step(render=True)
    env.world.pause()
    env.world.render()
    frozen_step = env.world.current_time_step_index
    if env.world.is_playing():
        raise RuntimeError("Physics did not pause before capture")
    print("FURNITURE_PHYSICS_PAUSED", frozen_step, flush=True)
    for level, intensity in enumerate(levels,1):
        light_attr.Set(intensity)
        for _ in range(12):
            env.world.render()
        if env.world.is_playing() or env.world.current_time_step_index != frozen_step:
            raise RuntimeError(f"Physics advanced during capture at light {level}")
        rgb = np.asarray(camera.camera.get_rgb())
        depth = np.asarray(camera.camera.get_depth(),dtype=np.float32).squeeze()
        semantic = camera.annotator_semantic.get_data()
        colors = np.asarray(semantic['data'])
        if colors.ndim == 2:
            colors = np.ascontiguousarray(colors,dtype='<u4').view(np.uint8).reshape(*colors.shape,4)
        ids, mapping = decode(colors, semantic['info']['idToLabels'])
        if ids.shape != rgb.shape[:2] or ids.shape != depth.shape:
            raise ValueError(f'Misaligned shapes: {ids.shape} {rgb.shape} {depth.shape}')
        valid = np.isfinite(depth) & (depth>0)
        depth_image = np.zeros(depth.shape, dtype=np.uint8)
        if valid.any():
            low, high = depth[valid].min(), depth[valid].max()
            if high > low:
                depth_image[valid] = ((depth[valid] - low) / (high - low) * 255).astype(np.uint8)
        suffix = f'{level}_{env.collection_group_id}'
        Image.fromarray(rgb[...,:3]).save(root/'RGB'/f'rgb_{suffix}.png')
        Image.fromarray(depth_image).save(root/'Depth'/f'depth_{suffix}.png')
        Image.fromarray(colors).save(root/'Label'/f'label_{suffix}.png')
        Image.fromarray(ids).save(root/'LabelID'/f'label_{suffix}.png')
        (root/'Json'/f'json_{suffix}.json').write_text(json.dumps(mapping,indent=2))
    print('FURNITURE_CAPTURE_COMPLETE',root,flush=True)
