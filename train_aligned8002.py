#!/usr/bin/env python3
"""Strict 100-epoch mixed-camera C3 training entrypoint."""
from __future__ import annotations

import argparse, json, math
from pathlib import Path

from tinymonodepth.stage_c import (
    OFFICIAL_PT_SHA256,
    StageCTrainer,
    _bind_stage_c_trainer,
    _environment,
    _load_verified_official_depth_model,
    _write_json,
    depth_forward_lane,
    sha256_file,
    verify_loss_contract,
)

EXPECTED = {
    "yaml": "f127ea0f0b0bc3d4d246c175c3e6947dcdbec7ea3d69e6be91bc28db9edfa1fe",
    "train_list": "2f20db5b6eef3dae35a768293b72bc5eed20043cd0802d41c5a8a1ddcf75410d",
    "val_list": "a71f67a408ba5716b5249258ee989e56f6dcac45d328fca8fd22242263b2decf",
    "train_membership": "02692feb77f515a29a035d2ecffdf24b583aeb320d71867ace85265d9e8a46c8",
    "val_membership": "655afbb94f9c6b149e3d35c0c72a64e5bc868ecbd420c6789284295edb2ab242",
}

def parse() -> argparse.Namespace:
    p=argparse.ArgumentParser(); p.add_argument('--model',type=Path,required=True); p.add_argument('--data',type=Path,required=True); p.add_argument('--output-dir',type=Path,required=True); p.add_argument('--device',default='0'); return p.parse_args()

def main() -> None:
    import tinymonodepth.stage_c as stage_c
    stage_c.SOURCE_COUNTS = {"train": 8002, "val": 890}
    a=parse(); model=a.model.resolve(strict=True); data=a.data.resolve(strict=True); out=a.output_dir.resolve()
    if sha256_file(model)!=OFFICIAL_PT_SHA256 or sha256_file(data)!=EXPECTED['yaml']: raise ValueError('model/data identity drift')
    payload=__import__('yaml').safe_load(data.read_text()); root=Path(payload['path']);
    if payload.get('camera_scope')!='mixed-front-rear': raise ValueError('camera_scope drift')
    memberships={}; splits={}
    from tinymonodepth.evaluation import load_depth_pairs
    from tinymonodepth.micro_overfit import _membership_sha256
    for split,count in [('train',8002),('val',890)]:
        lp=Path(payload[split]); pairs,meta=load_depth_pairs(data,split); membership=sorted((str(p.image.resolve()),str(p.depth.resolve())) for p in pairs)
        if len(pairs)!=count or sha256_file(lp)!=EXPECTED[f'{split}_list'] or _membership_sha256(membership)!=EXPECTED[f'{split}_membership']: raise ValueError(f'{split} identity drift')
        memberships[split]=EXPECTED[f'{split}_membership']; splits[split]={'count':count,'list':str(lp),'list_sha256':sha256_file(lp),'membership_sha256':memberships[split],'dataset':meta}
    out.mkdir(parents=True,exist_ok=False); manifest={'schema_version':1,'status':'running','recipe':'C3 range-penalty','source_checkpoint':{'path':str(model),'sha256':sha256_file(model)},'dataset':{'yaml':str(data),'yaml_sha256':sha256_file(data),'camera_scope':'mixed-front-rear','splits':splits},'environment':_environment()}; _write_json(out/'run_manifest.json',manifest)
    overrides={'data':str(data),'device':a.device,'epochs':100,'batch':8,'nbs':8,'imgsz':640,'workers':0,'optimizer':'AdamW','lr0':1e-4,'momentum':0.9,'weight_decay':0.0,'lrf':1.0,'warmup_epochs':0.0,'warmup_bias_lr':1e-4,'dlog':1.0,'dgrad':0.5,'dlam':0.0,'amp':False,'compile':False,'seed':42,'deterministic':True,'patience':0,'time':None,'save':True,'save_period':1,'val':False,'plots':False,'rect':False,'cache':False,'augment':False,'augmentations':[],'hsv_h':0.0,'hsv_s':0.0,'hsv_v':0.0,'degrees':0.0,'translate':0.0,'scale':0.0,'shear':0.0,'perspective':0.0,'flipud':0.0,'fliplr':0.0,'bgr':0.0,'mosaic':0.0,'mixup':0.0,'cutmix':0.0,'copy_paste':0.0,'multi_scale':0.0,'close_mosaic':0,'fraction':1.0,'exist_ok':True,'resume':False,'project':str(out),'name':'train','_stage_c_cache_dir':str(out/'cache'),'_stage_c_membership':memberships,'_stage_c_lane':'range-penalty','_stage_c_epochs':100}
    manifest['loss_contract']=verify_loss_contract('range-penalty'); manifest['effective_overrides']=overrides; _write_json(out/'run_manifest.json',manifest)
    yolo,reset,equiv=_load_verified_official_depth_model(model); manifest['calibration_reset']=reset; manifest['forward_gradient_contract']=equiv; _write_json(out/'run_manifest.json',manifest)
    with depth_forward_lane('range-penalty') as lane: trainer_factory,public=_bind_stage_c_trainer(overrides); yolo.train(trainer=trainer_factory,**public)
    trainer=yolo.trainer; expected=100*math.ceil(8002/8)
    if not isinstance(trainer,StageCTrainer) or trainer.epoch!=99 or trainer.optimizer_update_count!=expected: raise RuntimeError('training completion drift')
    weights=out/'train'/'weights'; names=sorted(weights.glob('epoch*.pt'),key=lambda p:int(p.stem[5:]));
    if len(names)!=100: raise RuntimeError(f'checkpoint count {len(names)}')
    manifest.update(status='completed',lane_contract=lane,training={'epochs':100,'optimizer_updates':expected,'checkpoint_count':100,'last':str(names[-1]),'last_sha256':sha256_file(names[-1])}); _write_json(out/'run_manifest.json',manifest); print(json.dumps(manifest,indent=2))
if __name__=='__main__': main()
