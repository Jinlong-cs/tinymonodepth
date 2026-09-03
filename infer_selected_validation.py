#!/usr/bin/env python3
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
from tinymonodepth.evaluation import MAX_DEPTH_M, MIN_DEPTH_M, MetricAccumulator, _default_predictor, _load_target, _safe_prediction, load_depth_pairs
from tinymonodepth.hashing import sha256_file

def main():
 p=argparse.ArgumentParser(); p.add_argument('--checkpoint',type=Path,required=True); p.add_argument('--data',type=Path,required=True); p.add_argument('--output-dir',type=Path,required=True); p.add_argument('--device',default='0'); p.add_argument('--batch',type=int,default=8); a=p.parse_args(); out=a.output_dir.resolve(); out.mkdir(parents=True,exist_ok=False)
 pairs,meta=load_depth_pairs(a.data,'val'); overall=MetricAccumulator(); domains={}; scenes={}; depth_s4=[]; target_valid_s4=[]
 predictions=iter(_default_predictor(a.checkpoint.resolve(),pairs,(352,640),a.device,a.batch))
 for pair in pairs:
  pred=np.asarray(next(predictions)).squeeze().astype(np.float32); target=_load_target(pair); valid=np.isfinite(target)&(target>MIN_DEPTH_M)&(target<=MAX_DEPTH_M); safe,covered=_safe_prediction(pred); domain='rear' if 'back' in pair.scene else 'front'
  overall.update(safe[valid],target[valid],covered[valid]); domains.setdefault(domain,MetricAccumulator()).update(safe[valid],target[valid],covered[valid]); scenes.setdefault(pair.scene,MetricAccumulator()).update(safe[valid],target[valid],covered[valid]); depth_s4.append(pred[::4,::4]); target_valid_s4.append(valid[::4,::4])
 archive=out/'selected_validation_s4.npz'; np.savez_compressed(archive,depth_s4=np.stack(depth_s4),target_valid_s4=np.packbits(np.stack(target_valid_s4),axis=-1))
 report={'schema_version':1,'checkpoint':{'path':str(a.checkpoint.resolve()),'sha256':sha256_file(a.checkpoint)},'dataset':meta,'protocol':{'preprocess':'Ultralytics predict, RGB float32 /255, identity 352x640','output':'positive metric Z depth','mask':'finite target and 0.2 < Z <= 8; invalid prediction penalty 8m','alignment':'none'},'overall':overall.report(),'by_domain':{k:v.report() for k,v in sorted(domains.items())},'by_scene':{k:v.report() for k,v in sorted(scenes.items())},'archive':{'path':str(archive),'sha256':sha256_file(archive),'depth_s4_shape':[len(pairs),88,160],'target_valid_packed_shape':[len(pairs),88,20]}}
 (out/'metrics.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n'); print(json.dumps(report,indent=2))
if __name__=='__main__':main()
