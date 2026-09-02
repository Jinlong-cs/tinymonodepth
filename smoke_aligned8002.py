#!/usr/bin/env python3
from __future__ import annotations
import argparse, json
from copy import copy
from pathlib import Path
import yaml
from ultralytics.utils import DEFAULT_CFG
from tinymonodepth.evaluation import load_depth_pairs
from tinymonodepth.micro_overfit import _native_dataset, _resolved_membership, _membership_sha256

EXPECTED={'train':(8002,'02692feb77f515a29a035d2ecffdf24b583aeb320d71867ace85265d9e8a46c8'),'val':(890,'655afbb94f9c6b149e3d35c0c72a64e5bc868ecbd420c6789284295edb2ab242')}
def main():
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args(); y=yaml.safe_load(a.data.read_text()); a.output_dir.mkdir(parents=True,exist_ok=False); report={}
 for split in ('train','val'):
  pairs,_=load_depth_pairs(a.data,split); ds=_native_dataset(img_path=y[split],data=y,cache_path=a.output_dir/f'{split}.cache',batch=8,stride=32,hyp=copy(DEFAULT_CFG),prefix=f'{split}: '); membership=_membership_sha256(_resolved_membership(ds)); count,expected=EXPECTED[split]
  if len(ds)!=count or membership!=expected: raise RuntimeError(f'{split} loader identity drift')
  sample=ds.get_image_and_label(0); report[split]={'count':len(ds),'membership_sha256':membership,'image_shape':list(sample['img'].shape),'depth_shape':list(sample['depth'].shape),'cache':str(a.output_dir/f'{split}.cache')}
 (a.output_dir/'loader-smoke.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
