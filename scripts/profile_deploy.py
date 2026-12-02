"""Measure FP32 deployment cost and single-image end-to-end latency."""

import argparse
from io import BytesIO
import json
import math
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from torch.utils.flop_counter import FlopCounterMode

from train_dgc_det import load_model


def grid_flops(input_shape,grid_shape,interpolation_mode,padding_mode,align_corners,out_shape=None,**kwargs):
    if interpolation_mode != 0:
        raise ValueError('The benchmark counts bilinear grid samples.')
    return 7*math.prod(out_shape)


def profile(model,post,frames,device):
    params=sum(p.numel() for p in model.parameters())
    artifact=BytesIO()
    torch.save({key:v.detach().cpu() for key,v in model.state_dict().items()},artifact)
    def predict(img):
        pixels=np.asarray(img.resize((640,640),Image.Resampling.BILINEAR))
        chw=np.ascontiguousarray(pixels.transpose(2,0,1))
        x=torch.from_numpy(chw).unsqueeze(0).to(device).float()/255
        size=torch.tensor([[img.width,img.height]],device=device)
        return {k:v.cpu() for k,v in post(model(x),size)[0].items()}

    times=[]
    sync=torch.cuda.synchronize if device.type=='cuda' else lambda:None
    with torch.inference_mode():
        for frame in frames[:8]:
            predict(frame)
        for _ in range(3):
            for frame in frames:
                sync()
                started=perf_counter()
                predict(frame)
                sync()
                times.append((perf_counter()-started)*1000)
    torch.backends.mha.set_fastpath_enabled(False)
    probe=torch.zeros(1,3,640,640,device=device)
    with torch.no_grad(),FlopCounterMode(display=False,custom_mapping={torch.ops.aten.grid_sampler_2d:grid_flops}) as counter:
        model(probe)
    ops={str(op):int(n) for op,n in counter.get_flop_counts()['Global'].items()}
    if not any('convolution' in op and n for op,n in ops.items()):
        raise RuntimeError('Convolution counting failed. Use the paper PyTorch version.')
    return {'parameters_M':params/1e6,'FP32_size_MB':artifact.getbuffer().nbytes/2**20,
            'GFLOPs':counter.get_total_flops()/1e9,'mean_ms':mean(times),
            'median_ms':median(times),'p95_ms':float(np.percentile(times,95)),
            'FPS':1000/mean(times),'samples':len(times),'device':str(device),'flops_by_operator':ops}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--deimv2',type=Path,required=True)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--images',type=Path,required=True)
    parser.add_argument('--frames',type=Path,default=Path('data/splits/chv_valid_profile.txt'))
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--deployed-state',action='store_true')
    parser.add_argument('--export-state',type=Path)
    args=parser.parse_args()
    device=torch.device(args.device)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    names=args.frames.read_text(encoding='utf-8').splitlines()
    if len(set(names))!=24 or len(names)!=24:
        parser.error('Pass the fixed list of 24 validation image names.')
    frames=[]
    for name in names:
        with Image.open(args.images/name) as img:
            frames.append(img.convert('RGB'))
    model,post=load_model(args.deimv2,args.config,args.checkpoint,device,
                          deploy=True,deployed_state=args.deployed_state)
    if args.export_state:
        args.export_state.parent.mkdir(parents=True,exist_ok=True)
        with args.export_state.open('xb') as stream:
            torch.save({k:v.cpu() for k,v in model.state_dict().items()},stream)
    print(json.dumps(profile(model,post,frames,device),indent=2))


if __name__=='__main__':
    main()
