"""Evaluate COCO AP and macro P/R at the smoothed F1 reporting point."""

import argparse
from copy import deepcopy
from importlib.metadata import distribution
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO

# DEIMv2 aliases pycocotools to its faster backend, which does not retain
# per-image match arrays. P/R needs the official reference implementation.
_path = distribution('pycocotools').locate_file('pycocotools/cocoeval.py')
_spec = spec_from_file_location('pycocotools.dgc_det_reference', _path)
_reference = module_from_spec(_spec)
_spec.loader.exec_module(_reference)
COCOeval = _reference.COCOeval


def from_dict(dataset):
    coco = COCO()
    coco.dataset = dataset
    coco.createIndex()
    return coco


def as_helmet_only(coco, predictions):
    """Map the CHV four-color IDs after native Top-300, preserving scores and boxes."""
    helmet, = [c for c in coco.cats.values() if c['name'].casefold() == 'helmet']
    cid = helmet['id']
    data = deepcopy(coco.dataset)
    data.update(categories=[helmet],
                annotations=[a for a in data['annotations'] if a['category_id']==cid])
    return from_dict(data), [dict(p,category_id=cid) for p in predictions if p['category_id'] in {2,3,4,5}]


def macro_pr(coco, detections):
    evaluator = COCOeval(coco,detections,'bbox')
    evaluator.params.iouThrs = np.array([.5])
    evaluator.params.areaRng = [[0.,1e10]]
    evaluator.params.areaRngLbl = ['all']
    evaluator.params.maxDets = [100]
    evaluator.evaluate()

    # COCO score-greedy matches exclude ignored detections. Interpolate per class
    # on the 1000-point confidence grid using the published reporting protocol.
    scores, matches, classes, targets = [], [], [], []
    for image in evaluator.evalImgs:
        if image is None:
            continue
        keep = ~image['dtIgnore'][0]
        cid = image['category_id']
        scores.extend(np.asarray(image['dtScores'])[keep])
        matches.extend(image['dtMatches'][0][keep] > 0)
        classes.extend([cid]*int(keep.sum()))
        targets.extend([cid]*int((~image['gtIgnore'].astype(bool)).sum()))
    grid = np.linspace(0.,1.,1000)
    order = np.argsort(-np.asarray(scores))
    scores, matches, classes = (np.asarray(a)[order] for a in (scores,matches,classes))
    labels, counts = np.unique(targets,return_counts=True)
    if not len(labels):
        return {'P':None,'R':None,'confidence_at_reporting_point':None}
    pp = np.zeros((len(labels),len(grid)))
    rr = np.zeros_like(pp)
    for index,(cid,count) in enumerate(zip(labels,counts,strict=True)):
        mask = classes==cid
        if mask.any():
            tp = matches[mask].cumsum()
            fp = (~matches[mask]).cumsum()
            rr[index] = np.interp(-grid,-scores[mask],tp/(count+1e-16),left=0)
            pp[index] = np.interp(-grid,-scores[mask],tp/(tp+fp+1e-16),left=1)
    f1 = (2*pp*rr/(pp+rr+1e-16)).mean(0)
    window = round(len(f1)*.1*2)//2+1
    side = window//2
    f1 = np.convolve(np.pad(f1,(side,side),mode='edge'),np.ones(window)/window,mode='valid')
    point = int(f1.argmax())
    return {'P':float(pp[:,point].mean()),'R':float(rr[:,point].mean()),
            'confidence_at_reporting_point':float(grid[point])}


def evaluate(coco, predictions):
    coco.dataset.setdefault('info', {})
    if predictions:
        detections=coco.loadRes(predictions)
    else:
        detections=from_dict(dict(coco.dataset,annotations=[]))
    ap=COCOeval(coco,detections,'bbox')
    ap.evaluate()
    ap.accumulate()
    ap.summarize()
    result={name:float(v) if v>=0 else None for name,v in
            zip(('mAP50_95','AP50','AP75','APs','APm','APl'),ap.stats[:6],strict=True)}
    return result | macro_pr(coco,detections)


def predict(coco, images, args):
    import torch
    from PIL import Image
    from train_dgc_det import load_model

    device=torch.device(args.device)
    model,post=load_model(args.deimv2,args.config,args.checkpoint,device,
                         deployed_state=args.deployed_state)
    records=coco.dataset['images']
    outputs=[]
    with torch.inference_mode():
        for start in range(0,len(records),args.batch):
            group=records[start:start+args.batch]
            arrays,sizes=[],[]
            for rec in group:
                with Image.open(images/rec['file_name']) as img:
                    sizes.append([img.width,img.height])
                    arrays.append(np.asarray(img.convert('RGB').resize((640,640),Image.Resampling.BILINEAR)))
            x=torch.from_numpy(np.stack(arrays)).permute(0,3,1,2).to(device).float()/255
            values=post(model(x.contiguous()),torch.tensor(sizes,device=device))
            for rec,res in zip(group,values,strict=True):
                for box,score,cls in zip(res['boxes'].cpu().tolist(),res['scores'].cpu().tolist(),
                                         res['labels'].cpu().tolist(),strict=True):
                    x1,y1,x2,y2=box
                    outputs.append(dict(image_id=rec['id'],category_id=cls,
                                        bbox=[x1,y1,x2-x1,y2-y1],score=score))
    return outputs


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--annotations',type=Path,required=True)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--predictions',type=Path)
    group.add_argument('--checkpoint',type=Path)
    parser.add_argument('--deimv2',type=Path)
    parser.add_argument('--config',type=Path)
    parser.add_argument('--images',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--batch',type=int,default=32)
    parser.add_argument('--deployed-state',action='store_true')
    parser.add_argument('--chv-helmets',action='store_true')
    args=parser.parse_args()
    if args.batch<1 or (args.checkpoint and not all((args.deimv2,args.config,args.images))):
        parser.error('Inference requires a positive batch size and --deimv2, --config and --images.')
    coco=COCO(str(args.annotations))
    if args.predictions:
        predictions=json.loads(args.predictions.read_text(encoding='utf-8'))
    else:
        predictions=predict(coco,args.images,args)
    if args.chv_helmets:
        coco,predictions=as_helmet_only(coco,predictions)
    result=json.dumps(evaluate(coco,predictions),indent=2,allow_nan=False)
    print(result)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(result+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
