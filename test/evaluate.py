

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np
from skimage.metrics import peak_signal_noise_ratio,structural_similarity

from inference import Predictor,read_raw


def records(folder):
    with open(folder/'ELD_SonyA7S2.info','rb') as stream:
        eld = pickle.load(stream)
    rows = []
    for number,scene in enumerate(eld,1):
        for ratio in (100,200):
            for iso in (800,1600,3200):
                i = next(j for j,value in enumerate(scene) if int(value['ISO'])==iso and int(value['ratio'])==ratio)
                anchors = np.array([0,5,10,15])
                gt = int(anchors[np.argmin(np.abs(anchors-i))])
                rows.append(dict(name='scene-%02d_%s'%(number,scene[i]['name']),group='ELD%d'%ratio,
                    iso=iso,ratio=ratio,short=scene[i]['data'],long=scene[gt]['data']))
    with open(folder/'SID_evaltest.info','rb') as stream:
        sid = pickle.load(stream)
    for value in sid:
        rows.append(dict(name='%s_[%d]'%(value['name'][:5],value['ratio']),group='SID%d'%value['ratio'],
            iso=int(value['ISO']),ratio=int(value['ratio']),short=value['short'],long=value['long']))
    return rows


def metrics(output,truth):
    x,y = [np.transpose(value.clip(0,1),(1,2,0))*255 for value in (output,truth)]
    return dict(psnr=float(peak_signal_noise_ratio(y,x,data_range=255)),
        ssim=float(structural_similarity(y,x,data_range=255,channel_axis=-1)))


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,default=root/'checkpoints/SonyA7S2/paper_SonyA7S2_best_model.pth')
    parser.add_argument('--infos',type=Path,default=root/'infos')
    parser.add_argument('--dark-root',type=Path,default=root/'dark_frames')
    parser.add_argument('--data-root',type=Path,default=root/'data')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cuda:0')
    args = parser.parse_args()
    population = records(args.infos)
    if dict(Counter(row['group'] for row in population))!={'ELD100':30,'ELD200':30,'SID100':40,'SID250':40,'SID300':49}:
        raise ValueError('Expected the complete 189-image protocol')
    for row in population:
        for key in ('short','long'):
            path = Path(row[key])
            path = path if path.is_absolute() else args.data_root/path
            if not path.is_file():
                raise FileNotFoundError('Dataset RAW unavailable: %s; set --data-root to the dataset parent directory'%path)
            row[key] = str(path)
    args.output.mkdir(parents=True,exist_ok=False)
    runner,rows = Predictor(args.checkpoint,args.dark_root,args.device),[]
    actual_calls = {'n':0}
    def count(module,inputs):
        actual_calls['n'] += 1
    handle = runner.net.register_forward_pre_hook(count)
    for i,row in enumerate(population,1):
        output = runner(read_raw(row['short']),row['iso'],row['ratio'])
        rows.append(dict(name=row['name'],group=row['group'],iso=row['iso'],**metrics(output,read_raw(row['long']))))
        print(i,'/',len(population),rows[-1],flush=True)
        (args.output/'progress.json').write_text(json.dumps(dict(rows=rows,complete=False),indent=2))
    handle.remove()
    assert actual_calls['n']==runner.calls==4*len(population)
    summary = {group:dict(n=len(values),psnr=float(np.mean([row['psnr'] for row in values])),
        ssim=float(np.mean([row['ssim'] for row in values]))) for group in dict.fromkeys(row['group'] for row in rows)
        for values in [[row for row in rows if row['group']==group]]}
    result = dict(rows=rows,summary=summary,complete=True,network_calls=actual_calls['n'],
        checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        inference_sha256=hashlib.sha256(Path(__file__).with_name('inference.py').read_bytes()).hexdigest(),
        TTA19=hashlib.sha256(runner.TTA18.read_bytes()).hexdigest())
    (args.output/'metrics.json').write_text(json.dumps(result,indent=2))
    print(summary,flush=True)


if __name__=='__main__':
    main()
