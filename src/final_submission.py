"""Train the chosen 300+200 YetiRank on every labeled day, then verify the packed answer."""
import base64, hashlib, json, subprocess, sys, zlib
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostRanker,Pool
from features import ROOT,ALL
KEY=['search_id','item_id']
RAW=ROOT/'data/raw'
OUT=ROOT/'submissions'
MODEL=ROOT/'models'/('yeti_ru_final.cbm' if '--export' in sys.argv else 'retrained.cbm')
def load(name):
    folder=ROOT/'data/processed'
    d=pd.read_parquet(folder/f'ranking_{name}.parquet').sort_values(KEY).reset_index(drop=True)
    ru=pd.read_parquet(folder/f'ru_{name}.parquet').sort_values(KEY).reset_index(drop=True)
    assert d[KEY].equals(ru[KEY]) and not d.duplicated(KEY).any()
    extra=[k for k in ru if k.startswith('ru_')]
    x=pd.concat([d[ALL],ru[extra]],axis=1)
    x['category']=x.category.astype('int32')
    assert x.shape[1]==81
    return d,x
def train():
    d,x=load('train')
    assert set(d.day)==set(range(5)) and set(d.target)=={0,1,3}
    g=d.groupby('search_id',sort=False)
    assert len(d)==1052596 and g.ngroups==31292 and (g.target.max()>0).all()
    print('Training',x.shape,g.ngroups,flush=True)
    cfg=json.loads((ROOT/'experiments/optuna_yeti/selection.json').read_text())[0]['params']
    assert cfg.pop('weight')==3
    decay=cfg.pop('decay')
    pool=Pool(x,label=d.target.to_numpy(),group_id=g.ngroup().values,cat_features=['category'])
    first=CatBoostRanker(loss_function=f'YetiRank:permutations=3;decay={decay}',iterations=300,
        random_seed=137,thread_count=9,verbose=False,allow_writing_files=False,
        one_hot_max_size=64,border_count=96,bootstrap_type='Bernoulli',**cfg)
    first.fit(pool,verbose=100)
    stage=MODEL.with_name('yeti_ru_final_300.cbm')
    first.save_model(str(stage))
    first=CatBoostRanker().load_model(str(stage))
    args=first.get_params()
    args.update(iterations=200,thread_count=6,allow_writing_files=False,verbose=False)
    model=CatBoostRanker(**args)
    model.fit(pool,init_model=first,verbose=100)
    assert model.tree_count_==500
    np.testing.assert_allclose(model.predict(x.iloc[:5000],ntree_end=300),first.predict(x.iloc[:5000]))
    model.save_model(str(MODEL))
def verify(csv,txt):
    d=pd.read_csv(csv,dtype={k:'string' for k in KEY},float_precision='round_trip')
    assert list(d)==KEY+['score'] and not d.duplicated(KEY).any() and np.isfinite(d.score).all()
    ordered=d.sort_values(KEY)
    groups=ordered.groupby('search_id',sort=False)
    assert groups.size().max()<=256
    pos=groups.cumcount().to_numpy()
    idx=np.lexsort((pos,-ordered.score.to_numpy(),groups.ngroup().values))
    top=pos[idx[pos<10]]
    header,fp,packed=txt.read_text('ascii').splitlines()
    assert header=='BOOTCAMP-TOP10-1' and fp==(RAW/'packed_sample_submission.csv').read_text('ascii').splitlines()[1]
    decoded=np.frombuffer(zlib.decompress(base64.b64decode(packed,validate=True)),dtype=np.uint8)
    np.testing.assert_array_equal(decoded,top)
    print('Verified',len(d),'rows',groups.ngroups,'searches',len(top),'top positions',txt.stat().st_size,'bytes',flush=True)
    print('SHA256',hashlib.sha256(txt.read_bytes()).hexdigest())
def export():
    d,x=load('test')
    m=CatBoostRanker().load_model(str(MODEL))
    assert m.tree_count_==500 and m.feature_names_==list(x)
    scores=m.predict(x,thread_count=6)
    assert np.isfinite(scores).all()
    sample=pd.read_csv(RAW/'sample_submission.csv',dtype={k:'string' for k in KEY})
    out=sample[KEY].merge(d[KEY].assign(score=scores),on=KEY,how='left',sort=False,validate='1:1')
    assert len(out)==len(d)==979632 and out[KEY].astype("string").equals(sample[KEY]) and np.isfinite(out.score).all()
    csv=OUT/'submission.csv'
    txt=OUT/'submission-top10.txt'
    out.to_csv(csv,index=False,mode='x')
    subprocess.run([sys.executable,str(RAW/'pack_submission.py'),str(csv),'--candidates',str(RAW/'test.csv.gz'),'--output',str(txt)],check=True)
    verify(csv,txt)
if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    if '--verify' in sys.argv:
        verify(OUT/'submission.csv',OUT/'submission-top10.txt')
    else:
        if (OUT/'submission.csv').exists() or (OUT/'submission-top10.txt').exists():
            raise FileExistsError('Archive the existing submission first')
        if '--export' not in sys.argv: train()
        export()
