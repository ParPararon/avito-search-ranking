"""Cache the full test matrix, preserving all sample pairs. No export or submission."""
from features import *
if __name__=='__main__':
    d=read('test')
    sample=pl.read_csv(ROOT/'data/raw/sample_submission.csv',columns=[S,I])
    assert d.select(S,I).sort(S,I).equals(sample.sort(S,I))
    assert d.select(S,I).n_unique()==len(d)
    assert d.group_by(S).agg(C('day').n_unique())['day'].max()==1
    x=pl.concat([transform(d.filter(C('day')==day)) for day in sorted(d['day'].unique())])
    assert x.select(S,I).sort(S,I).equals(sample.sort(S,I))
    assert not x.select(pl.col(ALL).is_infinite().any()).row(0).count(True)
    x.write_parquet(ROOT/'data/processed/ranking_test.parquet')
    print('Verified',x.shape)

