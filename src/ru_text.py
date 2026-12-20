"""Search-local Russian text features. Run after features.py and prepare_test.py."""
from features import ROOT,read,lexical,C,pl,S,I
import numpy as np
from rapidfuzz import fuzz,process
from pymorphy3 import MorphAnalyzer
from sklearn.feature_extraction.text import CountVectorizer
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize
from functools import lru_cache

CACHE=ROOT/'data/processed'
morph=MorphAnalyzer()
brands={'айфон':'iphone','айфона':'iphone','айфоны':'iphone','айпад':'ipad','айпод':'ipod','эппл':'apple',
        'самсунг':'samsung','сяоми':'xiaomi','ксиаоми':'xiaomi','редми':'redmi','хуавей':'huawei',
        'хонор':'honor','сони':'sony','найк':'nike','адидас':'adidas','пума':'puma','икeа':'ikea',
        'икеа':'ikea','тойота':'toyota','бмв':'bmw','форд':'ford','ауди':'audi','киа':'kia',
        'мазда':'mazda','хонда':'honda','рено':'renault','мерседес':'mercedes','фольксваген':'volkswagen',
        'ниссан':'nissan','лада':'lada','ваз':'vaz','гб':'gb','тб':'tb','см':'cm','мм':'mm'}
@lru_cache(maxsize=250000)
def lemma(w):
    if w in brands: return brands[w]
    if len(w)<3 or not ('а'<=w[0]<='я'):return w
    return morph.parse(w)[0].normal_form.replace('ё','е')
def clean(k):
    return (C(k).fill_null('').str.to_lowercase().str.replace_all('ё','е')
            .str.replace_all(r'\[скрыто\]',' ').str.extract_all('[а-я]+|[a-z]+|[0-9]+'))
def canon(d,k):
    unique=d[k].drop_nulls().unique().to_list()
    lookup=pl.DataFrame({k:unique}).with_columns(tokens=clean(k))
    vocab=lookup['tokens'].explode().drop_nulls().unique().to_list()
    mapping={w:lemma(w) for w in vocab}
    return lookup.select(k,pl.col('tokens').list.eval(pl.element().replace_strict(mapping,default=pl.element())).list.join(' ').alias(k+'_norm'))
def chars(q,t,groups):
    # Sparse character TF-IDF. Each column's document frequency uses only titles of its own search.
    _,idx,inv=np.unique(groups,return_index=True,return_inverse=True)
    sizes=np.bincount(inv)
    all_text=np.concatenate((t,q[idx]))
    mat=CountVectorizer(analyzer='char_wb',ngram_range=(3,4),lowercase=False,dtype=np.float32).fit_transform(all_text)
    n=len(t)
    a=mat[:n]
    b=mat[n:]
    gr=csr_matrix((np.ones(n,np.float32),(inv,np.arange(n))),shape=(len(idx),n))
    df=(gr@a.sign()).tocsr()
    # Sparse correction from df=0 to observed document frequency.
    df.data=np.log1p(df.data)
    def weighted(x,rows):
        v=x.multiply((1+np.log1p(sizes[rows]))[:,None])-x.multiply(df[rows])
        return normalize(v.tocsr(),copy=False)
    left=weighted(a,inv)
    right=weighted(b,np.arange(len(idx)))[inv]
    return np.asarray(left.multiply(right).sum(axis=1)).ravel().astype('float32')
def block(d):
    d=d.with_row_index('row').with_columns(
        q=C('query_norm').str.extract_all('[а-яa-z0-9]+').list.unique(maintain_order=True),
        t=C('title_norm').str.extract_all('[а-яa-z0-9]+').list.unique(maintain_order=True),
        size=pl.len().over(S))
    q,t=C('q'),C('t')
    d=d.with_columns(title_words=t.list.len())
    d=lexical(d).sort('row')
    qs=d['query_norm'].to_numpy()
    ts=d['title_norm'].to_numpy()
    scores={'ru_'+name:process.cpdist(qs,ts,scorer=fn,dtype=np.float32,workers=2)
            for name,fn in [('partial',fuzz.partial_ratio),('sort',fuzz.token_sort_ratio),('ratio',fuzz.ratio)]}
    scores['ru_char']=chars(qs,ts,d[S].to_numpy())
    both=q.list.set_intersection(t).list.len()
    d=d.with_columns(*[pl.Series(k,v) for k,v in scores.items()],
        ru_cover=both/q.list.len().clip(1),ru_precision=both/t.list.len().clip(1),
        ru_bm25=C('bm25'),ru_cos=C('tfidf'),ru_idf=C('idf_coverage'),
        ru_first=t.list.first().is_in(q),ru_first_query=q.list.first().is_in(t),
        ru_missing=q.list.set_difference(t).list.len(),ru_extra=t.list.set_difference(q).list.len(),
        ru_model=q.list.eval(pl.element().filter(pl.element().str.contains('^[a-z0-9]+$'))).list.set_difference(t).list.len(),
        ru_num_missing=q.list.eval(pl.element().filter(pl.element().str.contains('^[0-9]+$'))).list.set_difference(t).list.len())
    d=d.with_columns(ru_rank=C('ru_char').rank('average',descending=True).over(S),
        ru_diff=C('ru_char')-C('ru_char').mean().over(S),
        ru_same=pl.len().over(S,'title_norm'),ru_bm_rank=C('bm25').rank('average',descending=True).over(S))
    return d.select(S,I,pl.col('^ru_.*$').cast(pl.Float32))
def build(name):
    keys=pl.read_parquet(CACHE/f'ranking_{name}.parquet',columns=[S,I])
    d=read(name).select(S,I,'query','title').join(keys,on=[S,I],how='semi').sort(S,I)
    for k in ['query','title']:
        d=d.join(canon(d,k),on=k,how='left',maintain_order='left').with_columns(C(k+'_norm').fill_null(''))
    print(name,'vocabulary',lemma.cache_info(),flush=True)
    parts=[]
    for j,g in enumerate(d.with_columns(batch=C(S).rle_id()//600).partition_by('batch')):
        part=block(g)
        parts.append(part)
        if j%10==0:print(name,j,len(g),flush=True)
    x=pl.concat(parts)
    assert x.select(S,I).equals(keys.sort(S,I))
    assert not x.select(pl.col('^ru_.*$').is_infinite().any()).row(0).count(True)
    x.write_parquet(CACHE/f'ru_{name}.parquet')
    print(name,x.shape,flush=True)
if __name__=='__main__':
    import sys
    for dataset in sys.argv[1:] or ['train','test']: build(dataset)

