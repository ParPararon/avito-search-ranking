"""Build search-local features. No labels enter transform()."""
from pathlib import Path
import polars as pl
ROOT = Path(__file__).resolve().parents[1]
C = pl.col
S, I = 'search_id','item_id'
BASE = ['pctr','category','price','item_age_days','size','pctr_delta','pctr_rank','rel_price','zero_price','age_rank']
HIST = ['user_known','user_history_present','user_views_7d','user_item_views_7d','user_logcat_views_7d',
        'user_item_hours_since_view','user_logcat_view_share_7d','user_logcat_hours_since_view',
        'user_logcat_median_view_price_7d','price_vs_user_logcat_median_7d']
GROUP = ['price_rank','price_freq','loc_freq','age_rel','pctr_gap','pctr_share','pctr_z','pctr_spread',
         'pctr_pct','price_dist','loc_price','loc_pctr','days_old','price_vs_top','age_vs_top']
PERSONAL = ['abs_budget','budget_rank','view_fraction','view_gap','seen_count','has_seen','interest_price']
TEXT = ['coverage','title_precision','prefix_cover','number_cover','number_conflict','title_len','query_len',
        'title_words','query_words','phrase','first_match','same_title','hidden','bm25','tfidf','idf_coverage',
        'bm25_rank','tfidf_delta','text_price','text_pctr']
ALL = BASE + HIST + GROUP + PERSONAL + TEXT

def read(name):
    return pl.read_csv(ROOT/'data/raw'/f'{name}.csv.gz',infer_schema_length=50000,
        schema_overrides={k:pl.Float64 for k in ['user_item_hours_since_view','price','user_logcat_median_view_price_7d']})

def lexical(d):
    # Each candidate list is its own corpus. TF is binary for short titles.
    # Include query terms absent in all titles as zero contribution to retrieval.
    terms = d.select(S,'row','t','q','size','title_words').explode('t',empty_as_null=True).filter(C('t').is_not_null())
    terms = terms.with_columns(df=pl.len().over(S,'t'),hit=C('q').list.contains(C('t')).cast(pl.Float32))
    idf=((C('size')+1)/(C('df')+.5)).log()
    terms=terms.with_columns(idf=idf, weight=1+idf)
    av=d.select(S,'title_words').group_by(S).agg(av=C('title_words').mean())
    terms=terms.join(av,on=S)
    weight=C('weight')
    hit=C('hit')
    agg=terms.group_by('row').agg(
        bm25=(hit*C('idf')*2.2/(1+1.2*(.25+.75*C('title_words')/C('av')))).sum(),
        dot=(hit*weight.pow(2)).sum(), norm=weight.pow(2).sum(), covered=(hit*weight).sum())
    vocab=terms.filter(hit>0).select(S,'t','weight').unique()
    queries=d.unique(S).select(S,'q','size').explode('q',empty_as_null=True).filter(C('q').is_not_null())
    queries=queries.join(vocab,left_on=[S,'q'],right_on=[S,'t'],how='left').with_columns(
        weight=weight.fill_null(1+((C('size')+1)/.5).log()))
    qnorm=queries.group_by(S).agg(qnorm=weight.pow(2).sum(),total=weight.sum())
    return d.join(agg,on='row',how='left').join(qnorm,on=S,how='left').with_columns(
        bm25=C('bm25').fill_null(0),tfidf=(C('dot')/(C('norm')*C('qnorm')).sqrt()).fill_null(0),
        idf_coverage=(C('covered')/C('total')).fill_null(0))

def transform(d):
    assert d.group_by(S).agg(C('query').n_unique())['query'].max()==1
    d=d.sort(S,I).with_row_index('row')
    p=C('pctr')
    price=C('price').log1p()
    age=C('item_age_days').log1p()
    seen=C('user_item_views_7d')>0
    budget=C('price_vs_user_logcat_median_7d').abs()
    def clean(k):
        return C(k).fill_null('').str.to_lowercase().str.replace_all('ё','е').str.replace_all(r'[^а-яa-z0-9]+',' ').str.strip_chars()
    def tokens(k,pattern=r'[а-яa-z0-9]+'):
        return C(k).str.extract_all(pattern).list.unique(maintain_order=True)
    d=d.with_columns(size=pl.len().over(S),qq=clean('query'),tt=clean('title'),
        pctr_delta=p-p.mean().over(S),pctr_rank=p.rank('average',descending=True).over(S),
        rel_price=price-C('price').median().over(S).log1p(),zero_price=C('price').eq(0),
        age_rank=age.rank().over(S),price_rank=price.rank().over(S),price_freq=pl.len().over(S,'price'),
        loc_freq=pl.len().over(S,'location_id'),age_rel=age-age.mean().over(S),
        pctr_gap=p.max().over(S)-p,pctr_share=p/(p.sum().over(S)+1e-6),
        pctr_spread=p.std(ddof=0).over(S),loc_price=price-price.mean().over(S,'location_id'),
        loc_pctr=p-p.mean().over(S,'location_id'),days_old=C('item_age_days').floor(),
        price_vs_top=price-price.gather(p.arg_max()).first().over(S),
        age_vs_top=age-age.gather(p.arg_max()).first().over(S),
        abs_budget=budget,budget_rank=budget.rank().over(S),view_fraction=C('user_item_views_7d')/(1+C('user_views_7d')),
        view_gap=C('user_item_hours_since_view')-C('user_logcat_hours_since_view'),
        seen_count=seen.sum().over(S),has_seen=seen,interest_price=budget*C('user_logcat_view_share_7d'))
    d=d.with_columns(q=tokens('qq'),t=tokens('tt'),qn=tokens('qq',r'\d+'),tn=tokens('tt',r'\d+'),
        pctr_pct=C('pctr_rank')/C('size'),price_dist=C('rel_price').abs(),
        pctr_z=C('pctr_delta')/(C('pctr_spread')+1e-6),
        title_len=C('tt').str.len_chars(),query_len=C('qq').str.len_chars(),
        same_title=pl.len().over(S,'tt'),hidden=C('title').str.contains('скрыто',literal=True),
        phrase=(C('qq')!='') & C('tt').str.contains(C('qq'),literal=True))
    q,t=C('q'),C('t')
    def cover(x,y):
        return x.list.set_intersection(y).list.len()/x.list.len().clip(1)
    def prefix(x):
        return x.list.eval(pl.element().str.head(4)).list.unique()
    d=d.with_columns(coverage=cover(q,t),title_precision=cover(t,q),prefix_cover=cover(prefix(q),prefix(t)),
        number_cover=cover(C('qn'),C('tn')),number_conflict=C('qn').list.set_difference(C('tn')).list.len(),
        first_match=q.list.first()==t.list.first(),title_words=t.list.len(),query_words=q.list.len())
    d=lexical(d).with_columns(bm25_rank=C('bm25').rank(descending=True).over(S),
        tfidf_delta=C('tfidf')-C('tfidf').mean().over(S),
        text_price=C('rel_price')*C('coverage'),text_pctr=p*C('coverage'))
    keys=[S,I,'day']+(['target'] if 'target' in d.columns else [])
    return d.select(*keys,pl.col(ALL).cast(pl.Float32)).sort(S,I)

if __name__=='__main__':
    d=read('train')
    # Constant-label groups cannot form preference pairs.
    d=d.filter(C('target').max().over(S)>0)
    print('positive searches',len(d),flush=True)
    parts=[]
    for day in sorted(d['day'].unique()):
        sub=d.filter(C('day')==day)
        part=transform(sub)
        assert len(part)==len(sub)
        print(day,part.shape,flush=True)
        parts.append(part)
    pl.concat(parts).write_parquet(ROOT/'data/processed/ranking_train.parquet')

