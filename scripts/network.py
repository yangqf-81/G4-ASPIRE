from core import *
from gensim.models import Word2Vec

def encode(data,tr,seed,p,walks_n=48):
    fps=list(data.smiles.map(fingerprint))
    ref=[fps[i] for i in tr]
    v=np.asarray([DataStructs.BulkTanimotoSimilarity(f,ref) for f in fps],dtype='f')
    m=v[tr].copy()
    v[data.group.to_numpy()[:,None]==data.group.to_numpy()[tr]]=-1
    np.fill_diagonal(m,-1)
    conn=m>=.55
    deg=conn.sum(1)
    active=np.flatnonzero(deg)
    rng=np.random.default_rng(seed)
    walks=np.empty((len(active)*walks_n,30),dtype='i')
    walks[:,0]=np.concatenate([rng.permutation(active) for _ in range(walks_n)])
    src,dst=np.where(conn)
    probs=m[src,dst].astype(float)
    cum=np.cumsum(probs)
    ends=np.cumsum(deg)
    origin=np.r_[0,cum[ends[active[:-1]]-1]]
    length=cum[ends[active]-1]-origin
    cdf=src+(cum-np.repeat(origin,deg[active]))/np.repeat(length,deg[active])
    cdf[ends[active]-1]=active+1
    for step in range(1,30):
        cur=walks[:,step-1]
        ids=np.arange(len(cur))
        while len(ids):
            val=dst[np.searchsorted(cdf,cur[ids]+rng.random(len(ids)),side='right')]
            walks[ids,step]=val
            if p==1 or step==1:break
            assert p==2
            ids=ids[(val==walks[ids,step-2])&(rng.random(len(ids))<.5)]
    tokens=list(map(str,range(len(tr))))
    class Corpus:
        def __iter__(self):
            for row in walks:yield [tokens[x] for x in row]
    model=Word2Vec(sentences=Corpus(),vector_size=128,window=10,sg=1,workers=1,negative=5,epochs=3,seed=seed,min_count=1,batch_words=10000)
    direct=np.zeros((len(tr),128),'f')
    direct[active]=model.wv[[tokens[x] for x in active]]

    pool=active
    ix=pool[nearest(v[:,pool])]
    s=np.take_along_axis(v,ix,axis=1)
    assert s.min()>=0 and not (data.group.to_numpy()[tr[ix]]==data.group.to_numpy()[:,None]).any()
    w=s/np.maximum(s.sum(1,keepdims=True),1e-12)
    vectors=np.einsum('ij,ijk->ik',w,direct[ix])
    return vectors

