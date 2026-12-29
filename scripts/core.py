from pathlib import Path
import hashlib,json
from functools import lru_cache
import numpy as np,pandas as pd
from rdkit import Chem,DataStructs,RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem.MolStandardize import rdMolStandardize as std
from rdkit.Chem import rdmolops
base=Path(__file__).resolve().parent
gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=1024)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
@lru_cache(None)
def identify(s):
    m=Chem.MolFromSmiles(s)
    assert m is not None
    c=Chem.MolToSmiles(m)
    graph=Chem.MolToSmiles(m,isomericSmiles=False)
    fragments=Chem.GetMolFrags(m,asMols=True)
    parent=sorted(fragments,key=lambda f:(-f.GetNumHeavyAtoms(),Chem.MolToSmiles(f)))[0]
    neutral=std.Uncharger().uncharge(parent)
    return (c,graph,Chem.MolToSmiles(neutral,isomericSmiles=False),MurckoScaffold.MurckoScaffoldSmiles(mol=neutral),len(fragments))
def fingerprint(s):return gen.GetFingerprint(Chem.MolFromSmiles(s))
import random,io
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import NNConv

from rdkit.Chem.rdchem import BondType as BT, HybridizationType as HT

def setup(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False

atom=[1,6,7,8,9,16,17,35,53]
hyb=[HT.SP,HT.SP2,HT.SP3]
bonds=[BT.SINGLE,BT.DOUBLE,BT.TRIPLE,BT.AROMATIC]
def feature(mol,vec):
    x=np.zeros((mol.GetNumAtoms(),15),'f')
    for i,a in enumerate(mol.GetAtoms()):
        z=a.GetAtomicNum()
        h=a.GetHybridization()
        if z in atom:x[i,atom.index(z)]=1
        if h in hyb:x[i,9+hyb.index(h)]=1
        x[i,12:14]=z,a.GetIsAromatic()
    edges=[]
    for b in mol.GetBonds():
        i,j,t=b.GetBeginAtomIdx(),b.GetEndAtomIdx(),b.GetBondType()
        k=bonds.index(t) if t in bonds else 4
        edges.extend([(i,j,k),(j,i,k)])
        if x[i,12]==1:x[j,14]+=1
        if x[j,12]==1:x[i,14]+=1
    return x,sorted(edges),vec

class Norm(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight=nn.Parameter(torch.ones(1))
        self.bias=nn.Parameter(torch.zeros(1))
    def forward(self,x,counts=None):
        if counts is None:
            y=(x-x.mean(1,keepdim=True))/(x.std(1,unbiased=False,keepdim=True)+1e-5)
        else:
            y=torch.cat([(a-a.mean())/(a.std(unbiased=False)+1e-5) for a in x.split(counts)])
        return self.weight*y+self.bias

class Selection:
    def __init__(self):
        self.best=None
        self.last=None
    def record(self,model,epoch,validation_loss):
        assert np.isfinite(validation_loss)
        stream=io.BytesIO()
        torch.save(dict(kind=model.kind,epoch=epoch,loss=float(validation_loss),
                        drop=(model.head[0].p,model.head[4].p),state=model.state_dict()),stream)
        self.last=stream.getvalue()
        if self.best is None or validation_loss<self.loss:
            self.loss=validation_loss
            self.best=self.last
    def restore(self,model):
        d=torch.load(io.BytesIO(self.best),map_location='cpu',weights_only=True)
        assert model.kind==d['kind']
        model.load_state_dict(d['state'],strict=True)
        model.head[0].p,model.head[4].p=d['drop']
        return d['epoch']

def threshold(labels,scores):
    y=np.asarray(labels)
    s=np.asarray(scores)
    assert y.shape==s.shape and set(y)=={0,1} and np.isfinite(s).all()
    def rule(t):
        n=sum(s>=t)
        tp=y[s>=t].sum()
        return 2*tp/(y.sum()+n),tp/n,tp/y.sum(),-t
    return float(max(np.unique(s),key=rule))
from torch_geometric.utils import softmax
def prepare(fs,device):
    x,edges,_=zip(*fs)
    sizes=np.array(list(map(len,x)))
    start=np.cumsum(sizes)-sizes
    offsets=np.repeat(start,list(map(len,edges)))
    edge=np.asarray([b for row in edges for b in row],dtype=np.int64).reshape(-1,3)
    ij=edge[:,:2].T+offsets
    idx=np.repeat(np.arange(len(x)),sizes)
    loc=np.arange(len(idx))-start[idx]
    width=max(3,sizes.max())
    dense=np.full((len(x),width),len(idx),np.int64)
    dense[idx,loc]=np.arange(len(idx))
    deg=np.maximum(1,np.bincount(ij[1],minlength=len(idx)))[:,None]
    a=[np.concatenate(x),ij,edge[:,2].copy(),idx,dense,deg.astype(float),sizes[:,None].astype(float)]
    return tuple(torch.as_tensor(np.ascontiguousarray(v),device=device,dtype=torch.double if v.dtype.kind=='f' else torch.long) for v in a)

def reduce(x,idx,n):
    return x.new_zeros((n,x.size(1))).index_add(0,idx,x)
def normalize(x,norm,idx,sizes):
    mu=reduce(x.sum(1,keepdim=True),idx,len(sizes))/(sizes*x.size(1))
    x=x-mu[idx]
    var=reduce(x.square().sum(1,keepdim=True),idx,len(sizes))/(sizes*x.size(1))
    return x/(var.clamp_min(1e-30).sqrt()[idx]+1e-5)*norm.weight+norm.bias

class Triplet(nn.Module):
    def __init__(self,h):
        super().__init__()
        self.w=nn.ParameterList([nn.Parameter(torch.empty(*shape)) for shape in [(h,3*h),(4,3*h),(1,3,3*h),(3*h,h)]])
        for a in self.w:nn.init.kaiming_uniform_(a)
        self.bias=nn.Parameter(torch.zeros(h))
    def forward(self,x,i,j,e,types):
        h=x.size(1)
        a,b,c,d=self.w
        v=(x@a).view(-1,3,h)
        r=(types@b)[e].view(-1,3,h)
        left,mid,right=c.chunk(3,dim=-1)
        alpha=(v*left).sum(-1)[j]+(r*mid).sum(-1)+(v*right).sum(-1)[i]
        z=softmax(F.leaky_relu(alpha,.2),j,num_nodes=len(x))
        return reduce((v[i]*r*z[:,:,None]).flatten(1),j,len(x))@d+self.bias
class Pan(nn.Module):
    def __init__(self,kind,c):
        nn.Module.__init__(self)
        self.kind=kind
        self.c=c
        h=c.get('width',0)
        self.trip=c.get('layer')=='V6'
        if kind!='n2v':
            self.start=nn.ModuleList([Norm(),nn.Linear(15,h)])
            conv=Triplet(h) if self.trip else NNConv(h,h,nn.Sequential(nn.Linear(4,32),nn.ReLU(),nn.Linear(32,h*h)),aggr='mean')
            self.mp=nn.ModuleList([Norm(),conv,nn.GRU(h,h)])
            self.register_buffer('types',torch.eye(5)[:,:4])
        self.head=nn.Sequential(nn.Dropout(c['drop']),nn.Linear(5*h+(128 if kind!='graph' else 0),c['head']),nn.CELU(),Norm(),nn.Dropout(c['end']),nn.Linear(c['head'],1))
        self.double()
    def forward(self,b,v):
        if self.kind=='n2v':return self.head(v).flatten()
        x,ij,e,idx,dense,deg,sizes=b
        i,j=ij
        x=F.relu(self.start[1](normalize(x,self.start[0],idx,sizes)))
        h=x.unsqueeze(0)
        norm,conv,gru=self.mp
        if not self.trip:
            w=conv.nn(self.types).reshape(5,x.size(1),x.size(1)).transpose(0,1).flatten(1)
            take=i*5+e
        for _ in range(self.c['steps']):
            z=normalize(x,norm,idx,sizes)
            if self.trip:y=conv(z,i,j,e,self.types)
            else:
                message=(z@w).view(-1,x.size(1))[take]
                y=reduce(message,j,len(x))/deg+conv.lin(z)+conv.bias
            y,h=gru(F.celu(y).unsqueeze(0),h)
            x=F.celu(y.squeeze(0)+x) if self.trip else F.relu(y.squeeze(0))
        padded=F.pad(x,(0,0,0,1))[dense]
        key=padded[:,:,-1].masked_fill(dense==len(x),-torch.inf)
        levels=key.topk(3).values
        mask=(key[:,None,:]==levels[:,:,None]).to(x.dtype)
        top=(mask/mask.sum(-1,keepdim=True))@padded
        sums=padded.sum(1)
        g=torch.cat([sums/sizes,sums,top.flatten(1)],1)
        return self.head(g if self.kind=='graph' else torch.cat([g,v],1)).flatten()
def nearest(v,k=5):
    cut=np.partition(v,-k,axis=1)[:,-k]
    def row(x,c):
        j=np.flatnonzero(x>=c)
        return j[np.lexsort((j,-x[j]))[:k]]
    return np.stack([row(x,c) for x,c in zip(v,cut)])

root=base.parent
work=root/'models'
def config(name):
    return json.loads((root/'configs'/(name+'.json')).read_text())
params=config('architecture')
models=config('ensemble')
def checked(name):
    path=work/name
    if sha(path)!=config('hashes')[name]:
        raise ValueError(name)
    return path
@lru_cache(None)
def reference():
    ref=pd.read_csv(checked('reference.csv'))
    return ref,list(ref.canonical.map(fingerprint))
def map_vectors(smiles,encoder):
    ref,fps=reference()
    assert len(encoder['nodes'])==len(ref)
    direct=encoder['direct']
    active=np.flatnonzero(np.any(direct!=0,axis=1))
    matches={}
    for k in ['graph','parent']:matches[k]=dict(zip(ref[k],ref.group))
    vals=[]
    for s in smiles:
        c,g,p,_,_=identify(s)
        skip={matches['graph'].get(g),matches['parent'].get(p)}
        v=np.asarray(DataStructs.BulkTanimotoSimilarity(fingerprint(c),fps),dtype='f')
        v[ref.group.isin(skip).to_numpy()]=-1
        vals.append(v[active])
    mat=np.stack(vals)
    ix=nearest(mat)
    w=np.take_along_axis(mat,ix,axis=1)
    assert w.min()>=0
    w=w/np.maximum(w.sum(1,keepdims=True),1e-12)
    return np.einsum('ij,ijk->ik',w,direct[active[ix]])
def feats(smiles):return [feature(Chem.MolFromSmiles(s),None) for s in smiles]
def pack_ids(items,idx,kind,device):
    return None if kind=='n2v' else prepare([items[j] for j in idx],device)
@torch.no_grad()
def raw(model,items,v,idx,batch=128):
    return torch.cat([model(pack_ids(items,t,model.kind,v.device),v[t]) for t in np.array_split(idx,int(np.ceil(len(idx)/batch)))]).cpu().numpy()

def restore(kind,file):
    net=Pan(kind,params[kind])
    state=Selection()
    state.best=checked(file).read_bytes()
    state.restore(net)
    return net

def predict(smiles,model,device='cpu'):
    torch.set_num_threads(1)
    kind,cutoff,members=models[model]
    smiles=[identify(s)[0] for s in smiles]
    items=feats(smiles)
    scores=[]
    for file,encoder in members:
        net=restore(kind,file).eval().to(device)
        v=np.zeros((len(items),128))
        if encoder:
            with np.load(checked(encoder)) as enc:
                v=map_vectors(smiles,enc)
        logits=raw(net,items,torch.tensor(v,dtype=torch.double,device=device),np.arange(len(items)))
        scores.append(torch.tensor(logits).sigmoid().numpy())
    out=pd.DataFrame({'score':np.mean(scores,axis=0)})
    if cutoff is not None:
        out['threshold']=cutoff
        out['prediction']=(out.score>=cutoff).astype(int)
    return out
