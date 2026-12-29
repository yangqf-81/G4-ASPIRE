import argparse
from core import *
from network import encode

def fit(task, kind, member, fold, device, smoke):
    config_train = config('training')
    key = config_train['members'][member-1]
    fine = task != 'pan_g4'
    if fine and (fold or kind != 'joint'):
        raise ValueError('Fine-tuning requires joint and no fold.')
    d = pd.read_csv(root/'datasets'/(task+'.csv')).query("split!='test'").reset_index(drop=True)
    if not fine:
        cv = pd.read_csv(root/'datasets/cv_splits.csv')
        d = cv.merge(d,on='compound_id',validate='one_to_one')
    role = d['role'+str(fold)] if fold else d.split.replace({'train':'fit','valid':'select'})
    tr, va, te = [np.flatnonzero(role==r) for r in ('fit','select','oof')]
    cfg = config_train['fine_tuning'] if fine else params[kind]
    if smoke:
        tr, va, te = tr[:16], va[:16], te[:16]
    items = feats(d.smiles) if kind!='n2v' else [None]*len(d)
    values = np.zeros((len(d),128))
    if fine:
        weight, enc = models['pan_g4_joint'][2][member-1]
        with np.load(checked(enc)) as obj:
            values = map_vectors(d.smiles,obj)
    elif kind!='graph':
        if fold or args.rebuild:
            if smoke:
                subset=np.r_[tr,va,te]
                values[subset]=encode(d.iloc[subset],np.arange(len(tr)),key,cfg['p'])
            else:
                values=encode(d,tr,key,cfg['p'])
        else:
            enc=models['pan_g4_joint' if kind=='joint' else 'pan_g4_n2v'][2][member-1][1]
            with np.load(checked(enc)) as obj:
                assert np.array_equal(obj['nodes'],tr) or smoke
                values=obj['vectors']
    setup(key)
    y=torch.tensor(d.label.values,dtype=torch.double,device=device)
    v=torch.tensor(values,dtype=torch.double,device=device)
    if fine:
        net=restore(kind,weight)
        net.head[-1].reset_parameters()
        net.head[0].p=net.head[4].p=cfg['drop']
        net.to(device)
        opt=torch.optim.AdamW([dict(params=m.parameters(),lr=cfg[k]) for m,k in
                               [(net.head,'head'),(net.mp,'mp'),(net.start,'stem')]],weight_decay=cfg['wd'])
    else:
        net=Pan(kind,cfg).to(device)
        opt=torch.optim.Adam(net.parameters(),lr=cfg['lr'],weight_decay=cfg['wd'])
    best=Selection()
    rng=np.random.default_rng(key)
    out=root/'runs'/f'{task}_{kind}_{member}_{fold}{"_smoke" if smoke else ""}'
    out.mkdir(parents=True,exist_ok=False)
    initial=net.head[-1].weight.detach().clone()
    for epoch in range(1,2 if smoke else (61 if fine else 101)):
        net.train()
        order=rng.permutation(tr)
        for start in range(0,len(tr),cfg['batch']):
            ix=order[start:start+cfg['batch']]
            opt.zero_grad(set_to_none=True)
            loss=F.binary_cross_entropy_with_logits(net(pack_ids(items,ix,kind,device),v[ix]),y[ix])
            loss.backward()
            opt.step()
        net.eval()
        logits=torch.tensor(raw(net,items,v,va,128 if fine else 256))
        loss=F.binary_cross_entropy_with_logits(logits,y[va].cpu()).item()
        if best.best is None or loss<best.loss:
            at=epoch
        best.record(net,epoch,loss)
        if epoch-at >= (12 if fine else 15):
            break
    assert not torch.equal(initial,net.head[-1].weight)
    path=out/'model.best'
    path.write_bytes(best.best)
    best.best=path.read_bytes()
    assert best.restore(net)==at
    net.eval()
    score=torch.tensor(raw(net,items,v,va)).sigmoid().numpy()
    cut=threshold(d.label.values[va],score)
    for split,ix in [('valid',va),('oof',te)]:
        if len(ix):
            s=torch.tensor(raw(net,items,v,ix)).sigmoid().numpy()
            d.iloc[ix][['compound_id','label']].assign(score=s,threshold=cut,prediction=s>=cut).to_csv(out/(split+'.csv'),index=False)
    print(out.name,at,best.loss,cut)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('task',choices=['pan_g4','kras_g4','rna_g4'])
    parser.add_argument('--kind',choices=list(params),default='joint')
    parser.add_argument('--member',type=int,choices=range(1,6),default=1)
    parser.add_argument('--fold',type=int,choices=range(1,11),default=0)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--rebuild',action='store_true')
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    fit(args.task,args.kind,args.member,args.fold,args.device,args.smoke)

