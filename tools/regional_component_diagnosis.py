#!/usr/bin/env python3
"""Read-only REG-05D1 topology and boundary audit; no integer refitting."""
import argparse,json,csv
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, shortest_path
from scipy.spatial import cKDTree

def emit(t,v): print('['+t+'] '+json.dumps(v),flush=True)
def labels(n,e):
    return connected_components(coo_matrix((np.ones(len(e),np.uint8),(e[:,0],e[:,1])),shape=(n,n)).tocsr(),directed=False)[1]
def stats(l):
    s=np.bincount(l);return dict(components=len(s),largest=int(s.max()),supported=int(s[s>1].sum()))
def test():
    e=np.array([[0,1],[1,2],[3,4]]);assert stats(labels(5,e))==dict(components=2,largest=3,supported=5);emit('PASS COMPONENT DIAGNOSIS SELFTEST',{})
def main():
    p=argparse.ArgumentParser();p.add_argument('--selftest',action='store_true')
    for k in ('project','backbone','full','adaptive','multihop','dense','out'):p.add_argument('--'+k,type=Path)
    a=p.parse_args();test()
    if a.selftest:return
    a.out.mkdir(parents=True,exist_ok=False)
    with np.load(a.dense/'linked_stage3.npz') as z:
        ids=z['catalog_ids'];e=z['edges'];keep=z['keep'];lab=z['component'];quality=z['quality']
    n=len(ids);size=np.bincount(lab);assert np.all(lab[e[keep,0]]==lab[e[keep,1]])
    with np.load(a.backbone/'catalog.npz') as z:x=np.column_stack((z['x'][ids],z['y'][ids]));kind=z['kind'][ids]
    with np.load(a.full/'linked_network.npz') as z:orig=z['catalog_ids'];assert np.array_equal(ids[:len(orig)],orig);old_e=z['edges'];old_reason=z['reason'];old_diag=z['diagnostics']
    cand=labels(n,e);assert np.all(cand[e[:,0]]==cand[e[:,1]])
    top=np.argsort(-size)[:20];rank={int(v):i+1 for i,v in enumerate(top)}
    rows=[]
    for j in top:
        m=lab==j;xx=x[m];rows.append(dict(component=int(j),rank=rank[int(j)],nodes=int(m.sum()),original=int(m[:len(orig)].sum()),ps=int((kind[m]==0).sum()),ds=int((kind[m]==1).sum()),candidate_component=int(cand[np.flatnonzero(m)[0]]),xmin=float(xx[:,0].min()),xmax=float(xx[:,0].max()),ymin=float(xx[:,1].min()),ymax=float(xx[:,1].max())))
    stations={};supported=np.flatnonzero(size[lab]>1);tree=cKDTree(x[supported])
    for name,s in json.loads((a.project/'plan.json').read_text())['stations'].items():
        d,i=tree.query(s['utm']);j=supported[i];stations[name]=dict(node=int(j),distance=float(d),component=int(lab[j]),candidate_component=int(cand[j]),size=int(size[lab[j]]))
    emit('COMPONENT_TOPOLOGY',dict(candidate=stats(cand),reliable=stats(lab),stations=stations,top=rows))
    # Audit all tested arcs, including failures. Endpoints use the preserved prefix indexing.
    files=sorted(a.adaptive.glob('linked_[0-9]*.npz'))+sorted(a.multihop.glob('linked_new_*.npz'))+sorted(a.dense.glob('linked_new_*.npz'))
    paircounts={};reasoncounts={};samples=[];tested=[];within=[]
    def consume(ee,reason,diag):
        assert ee.shape==(len(reason),2) and ee.min()>=0 and ee.max()<n
        tested.append(np.sort(ee,axis=1));u,v=lab[ee].T;cross=u!=v;both=(size[u]>1)&(size[v]>1)
        for name,m in [('within',~cross),('cross_supported',cross&both),('cross_isolated',cross&~both)]:
            vals,cnt=np.unique(reason[m],return_counts=True);r=reasoncounts.setdefault(name,{})
            for k,c in zip(vals,cnt):r[str(int(k))]=r.get(str(int(k)),0)+int(c)
        ii=np.flatnonzero(cross&both);d=np.linalg.norm(x[ee[ii,0]]-x[ee[ii,1]],axis=1)
        for h,dist in zip(ii,d):
            pair=tuple(sorted((int(u[h]),int(v[h]))));r=paircounts.setdefault(pair,[0,0,0,float('inf')]);r[0]+=1;r[1]+=int(reason[h]==0);r[2]+=int(reason[h]==5);r[3]=min(r[3],float(dist))
        # Stratified per-batch sample; cap globally later, not a random population estimate.
        for mask,target in [(cross&both&(reason==5),samples),(~cross&(reason==0),within)]:
            jj=np.flatnonzero(mask);jj=jj[np.linspace(0,len(jj)-1,min(300,len(jj)),dtype=int)] if len(jj) else jj
            for h in jj:
                target.append([int(ee[h,0]),int(ee[h,1]),int(u[h]),int(v[h]),int(reason[h]),float(np.linalg.norm(x[ee[h,0]]-x[ee[h,1]])),*diag[h].ravel().tolist()])
    consume(old_e,old_reason,old_diag)
    for f in files:
        with np.load(f) as z:consume(z['edges'],z['reason'],z['diagnostics'])
    all_e=np.concatenate(tested);key=all_e[:,0].astype(np.int64)*n+all_e[:,1];assert len(np.unique(key))==len(key),'duplicate tested arcs'
    pairs=[dict(a=u,b=v,tested=r[0],accepted=r[1],reason5=r[2],min_tested_distance=r[3],size_a=int(size[u]),size_b=int(size[v])) for (u,v),r in paircounts.items()];pairs.sort(key=lambda r:(-r['accepted'],-r['tested']))
    def write(name,rr):
        if rr:
            with (a.out/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
    write('components.csv',rows);write('boundary_pairs.csv',pairs)
    distances=[]
    for i,u in enumerate(top):
        tr=cKDTree(x[lab==u])
        for v in top[i+1:]:distances.append(dict(a=int(u),b=int(v),min_distance=float(tr.query(x[lab==v])[0].min())))
    write('major_component_distances.csv',distances)
    np.savez_compressed(a.out/'boundary_samples.npz',failed=np.asarray(samples).reshape(-1,20),controls=np.asarray(within).reshape(-1,20),catalog_ids=ids,xy_m=x,component=lab)
    result=dict(candidate=stats(cand),reliable=stats(lab),tested=len(key),reason_counts=reasoncounts,cross_candidate=int((lab[e[:,0]]!=lab[e[:,1]]).sum()),stations=stations,top_pairs=pairs[:20],sample_failed=len(samples),sample_controls=len(within))
    (a.out/'summary.json').write_text(json.dumps(result,indent=2));emit('COMPONENT_BOUNDARY',result)
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,12));ax.scatter(*x.T,s=.3,c='lightgray');
    for j in top[:10]:ax.scatter(*x[lab==j].T,s=1,label=f'{j}: {size[j]}')
    for name,s in json.loads((a.project/'plan.json').read_text())['stations'].items():ax.scatter(*s['utm'],marker='*',s=90,c='black');ax.annotate(name,s['utm'])
    ax.set_aspect('equal');ax.set_xlabel('UTM Easting (m)');ax.set_ylabel('UTM Northing (m)');ax.legend(markerscale=4);fig.savefig(a.out/'components.png',dpi=180);plt.close(fig)
    emit('REG_COMPONENT_DIAGNOSIS',dict(status='complete',output=str(a.out)))
if __name__=='__main__':main()
