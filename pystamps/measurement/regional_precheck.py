import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
def emit(k,v):print(f'[{k}]',json.dumps(v,ensure_ascii=False,default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist()),flush=True)
def graph(n,edges):
 e=np.asarray(edges,dtype=int).reshape(-1,2);return connected_components(coo_matrix((np.ones(len(e)),(e[:,0],e[:,1])),shape=(n,n)).tocsr(),directed=False)
def compare(a,b):
 ok=np.isfinite(a)&np.isfinite(b)&(abs(a)>0)&(abs(b)>0)
 if not ok.any():return None
 d=np.angle(a[ok]*np.conj(b[ok]));return float(np.sqrt(np.mean(d*d)))
def selftest():
 assert graph(3,[(0,1)])[0]==2
 assert compare(np.ones(5,complex),np.ones(5,complex))==0
 assert abs(compare(np.ones(5,complex)*1j,np.ones(5,complex))-np.pi/2)<1e-6
 print('[PASS R82 SELFTEST]',flush=True)
def run(tiles_dir, out, roots=(), radius_m=200., phase_rms=.1):
 from types import SimpleNamespace
 a=SimpleNamespace(radius_m=radius_m,phase_rms=phase_rms)
 files=sorted(Path(tiles_dir).glob('tile_*.npz'))
 if not files: raise ValueError('No regional tiles')
 out=Path(out);out.mkdir(parents=True,exist_ok=False);(out/'INCOMPLETE').touch()
 ROOTS=np.asarray(roots,dtype=int).reshape(-1,2)
 tiles=[];base=None;groups={};coords=[];kinds=[];members=[];obs=[];heights=[];keys={};ge=[];ve=[];overlaps=[];schema={}
 for f in files:
  with np.load(f,allow_pickle=False) as z:
   axis=(z['dates'].astype('U8'),z['pairs'],z['train_mask'],z['wavelength_m'])
   if base is None:base=axis;schema={k:list(z[k].shape) for k in z.files}
   assert all(np.array_equal(x,y) for x,y in zip(base,axis)),f'Axis mismatch {f}'
   ids=[];tid=len(tiles)
   for kind,prefix in enumerate(('ps','ds')):
    xy=z[prefix+'_radar_xy'];utm=z[prefix+'_utm'];assert len(xy)==len(utm) and np.isfinite(utm).all()
    phase=z['ps_edge'] if kind==0 else None;hc=z['ps_height_coefficient'] if kind==0 else None
    for j,(r,u) in enumerate(zip(xy,utm)):
     key=(kind,*map(int,r));i=len(coords);coords.append(u);kinds.append(kind);members.append(tid);ids.append(i)
     obs.append(phase[j] if kind==0 else None);heights.append(hc[j] if kind==0 else None)
     for old in keys.get(key,[]):
      if members[old]==tid:continue
      ge.append((old,i));rms=compare(obs[old],obs[i]) if kind==0 else None
      hd=float(np.max(np.abs(heights[old]-heights[i]))) if kind==0 else None
      accepted=rms is not None and rms<=a.phase_rms and hd is not None and hd<=1e-6 and np.linalg.norm(coords[old]-u)<=1
      if accepted:ve.append((old,i))
      overlaps.append(dict(tile_a=members[old],tile_b=tid,kind=kind,radar=list(key[1:]),phase_rms=rms,height_max=hd,accepted=accepted))
     keys.setdefault(key,[]).append(i)
   ids=np.array(ids);u=np.asarray([coords[i] for i in ids]);pairs=cKDTree(u).query_pairs(a.radius_m,output_type='ndarray');ge.extend(map(tuple,ids[pairs]));tiles.append(dict(file=str(f),points=len(ids),ps=int(sum(kinds[i]==0 for i in ids))))
   emit('R82_TILE',dict(tile=f.name,points=len(ids),geometric_edges=len(pairs)))
 n=len(coords);ng,lg=graph(n,ge);nv,lv=graph(n,ve);roots=[keys.get((0,*map(int,r)),[]) for r in ROOTS];sizes=np.bincount(lg)
 summary=dict(tiles=len(tiles),points=n,unique_radar_kind=len(keys),geometric_components=ng,largest_geometric=int(sizes.max()),overlap_ps=sum(x['kind']==0 for x in overlaps),overlap_ds=sum(x['kind']==1 for x in overlaps),accepted_ps_overlap=len(ve),verified_identity_components=nv,roots=[dict(radar=r.tolist(),matches=len(ids),geometric_components=sorted(set(map(int,lg[ids])))) for r,ids in zip(ROOTS,roots)],roots_geometrically_connected=bool(roots and set.intersection(*(set(lg[ids]) for ids in roots))),status='geometric_only_local_phase_arcs_not_validated',radius_m=a.radius_m,phase_rms_threshold_rad=a.phase_rms)
 (out/'summary.json').write_text(json.dumps(summary,indent=2));(out/'overlaps.json').write_text(json.dumps(overlaps,default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist()));(out/'schema.json').write_text(json.dumps(schema,indent=2));(out/'tiles.json').write_text(json.dumps(tiles,indent=2));np.savez_compressed(out/'graph.npz',xy_m=coords,kind=kinds,tile=members,geometric_edges=np.asarray(ge,dtype=np.int64).reshape(-1,2),verified_overlap_edges=np.asarray(ve,dtype=np.int64).reshape(-1,2),geometric_component=lg)
 (out/'INCOMPLETE').unlink();emit('R82_RESULT',summary);return summary

