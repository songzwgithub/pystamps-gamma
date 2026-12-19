"""Versioned measurement store and migration of the actual S68/S73/S74 caches.
All source observations remain unchanged. No GNSS, APS fitting or raster I/O.
"""
from pathlib import Path
import hashlib,json,os,time
import h5py
import numpy as np
from .model import Axis, ObservationBlock, require
from .graph import cycle_audit

SCHEMA='pystamps.measurement.v1'
CONTROL='hengshui_s68_native_control_20261217_224843'
TILES='hengshui_s73_regional_tiles_v1'
ARCS='hengshui_s74_arc_graph_20261218_103955'

def emit(tag,**d):print('['+tag+'] '+json.dumps(d,allow_nan=False),flush=True)
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def axis_of(z):return Axis(z['dates'],z['pairs'],z['train_mask'],float(z['wavelength_m']))
def put(g,k,v):
    a=np.asarray(v)
    if a.dtype.kind=='U':a=a.astype('S')
    g.create_dataset(k,data=a,compression='lzf' if a.ndim and a.size else None,shuffle=bool(a.ndim and a.size))
def stats(x):
    x=np.asarray(x,float);x=x[np.isfinite(x)];return dict(n=int(x.size),median=float(np.median(x)),p95=float(np.quantile(x,.95)),rms=float(np.sqrt(np.mean(x*x)))) if x.size else dict(n=0)
def write_block(g,b,h0,*,lineage,rank,source_id,quality=None):
    b.validate();n=len(b.radar_xy);h0=np.asarray(h0);require(h0.shape==(n,) and np.isfinite(h0).all(),'initial heights');rank=np.asarray(rank,float);require(rank.shape==(n,) and np.isfinite(rank).all(),'rank')
    g.attrs.update(kind=b.kind,lineage=lineage,source_id=source_id,phase_convention='master_times_conjugate_slave',covariance_status='not_calibrated',epoch_representation='canonical_slave_minus_master',spatial_datum='none_raw_observation')
    for k,v in dict(radar_xy=b.radar_xy,xy_m=b.xy_m,direct_complex=b.direct,height_edge_rad_per_m=b.height_edge,initial_height_m=h0,edge_valid=b.edge_valid,rank=rank).items():put(g,k,v)
    if b.epoch is not None:
        put(g,'epoch_phasor',b.epoch.astype('c8'));put(g,'epoch_valid',b.epoch_valid)
    he,err=b.axis.height_epoch(b.height_edge);put(g,'height_epoch_rad_per_m',he);put(g,'geometry_projection_error_rad_per_m',err)
    if b.kind=='DS':put(g,'coherence',abs(b.direct))
    if quality is not None:
        q=g.create_group('quality')
        for k,v in quality.items():require(np.asarray(v).shape[0]==n,'quality shape');put(q,k,v)
    return float(np.max(err,initial=0.))
def read_axis(h):return Axis(h['axis/dates'][:],h['axis/pairs'][:],h['axis/train_mask'][:],float(h.attrs['wavelength_m']))
def read_block(h,path):
    require(h.attrs.get('schema')==SCHEMA,'schema mismatch');g=h[path];return ObservationBlock(read_axis(h),g['radar_xy'][:],g['xy_m'][:],str(g.attrs['kind']),g['direct_complex'][:],g['height_edge_rad_per_m'][:],g['epoch_phasor'][:] if 'epoch_phasor' in g else None,g['epoch_valid'][:] if 'epoch_valid' in g else None).validate()
def source_record(path):return dict(path=str(path.resolve()),size=path.stat().st_size,sha256=sha(path))

def migrate(base,out,*,control=None,tiles=None,arcs=None,expected_tiles=42):
    base=Path(base);out=Path(out);control=Path(control or base/CONTROL);tiles=Path(tiles or base/TILES);arcs=Path(arcs or base/ARCS)
    require(not out.exists(),'output exists; use a new --out');require(all(p.is_dir() and not (p/'INCOMPLETE').exists() for p in (control,tiles,arcs)),'missing/incomplete source')
    require(json.loads((tiles/'summary.json').read_text())['tiles_completed']==expected_tiles,'tile coverage mismatch');paths=[tiles/f'tile_{i:03}.npz' for i in range(1,expected_tiles+1)];require(all(p.is_file() for p in paths),'missing tile')
    out.parent.mkdir(parents=True,exist_ok=True);tmp=out.with_name(out.name+'.incomplete');require(not tmp.exists(),'unfinished output exists; use new --out or inspect incomplete file')
    start=time.monotonic();sources=[source_record(p) for p in (tiles/'summary.json',tiles/'manifest.json',control/'summary.json',arcs/'summary.json') if p.is_file()];inventory=[];lookup={};max_projection=0.;n_valid=0;n_ds=0
    def register(g,src,kind,rad,xy,rank):
        n=len(rad);offset=sum(len(i[2]) for i in inventory);key=(src,kind);require(key not in lookup,'duplicate source');lookup[key]=(offset,n)
        inventory.append((src,kind,np.array(rad),np.array(xy),np.array(rank),g.name))
    with np.load(paths[0],allow_pickle=False) as z:ax=axis_of(z)
    with h5py.File(tmp,'x') as h:
        h.attrs.update(schema=SCHEMA,wavelength_m=ax.wavelength_m,los_factor_mm_per_rad=ax.factor_mm,crs='EPSG:32650',status='incomplete',covariance_status='not_calibrated',note='Native observation archive; no deformation publication')
        a=h.create_group('axis');put(a,'dates',ax.dates);put(a,'pairs',ax.pairs);put(a,'train_mask',ax.train);put(a,'incidence',ax.D)
        from pyproj import Transformer
        trans=Transformer.from_crs(4326,32650,always_xy=True)
        for i,site in enumerate(('HS01','HS02'),1):
            p=control/site/'observations.npz';rp=control/site/'iterative.npz';sources.extend([source_record(p),source_record(rp)])
            with np.load(p,allow_pickle=False) as z,np.load(rp,allow_pickle=False) as r:
                ax.match(axis_of(z));rad=z['radar_xy'];require(np.array_equal(rad,r['radar_xy']) and np.array_equal(ax.dates,r['dates'].astype('U8')) and int(z['reference_index'])==int(r['reference_index']),'control identity');xy=np.column_stack(trans.transform(*z['lon_lat'].T));c=z['raw_complex'].T;ep=ax.epoch_from_ps_edges(c);q=r['quality'].astype(bool);rank=2-z['adi']+10*q;g=h.create_group(f'blocks/control_{site}/ps');b=ObservationBlock(ax,rad,xy,'PS',c,z['height_coefficient_rad_per_m'].T,ep,np.ones(len(rad),bool));max_projection=max(max_projection,write_block(g,b,z['initial_height_m'],lineage='single_look_same_edges',rank=rank,source_id=-i,quality={'legacy_control_pass':q,'adi':z['adi']}));register(g,-i,0,rad,xy,rank)
                lg=g.create_group('legacy_local_solution');lg.attrs.update(reference_index=int(r['reference_index']),datum='independent_local',status='unvalidated_candidate');
                for k in ('los','aps','height','velocity','unwrapped','quality'):put(lg,k,r[k])
        for i,p in enumerate(paths,1):
            sources.append(source_record(p));
            with np.load(p,allow_pickle=False) as z:
                ax.match(axis_of(z));group=h.create_group(f'blocks/tile_{i:03}');put(group,'window',z['window']);rad=z['ps_radar_xy'];xy=z['ps_utm'];rank=2-z['ps_adi'];ep=ax.from_native_epoch(z['ps_phase']);c=z['ps_edge'];err=np.max(abs(ax.edges_from_epoch(ep)*c.conj()-1),initial=0.);require(err<5e-5,'tile PS phase sign mismatch');g=group.create_group('ps');b=ObservationBlock(ax,rad,xy,'PS',c,z['ps_height_coefficient'],ep,np.ones(len(rad),bool));max_projection=max(max_projection,write_block(g,b,z['ps_initial_height'],lineage='single_look_same_edges',rank=rank,source_id=i,quality={'adi':z['ps_adi']}));register(g,i,0,rad,xy,rank)
                rad=z['ds_radar_xy'];xy=z['ds_utm'];ca=z['ds_direct_a'];cb=z['ds_direct_b'];rank=np.nan_to_num(np.median(np.minimum(abs(ca[:,ax.train]),abs(cb[:,ax.train])),axis=1),nan=-1.);q={k:z[k] for k in ('direct_eligible','temporal_eligible','cross_support_eligible','strict_eligible','split_holdout_rms','split_holdout_n')};dg=group.create_group('ds');dg.attrs.update(representation_policy='direct and linked are alternatives; A/B share acquisitions and spatial correlation',covariance_status='not_calibrated');idx=z['ds_look_indices'];ma=z['ds_look_mask_a'];mb=z['ds_look_mask_b'];require(idx.shape==ma.shape==mb.shape and idx.shape[0]==len(rad) and not np.any(ma&mb),'DS support conflict');win=z['window'];require(np.all(idx>=0) and np.all(idx<int(win[2])*int(win[3])),'support outside tile');put(dg,'look_indices',idx);put(dg,'look_mask_a',ma);put(dg,'look_mask_b',mb)
                for s,c,m in [('a',ca,ma),('b',cb,mb)]:
                    ep=ax.from_native_epoch(z['ds_emi_phase_'+s]);valid=z['ds_emi_valid_'+s].astype(bool);ep[~valid]=np.nan+1j*np.nan;looks=z['ds_looks_'+s];require(np.array_equal(looks,m.sum(1)),'support count mismatch');g=dg.create_group(s);b=ObservationBlock(ax,rad,xy,'DS',c,z['ds_height_coefficient_'+s],ep,valid);max_projection=max(max_projection,write_block(g,b,z['ds_initial_height_'+s],lineage=f'tile_{i:03}_support_{s}_shared_direct_linked',rank=rank,source_id=i,quality={**q,'looks_count':looks,'emi_score':z['ds_emi_score_'+s],'emi_gap':z['ds_emi_gap_'+s],'geometry_bound_rad_50m':z['ds_geometry_bound_'+s]}));n_valid+=int(valid.sum());n_ds+=len(rad)
                register(dg,i,1,rad,xy,rank)
            if i%7==0 or i==expected_tiles:emit('R1_IMPORT',tiles=i,total=expected_tiles)
        # Preserve every source occurrence; select a canonical catalog view using
        # training-only rank and control quality, not validation residuals.
        cat=h.create_group('catalog');rad=np.concatenate([x[2] for x in inventory]);xy=np.concatenate([x[3] for x in inventory]);rank=np.concatenate([x[4] for x in inventory]);src=np.concatenate([np.full(len(x[2]),x[0],int) for x in inventory]);kind=np.concatenate([np.full(len(x[2]),x[1],int) for x in inventory]);idx=np.concatenate([np.arange(len(x[2])) for x in inventory]);key=np.column_stack((rad,kind));_,inverse=np.unique(key,axis=0,return_inverse=True);inverse=inverse.reshape(-1);j=np.lexsort((np.arange(len(rad)),-rank,inverse));primary=j[np.r_[True,np.diff(inverse[j])!=0]]
        for k,v in dict(radar_xy=rad,xy_m=xy,source_id=src,source_index=idx,kind=kind,canonical_index=primary,identity_group=inverse,source_group_paths=np.array([x[5] for x in inventory]),source_group_ids=np.array([[x[0],x[1]] for x in inventory])).items():put(cat,k,v)
        # S74 provenance references its original tile/support, never substitute
        # the newly selected catalog primary for an existing arc endpoint.
        p=arcs/'arc_candidates.npz';sources.append(source_record(p))
        with np.load(p,allow_pickle=False) as z:
            require(np.array_equal(z['dates'].astype('U8'),ax.dates) and np.array_equal(z['pairs'],ax.pairs) and np.array_equal(z['train_mask'],ax.train),'S74 axis mismatch');s=z['tile_source'];k=z['kind'];j=z['source_index'];n=len(s);mapping=np.empty(n,int)
            for u,v in set(zip(s.tolist(),k.tolist())):
                a,b=lookup[(u,v)];m=(s==u)&(k==v);require(np.all(j[m]>=0) and np.all(j[m]<b),'S74 source index out of bounds');mapping[m]=a+j[m]
            require(np.array_equal(rad[mapping],z['radar_xy']) and np.array_equal(kind[mapping],k) and np.allclose(xy[mapping],z['utm'],atol=1e-5,rtol=0),'S74 source identity mismatch');e=z['edges'];ok=z['accepted'];y=z['relative_total_los_mm'];hold=z['cross_holdout_rad'];require(y.shape==(len(e),2,ax.T),'legacy arc LOS layout');quality=-np.max(hold,axis=1);g=cycle_audit(n,e,ok,y[:,0],quality);lg=h.create_group('legacy_arcs');lg.attrs.update(status='candidate_only',datum='physical_arc_difference',contains_aps=True,integer_hypotheses='not_archived_exactly',virtual_endpoint_edges=False,covariance_status='not_calibrated');put(lg,'catalog_occurrence_index',mapping)
            for name in z.files:
                if name not in ('dates','pairs','train_mask'):put(lg,name,z[name])
            gg=h.create_group('physical_graph');
            for name,v in g.items():put(gg,name,v)
            size=g['component_size'];red=g['component_redundancy'];lab=g['component'];site=z['site'];report=dict(arc_nodes=n,candidate_arcs=len(e),accepted_arcs=int(ok.sum()),components=len(size),isolated_nodes=int((size==1).sum()),nontrivial_components=int((size>1).sum()),redundant_components=int((red>0).sum()),largest_component=int(size.max()),cycle_count=int(red.sum()),cycle_los_rms_mm=stats(g['cycle_los_rms_mm']),site_components={str(i):int(len(np.unique(lab[site==i]))) for i in (1,2)},cross_site_physical_components=int(len(np.intersect1d(lab[site==1],lab[site==2]))))
        h.attrs['status']='complete_observation_migration';h.create_dataset('source_manifest_json',data=json.dumps(sources,ensure_ascii=False),dtype=h5py.string_dtype('utf-8'));h.flush()
    os.replace(tmp,out);result=dict(status='R1_complete_not_production',output=str(out),dates=ax.T,edges=ax.E,linked_information_rank_max=ax.T-1,source_occurrences=len(rad),unique_point_identities=len(primary),ds_supports=n_ds,valid_linked_supports=n_valid,max_geometry_projection_error_rad_per_m=max_projection,raster_read_calls=0,seconds=time.monotonic()-start,**report);side=out.with_suffix('.json');side.write_text(json.dumps(result,indent=2,allow_nan=False));emit('R1_DONE',**result);return result
