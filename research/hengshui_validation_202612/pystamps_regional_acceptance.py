#!/usr/bin/env python3
"""Read-only deployment preflight for regional pySTAMPS candidate acceptance.
Checks real input identities, file sizes, DEM looks, existing validation files and
R3 full-scene resource scale. Does not read SAR arrays, modify source, or solve.
"""
import argparse, csv, importlib.util, json, os, re, shutil, sys, tempfile
from pathlib import Path
from datetime import datetime

PROJECTS={
 'ningbo':dict(root='/mnt/ningbo_process/ds',rslc='RSLC',dem='DEM1/20250221.hgt',ref='20250221',looks=[2,10],expected=75,
              leveling='pystamps_scn_krig_exact/outputs/leveling_validation',
              comparisons=['pystamps_scn_krig_exact/outputs/data/corrected_timeseries.h5','pystamps_scn_krig_exact/outputs/gis_ningbo_cut/vertical_deformation_cut.gpkg']),
 'p69':dict(root='/mnt/vol-gdc28n1r/insar/cangzhou_P69',rslc='RSLC_cropped',dem='DEM_prep/20210211.hgt',ref='20210211',looks=[1,4],expected=257,
            leveling=None,comparisons=['pystamps_run_20260913/FINAL_QGIS_VECTOR/insar_all_epochs.gpkg'])}

def emit(tag, x): print('['+tag+'] '+json.dumps(x,ensure_ascii=False,allow_nan=False),flush=True)
def par(p):
    return {k.strip():v.strip() for line in p.read_text(errors='replace').splitlines() if ':' in line for k,v in [line.split(':',1)] if v.strip()}
def value(d,k,typ=float): return typ(d[k].split()[0])
def day(s):
    try: datetime.strptime(s,'%Y%m%d');return True
    except ValueError:return False

def starts(n,k,overlap):
    if n<=k:return 1
    return len(set(range(0,n-k+1,k-overlap))|{n-k})
def data_file(p):
    rec={'path':str(p),'bytes':p.stat().st_size}
    if p.suffix.lower() in ('.csv','.tsv','.txt'):
        for encoding in ('utf-8-sig','gb18030'):
            try:
                with p.open(encoding=encoding,newline='') as f:
                    sample=f.read(8192);f.seek(0)
                    try:dialect=csv.Sniffer().sniff(sample,delimiters=',;\t')
                    except csv.Error:dialect=csv.excel
                    r=csv.reader(f,dialect);rec['header']=next(r,[])[:80];rec['rows_after_first']=sum(1 for row in r if row and any(v.strip() for v in row));rec['encoding']=encoding
                break
            except (UnicodeError,csv.Error):continue
    return rec

def candidates(root,project):
    # Walk only known validation output folder and project-local validation dirs.
    locs=[]
    if project['leveling']:locs.append(root/project['leveling'])
    for p in root.iterdir():
        if p.is_dir() and re.search(r'gnss|level|水准|分层标|validation|验证',p.name,re.I):locs.append(p)
    files=set()
    for loc in locs:
        if not loc.is_dir():continue
        for dirpath,dirs,names in os.walk(loc):
            rel=Path(dirpath).relative_to(loc)
            if len(rel.parts)>=3:dirs[:]=[]
            for n in names:
                p=Path(dirpath)/n
                if p.suffix.lower() in ('.csv','.tsv','.txt','.xlsx','.xls','.gpkg','.shp','.h5','.npz') and p.is_file():files.add(p)
    # These are file candidates, not verified independent survey truth.
    return [data_file(p) for p in sorted(files)[:100]]

def inspect(root,pr,ref=None,dem_path=None,looks=None):
    root=Path(root);ref=ref or pr['ref'];looks=looks or pr['looks'];rs=root/pr['rslc'];dp=Path(dem_path) if dem_path else root/pr['dem']
    r={'root':str(root),'reference':ref,'rslc_dir':str(rs),'dem':str(dp),'dem_looks_yx':looks,'blockers':[]}
    if not root.is_dir():r['blockers'].append('project_root_missing');return r
    pp=rs/(ref+'.rslc.par');rp=rs/(ref+'.rslc')
    if not pp.is_file() or not rp.is_file():r['blockers'].append('reference_rslc_or_par_missing')
    if not dp.is_file():r['blockers'].append('explicit_dem_missing')
    if pp.is_file():
        try:
            p=par(pp);nx=value(p,'range_samples',int);ny=value(p,'azimuth_lines',int);r['shape_yx']=[ny,nx];r['reference_parameters']={k:p[k] for k in ('image_format','range_samples','azimuth_lines','range_pixel_spacing','azimuth_pixel_spacing','center_longitude','center_latitude','radar_frequency','start_time','center_time','azimuth_line_time','near_range_slc','azimuth_deskew') if k in p}
            assert nx>0 and ny>0
            fmt=p.get('image_format','').split()[0].upper();bpp={'SCOMPLEX':4,'FCOMPLEX':8}.get(fmt)
            if bpp is None:r['blockers'].append('unsupported_reference_format')
            if rp.is_file() and bpp and rp.stat().st_size!=nx*ny*bpp:r['blockers'].append('reference_size_mismatch')
            dates=[];bad=[];geom=[];bytes_total=0;par_fields=('range_samples','azimuth_lines','image_format','radar_frequency','range_pixel_spacing','azimuth_line_time','near_range_slc')
            for f in sorted(rs.glob('????????.rslc')):
                s=f.stem
                if not day(s):continue
                dates.append(s);bytes_total+=f.stat().st_size;qf=rs/(s+'.rslc.par')
                if not qf.is_file():bad.append([s,'par_missing']);continue
                try:
                    q=par(qf);sx=value(q,'range_samples',int);sy=value(q,'azimuth_lines',int);sf=q.get('image_format','').split()[0].upper();sb={'SCOMPLEX':4,'FCOMPLEX':8}.get(sf)
                    if (sx,sy)!=(nx,ny) or not sb or f.stat().st_size!=sx*sy*sb:bad.append([s,'shape_format_or_size_mismatch'])
                    if abs(value(q,'radar_frequency')-value(p,'radar_frequency'))>=1000:bad.append([s,'frequency_mismatch'])
                    for field in ('range_pixel_spacing','azimuth_line_time','near_range_slc'):
                        if field in q and field in p and abs(value(q,field)-value(p,field))>max(1e-8,abs(value(p,field))*1e-8):geom.append([s,field,value(q,field),value(p,field)])
                except (KeyError,ValueError,IndexError) as e:bad.append([s,'parameter_parse',str(e)])
            r.update(dates=dates,actual_dates=len(dates),expected_dates=pr['expected'],stack_bytes=bytes_total,invalid_acquisitions=bad,geometry_parameter_differences=geom[:30],geometry_difference_count=len(geom))
            if len(dates)!=pr['expected']:r['blockers'].append('acquisition_count_not_expected')
            if bad:r['blockers'].append('invalid_acquisitions')
            if geom:r['blockers'].append('reference_grid_parameter_differences_require_review')
            ly,lx=map(int,looks);dy,dx=ny//ly,nx//lx;expected=dy*dx*4
            r['dem_check']={'expected_shape_yx':[dy,dx],'expected_bytes':expected,'actual_bytes':dp.stat().st_size if dp.is_file() else None,'size_match':dp.is_file() and dp.stat().st_size==expected,'convention':'big-endian float32; explicit multilook centers; file size does not establish reference provenance'}
            if not r['dem_check']['size_match']:r['blockers'].append('dem_size_mismatch')
            # Exact interior bounds for R3 RadarDEM bilinear interpolation.
            xmin=(lx-1+1)//2;ymin=(ly-1+1)//2;xmax=((2*lx*(dx-1)+lx-1)//2);ymax=((2*ly*(dy-1)+ly-1)//2)
            w=xmax-xmin+1;h=ymax-ymin+1;T=len(dates);E=max(0,3*T-6)
            tile_count=starts(w,320,28)*starts(h,128,14)
            r['r3_resource_plan']={'interior_window':[xmin,ymin,w,h],'pixels':w*h,'tiles_320x128':tile_count,'tile_acquisition_reads':tile_count*T,'edges_lag_1_2_3':E,'default_max_tiles':100,'default_max_arcs':650000,'raw_complex_stack_lower_bound_GiB':w*h*T*4/2**30,'warning':'current R3 has global in-memory solver and finite tile/arc budgets; do not launch whole scene by just increasing limits'}
            r['config_template']={'rslc_dir':str(rs),'dem':str(dp),'reference':ref,'dem_looks_yx':looks,'dates':dates,'expected_dates':T,'device':'cpu','batch':32,'cell_m':50.,'radius_m':200.,'max_arcs':650000,'window':None,'note':'window requires a verified validation footprint and common datum; not a runnable whole-scene config'}
        except (KeyError,ValueError,IndexError,AssertionError) as e:r['blockers'].append('reference_parameter_parse:'+str(e))
    r['validation_file_candidates']=candidates(root,pr)
    r['historical_comparison_files']=[{'path':str(root/p),'exists':(root/p).is_file(),'bytes':(root/p).stat().st_size if (root/p).is_file() else None} for p in pr['comparisons']]
    r['validation_status']='requires surveyed coordinates, date interval, units, datum and support match; candidates are not truth labels'
    r['disk_free_GiB']=shutil.disk_usage(root).free/2**30
    return r

def selftest():
    with tempfile.TemporaryDirectory() as td:
        root=Path(td);(root/'RSLC').mkdir();(root/'DEM1').mkdir();(root/'validation').mkdir()
        p='range_samples: 40\nazimuth_lines: 20\nimage_format: SCOMPLEX\nradar_frequency: 5405000000 Hz\nrange_pixel_spacing: 2.3 m\nazimuth_line_time: 0.002 s\nnear_range_slc: 800000 m\n'
        for s in ('20200101','20200113'):
            (root/'RSLC'/f'{s}.rslc.par').write_text(p);(root/'RSLC'/f'{s}.rslc').write_bytes(bytes(40*20*4))
        (root/'DEM1'/'20200101.hgt').write_bytes(bytes(4*10*4));(root/'validation'/'level.csv').write_text('id,lon,lat,rate\na,121,29,-5\n')
        cfg=dict(rslc='RSLC',dem='DEM1/20200101.hgt',ref='20200101',looks=[2,10],expected=2,leveling='validation',comparisons=[])
        q=inspect(root,cfg);assert not q['blockers'],q;assert q['dem_check']['size_match'];assert q['validation_file_candidates'][0]['rows_after_first']==1;assert q['r3_resource_plan']['interior_window']==[5,1,30,18],q['r3_resource_plan'];(root/'RSLC'/'20200113.rslc').write_bytes(b'x');assert 'invalid_acquisitions' in inspect(root,cfg)['blockers']
    emit('REGIONAL_SELFTEST',{'passed':True,'checks':['file sizes','explicit DEM looks and interpolation interior','acquisition count','validation CSV inventory','truncated RSLC rejection']})

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',choices=['auto','ningbo','p69'],default='auto');p.add_argument('--root',type=Path);p.add_argument('--reference');p.add_argument('--dem',type=Path);p.add_argument('--looks',type=int,nargs=2);p.add_argument('--out',type=Path,default=Path.cwd()/('regional_acceptance_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'.json'));p.add_argument('--selftest',action='store_true');a=p.parse_args();selftest()
    if a.selftest:return
    if a.dataset=='auto' and a.root:p.error('--root requires --dataset')
    if a.looks and min(a.looks)<1:p.error('looks must be positive')
    names=list(PROJECTS) if a.dataset=='auto' else [a.dataset];reports={}
    for name in names:
        pr=PROJECTS[name];r=inspect(a.root or pr['root'],pr,a.reference,a.dem,a.looks);reports[name]=r;emit('REGIONAL_INPUT',{'dataset':name,**{k:v for k,v in r.items() if k not in ('dates','validation_file_candidates','config_template','historical_comparison_files')}});emit('REGIONAL_VALIDATION_FILES',{'dataset':name,'files':r.get('validation_file_candidates',[]),'comparators':r.get('historical_comparison_files',[])})
    runtime={'python':sys.executable,'version':sys.version,'cpu_count':os.cpu_count(),'package_available':{k:importlib.util.find_spec(k) is not None for k in ('numpy','scipy','h5py','pyproj','pystamps','jax')}}
    try:runtime['meminfo']={line.split(':')[0]:line.split(':')[1].strip() for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith(('MemTotal:','MemAvailable:'))}
    except OSError:pass
    out={'runtime':runtime,'datasets':reports,'status':'preflight_only','sar_array_reads':0,'production_solver_changed':False};a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('x') as f:json.dump(out,f,indent=2,ensure_ascii=False,allow_nan=False)
    emit('REGIONAL_READY',{'output':str(a.out),'runtime':runtime,'input_check':{n:not bool(v['blockers']) for n,v in reports.items()},'status':'preflight_only_no_solve'})
if __name__=='__main__':main()
