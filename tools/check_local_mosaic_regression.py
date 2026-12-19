import h5py,numpy as np,sys
from pathlib import Path
old,new=map(Path,sys.argv[1:3])
for s in (1,2):
 with h5py.File(old/f'site_{s}_los.h5') as a,h5py.File(new/f'site_{s}_los.h5') as b:
  for k in ('dates','radar_xy_kind','gauge','selected/valid','selected/source_rep','selected/source_tile','selected/source_ref','selected/source_index'):
   assert np.array_equal(a[k][:],b[k][:]),(s,k)
  assert a.attrs['main_gauge']==b.attrs['main_gauge']
  for k in ('selected/total_los_mm','selected/corrected_los_mm'):
   assert np.allclose(a[k][:],b[k][:],atol=1e-7,rtol=0,equal_nan=True),(s,k)
  print('[PASS MOSAIC REGRESSION]',s,flush=True)
