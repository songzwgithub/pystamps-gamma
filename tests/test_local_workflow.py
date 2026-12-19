import json
from pystamps.measurement import local_workflow as w

def test_resume(tmp_path,monkeypatch):
    d=tmp_path/'tiles/site_1_tile_0';(d/'native').mkdir(parents=True)
    (d/'physical.h5').write_bytes(b'physical');(d/'native/observations.h5').write_bytes(b'native')
    c=tmp_path/'config.json';c.write_text(json.dumps(dict(tiles_source='tiles',sites=[1],tiles={'1':[0]})))
    calls=[]
    def mosaic(c,o):
        calls.append('m');o.mkdir();(o/'postprocess.json').write_text('{}');(o/'site_1_los.h5').touch()
    def aps(c,o):
        calls.append('a');(o/'quality').mkdir(parents=True);(o/'products').mkdir();(o/'summary.json').write_text('{}');(o/'quality/site_1_summary.json').write_text('{"status":"internal_checks_pass"}');(o/'products/site_1_comparison.npz').touch()
    monkeypatch.setattr(w.local_mosaic,'run',mosaic);monkeypatch.setattr(w.local_pipeline,'run',aps)
    w.run(c,tmp_path/'out');w.run(c,tmp_path/'out',True);assert calls==['m','a']
