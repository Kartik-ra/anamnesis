# Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
import onnxruntime as ort, numpy as np, time
so = ort.SessionOptions(); so.log_severity_level = 3
for prov in (['DmlExecutionProvider'], ['CPUExecutionProvider']):
    try:
        s = ort.InferenceSession('models/warping_spade-std.onnx', so, providers=prov)
    except Exception as e:
        print(prov, 'load failed', str(e)[:200]); continue
    ins = s.get_inputs(); print(prov, [(i.name, i.shape) for i in ins], [(o.name,o.shape) for o in s.get_outputs()])
    feed = {i.name: np.random.rand(*[d if isinstance(d,int) else 1 for d in i.shape]).astype(np.float32)*0.1 for i in ins}
    try:
        for k in range(2): s.run(None, feed)
        t=time.time(); n=5
        for k in range(n): out = s.run(None, feed)
        print(prov, 'warp+generator ms/frame:', round((time.time()-t)/n*1000), out[0].shape, float(np.abs(out[0]).mean()))
    except Exception as e:
        print(prov, 'run failed', str(e)[:300])
m = ort.InferenceSession('models/motion_extractor.onnx', so, providers=['DmlExecutionProvider'])
x = np.random.rand(1,3,256,256).astype(np.float32)
for k in range(2): m.run(None, {'img': x})
t=time.time()
for k in range(10): m.run(None, {'img': x})
print('motion extractor DML ms:', round((time.time()-t)/10*1000))
