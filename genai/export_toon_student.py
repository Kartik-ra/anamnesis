# Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
"""Export the Kaggle-trained cartoon network (toon_student.pt) to ONNX for the browser.

usage: python export_toon_student.py <toon_student.pt> <out.onnx>
"""
import sys, importlib.util, os, time
import torch
here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('ts', os.path.join(here, '..', 'kaggle', 'toon_student', 'toon_student.py'))
ts = importlib.util.module_from_spec(spec); spec.loader.exec_module(ts)
net = ts.Student()
if sys.argv[1] != '-':
    net.load_state_dict(torch.load(sys.argv[1], map_location='cpu'))
net.eval()
x = torch.rand(1, 3, 256, 256)
torch.onnx.export(net, x, sys.argv[2], opset_version=17, input_names=['image'], output_names=['cartoon'],
                  dynamic_axes={'image': {0: 'n', 2: 'h', 3: 'w'}, 'cartoon': {0: 'n', 2: 'h', 3: 'w'}}, dynamo=False)
import onnxruntime as ort
s = ort.InferenceSession(sys.argv[2])
y = s.run(None, {'image': x.numpy()})[0]
with torch.no_grad():
    d = abs(net(x).numpy() - y).max()
t = time.time(); [s.run(None, {'image': x.numpy()}) for _ in range(5)]
print('ok', os.path.getsize(sys.argv[2]) // 1024, 'kB  max diff', float(d), ' cpu ms', round((time.time() - t) / 5 * 1000))
