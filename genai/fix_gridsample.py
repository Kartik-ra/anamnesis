# Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
import onnx
m = onnx.load('models/warping_spade-fix.onnx')
n3 = 0
for n in m.graph.node:
    if n.op_type == 'GridSample3D' or (n.op_type == 'GridSample' and n.domain):
        print('found', n.op_type, n.domain, [(a.name, onnx.helper.get_attribute_value(a)) for a in n.attribute])
        n.op_type = 'GridSample'; n.domain = ''
        keep = {}
        for a in n.attribute:
            v = onnx.helper.get_attribute_value(a)
            keep[a.name] = v.decode() if isinstance(v, bytes) else v
        del n.attribute[:]
        n.attribute.extend([onnx.helper.make_attribute('align_corners', int(keep.get('align_corners', 0))),
                            onnx.helper.make_attribute('mode', 'linear'),
                            onnx.helper.make_attribute('padding_mode', 'zeros')])
        n3 += 1
    elif n.op_type == 'GridSample':
        for a in n.attribute:
            if a.name == 'mode' and a.s == b'bilinear': a.s = b'linear'
print('replaced', n3)
ops = [o for o in m.opset_import if o.domain in ('', 'ai.onnx')]
for o in ops: o.version = max(o.version, 20)
onnx.save(m, 'models/warping_spade-std.onnx')
print('saved')
