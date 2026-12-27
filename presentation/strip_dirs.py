# Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
import sys, zipfile, shutil
p = sys.argv[1]; tmp = p + '.tmp'
with zipfile.ZipFile(p) as a, zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as b:
    for i in a.infolist():
        if not i.filename.endswith('/'): b.writestr(i, a.read(i))
shutil.move(tmp, p)
