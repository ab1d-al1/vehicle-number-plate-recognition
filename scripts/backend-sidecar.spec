from PyInstaller.utils.hooks import collect_all
from pathlib import Path

ROOT = Path.cwd()
hiddenimports = ['backend.main', 'backend.inference.pipeline', 'strhub']
datas = []
for package in ('strhub',):
    try:
        tmp = collect_all(package)
        datas += tmp[0]
        hiddenimports += tmp[2]
    except Exception:
        pass

datas += [
    (str(ROOT / 'configs'), 'configs'),
    (str(ROOT / 'weights'), 'weights'),
    (str(ROOT / 'third_party' / 'parseq' / 'strhub'), 'strhub'),
]
a = Analysis([str(ROOT / 'backend' / 'main.py')], pathex=[str(ROOT)], datas=datas, hiddenimports=hiddenimports)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, a.binaries, a.datas, name='alpr-backend', console=False)
