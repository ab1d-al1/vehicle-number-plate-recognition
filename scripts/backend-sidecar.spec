from pathlib import Path
from PyInstaller.utils.hooks import copy_metadata

root = Path(SPECPATH).parent
parseq = root / 'third_party' / 'parseq'
datas = [(str(root / 'configs/models.yaml'), 'configs'),
         (str(parseq / 'LICENSE'), 'licenses/parseq'),
         (str(parseq / 'NOTICE'), 'licenses/parseq')]
for package in ['torch', 'torchvision', 'timm', 'pytorch-lightning', 'torchmetrics', 'lightning-utilities']:
    datas += copy_metadata(package)
a = Analysis([str(root / 'scripts/sidecar_start.py')], pathex=[str(root), str(parseq)],
             datas=datas, excludes=['IPython', 'jupyter', 'notebook', 'tensorboard', 'pytest'],
             hiddenimports=['uvicorn.logging', 'uvicorn.protocols.http.h11_impl',
                            'uvicorn.lifespan.on', 'uvicorn.loops.asyncio'])
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name='alpr-backend', console=True)
# Some upstream packages include sample checkpoints. Never ship those either.
data = [item for item in a.datas if Path(item[0]).suffix.lower() not in {'.pt', '.pth', '.ckpt', '.onnx'}]
coll = COLLECT(exe, a.binaries, data, name='alpr-sidecar')
