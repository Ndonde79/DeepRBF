# DeepRBF - Copyright (c) 2026 DeepFusion Geoscience Limited. Licensed under the BSD 3-Clause License (see LICENSE).
"""Process-local Conda DLL setup, before importing NumPy/SciPy/native modules.

Conda BLAS/LAPACK dispatch shims can use LoadLibrary internally. Adding a
Python DLL directory alone does not configure those PATH-based lookups.
"""
import os
from pathlib import Path
import sys

_handles=[]

def configure():
    if os.name!='nt':return
    prefixes=dict.fromkeys((Path(sys.prefix),Path(sys.base_prefix)))
    directories=[directory for prefix in prefixes for directory in (prefix,prefix/'Library/bin',prefix/'DLLs')]
    # 3.5.1: the C:\DeepRBF engine is linked to oneAPI MKL (mkl_rt.3.dll)
    directories+=[Path(os.environ.get('ONEAPI_ROOT',r'C:\Program Files (x86)\Intel\oneAPI'))/'mkl/latest/bin']
    existing=[str(p) for p in directories if p.is_dir()]
    os.environ['PATH']=os.pathsep.join(existing+[os.environ.get('PATH','')])
    for directory in existing:
        _handles.append(os.add_dll_directory(directory))
    os.environ.setdefault('OMP_NUM_THREADS',os.environ.get('DEEPRBF_THREADS') or str(os.cpu_count() or 1))  # 4.1: was a fixed 2
    os.environ.setdefault('MKL_NUM_THREADS','1')

configure()
