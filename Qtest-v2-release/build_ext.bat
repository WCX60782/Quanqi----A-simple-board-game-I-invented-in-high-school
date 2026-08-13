@echo off
rem Rebuild the pybind11 C++ extension (quanqi_tree_ext_v1.pyd) from the
rem current quanqi_mcts.cpp. Clears any stale torch cache first so the
rem rebuild is guaranteed. Run this after editing quanqi_mcts.cpp.
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
cd /d "%~dp0"
del /q "%~dp0quanqi_tree_ext_v1.pyd" 2>nul
rd /s /q "%LOCALAPPDATA%\torch_extensions\torch_extensions\Cache\py313_cu128\quanqi_tree_ext_v1" 2>nul
313.venv\Scripts\python.exe -c "import sys, shutil; sys.path.insert(0,'.'); from pathlib import Path; from torch.utils.cpp_extension import load; dst=Path('quanqi_tree_ext_v1.pyd'); dst.unlink(missing_ok=True); m=load(name='quanqi_tree_ext_v1', sources=[str(Path('quanqi_mcts.cpp').resolve())], extra_cflags=['-O3','-std=c++17','-DQUANQI_PYTHON'], extra_ldflags=['-pthread'], with_cuda=False, verbose=False); shutil.copyfile(Path(m.__file__), dst); print('built ->', dst.resolve())"
