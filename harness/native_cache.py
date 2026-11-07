"""Build reusable Matplotlib native fixtures without copying task implementation fixes."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import uuid

from . import swebench_lite as swe

NATIVE_SUFFIXES = {'.c','.cc','.cpp','.h','.hpp','.pyx','.pxd'}


def prepare(tasks, root, environment, host_python, project):
    root, environment = Path(root).resolve(), Path(environment).resolve()
    root.mkdir(parents=True, exist_ok=True)
    python = environment/'bin/python'
    if not python.is_file():
        subprocess.run([host_python,'-m','venv',str(environment)],check=True)
    expected = subprocess.check_output([host_python,'-c',"import sys; print(sys.version_info[:2])"],text=True).strip()
    actual = subprocess.check_output([str(python),'-c',"import sys; print(sys.version_info[:2])"],text=True).strip()
    if expected != actual:
        raise RuntimeError('Host Python differs from the cached environment; choose a fresh --environment-dir')
    abi = subprocess.check_output([str(python),'-c',"import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))"],text=True).strip()
    dependencies = ['numpy<2','pytest>=7','pyparsing==3.0.9','setuptools-scm==7.1.0','pybind11==2.10.4','certifi','wheel']
    pin = environment/'.gatekeeper-native-build-deps'
    if not pin.exists():
        subprocess.run([str(python),'-m','pip','install',*dependencies],check=True)
        subprocess.run([str(python),'-m','pip','uninstall','-y','vcs-versioning'],check=True)
        pin.write_text(json.dumps(dependencies))
    compat = environment/'gatekeeper-freetype-compat.h'
    compat.write_text('#ifndef GK_FT_COMPAT\n#define GK_FT_COMPAT\ntypedef unsigned char Byte;\n#endif\n')
    env = os.environ.copy()
    if sys.platform == 'darwin':
        env['CFLAGS'] = env.get('CFLAGS','') + ' -include ' + shlex.quote(str(compat))
    env['MAKEFLAGS'] = '-j4'
    shared = {}
    for manifest in root.glob('*/without_gatekeeper/native-manifest.json'):
        m = json.loads(manifest.read_text())
        if m.get('freetype') == '2.6.1' and any((manifest.parent/'lib').rglob('*'+abi)):
            shared[m['input_hash']] = manifest.parent
    for task in tasks:
        target = root/task['instance_id']/'without_gatekeeper'
        manifest = target/'native-manifest.json'
        if (manifest.is_file() and json.loads(manifest.read_text()).get('base_commit') == task['base_commit']
                and any((target/'lib').rglob('*'+abi))):
            print('Native fixture cached: '+task['instance_id'],flush=True)
            continue
        source = root/'builds'/(task['instance_id']+'-'+uuid.uuid4().hex[:6])
        source.parent.mkdir(exist_ok=True)
        reference = project/'swebench-lite-host-fixed/workspaces'/task['instance_id']/'without_gatekeeper'
        if not (reference/'.git').is_dir():
            reference = swe._ensure_mirror(Path('~/.cache/gatekeeper-swebench/matplotlib.git').expanduser())
        swe._install_test_patch(reference,source,task)
        paths = [p for p in swe._git(['ls-files'],str(source)).splitlines()
                 if Path(p).suffix in NATIVE_SUFFIXES or p in ('setup.py','setupext.py','pyproject.toml')]
        digest = hashlib.sha256()
        for rel in paths:
            digest.update(rel.encode());digest.update((source/rel).read_bytes())
        key = digest.hexdigest()
        log = source/'native-build.log'
        cached = shared.get(key)
        command = [str(python),'setup.py','--version'] if cached else [str(python),'setup.py','build_ext','--inplace','-j4']
        print(('Reusing identical native inputs: ' if cached else 'Building bundled FreeType/native fixture: ')+task['instance_id'],flush=True)
        with log.open('w') as stream:
            proc = subprocess.run(command,cwd=source,env=env,stdout=stream,stderr=subprocess.STDOUT,timeout=1800)
        if proc.returncode:
            raise RuntimeError('Native build failed; full log: '+str(log)+'\n'+log.read_text()[-2500:])
        binary_source = cached or source
        binaries = sorted((binary_source/'lib').rglob('*'+abi))
        if not binaries:
            raise RuntimeError('Native build produced no extension binaries')
        target.mkdir(parents=True,exist_ok=True)
        for rel in paths:
            dest=target/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source/rel,dest)
        for binary in binaries:
            dest=target/binary.relative_to(binary_source);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(binary,dest)
        version=source/'lib/matplotlib/_version.py'
        if not version.is_file():
            raise RuntimeError('Native build did not generate version metadata')
        shutil.copy2(version,target/'lib/matplotlib/_version.py')
        # Validate renderer version against the fresh source plus these binaries.
        for binary in (target/'lib').rglob('*.so'):
            shutil.copy2(binary,source/binary.relative_to(target))
        checkenv=dict(env,PYTHONPATH=str(source/'lib'),MPLBACKEND='Agg',MPLCONFIGDIR=str(environment/'mpl-config'))
        check=subprocess.run([str(python),'-c','from matplotlib import ft2font; print(ft2font.__freetype_version__)'],cwd=source,env=checkenv,text=True,capture_output=True)
        if check.returncode or check.stdout.strip()!='2.6.1':
            raise RuntimeError('Native fixture renderer mismatch: '+check.stdout+check.stderr)
        swe._save_json(manifest,dict(base_commit=task['base_commit'],input_hash=key,freetype='2.6.1',
                                    build_source=str(source),build_log=str(log),native_file_count=len(binaries),abi=abi))
        shared[key]=target
        print('Native fixture ready: '+task['instance_id']+' (FreeType 2.6.1)',flush=True)
