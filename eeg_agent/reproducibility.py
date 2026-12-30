"""Deterministic provenance manifests and collision-resistant file cache."""
from __future__ import annotations
import hashlib, json, os, platform, sys, time
from datetime import datetime, timezone
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path

from .locking import exclusive_file


def sha256_file(path: str|Path, *, chunk=1024*1024)->str:
    h=hashlib.sha256()
    with open(path,'rb') as f:
        while data:=f.read(chunk):h.update(data)
    return h.hexdigest()


def source_paths(source: Path, *, data_root: Path|None=None, extras=(), upload_root: Path|None=None):
    """Validate EEG recording and known external file-format companions.

    BrainVision VHDR refers to binary EEG and marker files. EEGLAB SET may
    reference a matching FDT. Caching only the header would be unsafe.
    """
    source=source.resolve(strict=True)
    paths=[source]
    if source.suffix.lower()=='.vhdr':
        with source.open('rb') as stream:
            raw=stream.read(4 * 1024 * 1024 + 1)
        if len(raw)>4 * 1024 * 1024:
            raise ValueError("BrainVision header is too large to validate")
        try:
            header=raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            header=raw.decode("latin-1")
        for row in header.splitlines():
            if '=' in row:
                key,value=[v.strip() for v in row.split('=',1)]
                if key.lower() in ('datafile','markerfile') and value:
                    paths.append((source.parent/value).resolve(strict=True))
    elif source.suffix.lower()=='.fif':
        import mne
        from mne._fiff.constants import FIFF
        from mne._fiff.open import fiff_open
        from mne._fiff.tag import read_tag
        from mne._fiff.tree import dir_tree_find

        # A final part has no successor. Checking raw.filenames alone would
        # accept its trailing samples as a whole recording. Inspect references
        # in this file before allowing MNE to follow any external link.
        message="Unsupported split FIF recording. Export a single recording before processing."
        handle,tree,_=fiff_open(source,preload=False,verbose="ERROR")
        with handle:
            for block in dir_tree_find(tree,FIFF.FIFFB_REF):
                for entry in block.get("directory") or []:
                    if entry.kind==FIFF.FIFF_REF_ROLE:
                        role=read_tag(handle,entry.pos).data.item()
                        if role in (FIFF.FIFFV_ROLE_PREV_FILE,FIFF.FIFFV_ROLE_NEXT_FILE):
                            raise ValueError(message)
        with mne.io.read_raw_fif(source, preload=False, verbose='ERROR') as raw:
            if len(raw.filenames)!=1 or Path(raw.filenames[0]).resolve()!=source:
                raise ValueError(message)
    elif source.suffix.lower()=='.set':
        # Match the reader's nested EEG structs, embedded data and fallback
        # to a renamed .fdt. Reading just a same-stem file misses EEG.data.
        from mne.io.eeglab.eeglab import _check_eeglab_fname, _check_load_mat
        recording = _check_load_mat(str(source), uint16_codec=None)
        if isinstance(recording.data, str):
            sidecar = Path(_check_eeglab_fname(str(source), recording.data)).resolve(strict=True)
            if sidecar != source:
                paths.append(sidecar)
    root=data_root.resolve() if data_root else None
    # An uploaded recording is a separate bundle. Its header must not be
    # allowed to select files belonging to other uploads or analysis jobs.
    bundle_root=root
    if upload_root and source.is_relative_to(upload_root):
        bundle_root=source.parent
    for item in paths:
        if not item.is_file() or (bundle_root and not item.is_relative_to(bundle_root)):
            raise ValueError(f'EEG source companion outside permitted data root: {item}')
    for extra in extras:
        if extra:
            item=Path(extra).resolve(strict=True)
            if not item.is_file() or (root and not item.is_relative_to(root)):
                raise ValueError(f'EEG source companion outside permitted data root: {item}')
            paths.append(item)
    return paths


def source_bundle(source: Path, *, data_root: Path|None=None, extras=(), upload_root: Path|None=None):
    paths=source_paths(source, data_root=data_root, extras=extras, upload_root=upload_root)
    return fingerprint_paths(paths)


def fingerprint_paths(paths):
    """Hash already checked paths in their original source/companion order."""
    return [{'path':str(item),'size_bytes':item.stat().st_size,
             'sha256':sha256_file(item)} for item in paths]


def json_write_atomic(path: str|Path, data: dict):
    dest=Path(path); dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_name(dest.name+f'.{os.getpid()}.{time.time_ns()}.tmp')
    try:
        tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False,default=str,allow_nan=False),encoding='utf-8')
        os.replace(tmp,dest)
    finally:tmp.unlink(missing_ok=True)


def environment_info():
    packages={}
    for name in ('numpy','scipy','mne','pandas','pydantic','mne-connectivity'):
        try:packages[name]=version(name)
        except PackageNotFoundError:packages[name]=None
    # Source checkouts can run directly, without distribution metadata.
    from . import __version__
    packages['brainvela-core'] = __version__
    return {'python':sys.version.split()[0],'platform':platform.platform(),'packages':packages}


def provenance(source: Path, params:dict, *, algorithm:str, output:Path|None=None, data_root:Path|None=None, extras=(), upload_root:Path|None=None):
    value={'schema_version':1,'algorithm':algorithm,'created_utc':datetime.now(timezone.utc).isoformat(),
           'source_path':str(source),'source_sha256':sha256_file(source),
           'source_bundle':source_bundle(source,data_root=data_root,extras=extras,upload_root=upload_root),
           'source_bytes':source.stat().st_size,'parameters':params,'environment':environment_info()}
    if output and output.is_file():
        value.update({'output_path':str(output),'output_sha256':sha256_file(output),'output_bytes':output.stat().st_size})
    return value


def operation_lock(path: Path, *, timeout=60.0):
    """Guard a cache entry or batch until the worker releases it or exits."""
    return exclusive_file(path, timeout=timeout)


class ArtifactCache:
    def __init__(self,root):
        self.root=Path(root)/'.cache'/'operations';self.root.mkdir(parents=True,exist_ok=True)

    def execute(self,source:Path,params:dict,algorithm:str,compute, *, data_root=None, extras=(),upload_root=None,input_proof=None):
        bundle=source_bundle(source,data_root=data_root,extras=extras,upload_root=upload_root)
        if input_proof is not None and input_proof!=bundle:
            raise ValueError("Input changed after approval. Preview the recording again.")
        source_hash=hashlib.sha256(json.dumps(bundle,sort_keys=True).encode()).hexdigest()
        key_material={'algorithm':algorithm,'source_bundle':bundle,'params':params}
        key=hashlib.sha256(json.dumps(key_material,sort_keys=True,default=str).encode()).hexdigest()
        meta=self.root/(key+'.json')
        with operation_lock(self.root/(key+'.lock')):
            if meta.exists():
                try:
                    record=json.loads(meta.read_text(encoding='utf-8'))
                    result=record['result']
                    # An artifact's bytes must still match cached provenance.
                    file=Path(result['output_npz'])
                    # Every sidecar matters: a lost/corrupted QC/metadata
                    # file must invalidate the cache, not yield a partial hit.
                    sidecars=record.get('sidecar_sha256',{})
                    sidecars_valid=(bool(sidecars) and all(
                        Path(path).is_file() and sha256_file(path)==digest
                        for path,digest in sidecars.items()))
                    if (file.is_file() and sha256_file(file)==record.get('artifact_sha256')
                        and sidecars_valid):
                        result.setdefault('artifact_sha256',{})['provenance_json']=sidecars[record['provenance_json']]
                        return {**result,'cache_hit':True,'cache_key':key,'provenance_json':record['provenance_json']}
                except (ValueError,KeyError,OSError,TypeError,UnicodeError):pass
            result=compute()
            artifact=Path(result['output_npz'])
            prov=provenance(source,params,algorithm=algorithm,output=artifact,data_root=data_root,extras=extras,upload_root=upload_root)
            if bundle != prov['source_bundle']:
                raise ValueError("Input changed during preprocessing. Preview the recording again.")
            prov_path=artifact.with_suffix('.provenance.json')
            json_write_atomic(prov_path,prov)
            sidecars={str(p):sha256_file(p) for k in (
                'output_metadata_json','quality_comparison_json',
                'quality_comparison_csv','quality_comparison_html')
                if result.get(k) for p in [Path(result[k])] if p.is_file()}
            sidecars[str(prov_path)]=sha256_file(prov_path)
            result.setdefault('artifact_sha256',{})['provenance_json']=sidecars[str(prov_path)]
            json_write_atomic(meta,{'source_sha256':source_hash,'artifact_sha256':prov['output_sha256'],
                                    'sidecar_sha256':sidecars,
                                    'provenance_json':str(prov_path),'result':result})
            return {**result,'cache_hit':False,'cache_key':key,'provenance_json':str(prov_path)}
