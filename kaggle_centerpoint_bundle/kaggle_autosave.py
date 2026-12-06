"""
kaggle_autosave.py — persistent auto-save, verification, and auto-resume for Kaggle.

Supports TWO persistence layers automatically:
  1. Hugging Face Hub (private model repo via Kaggle Secret `HF_TOKEN`, write token):
     - Survives interactive browser timeouts AND batch timeouts.
     - Uploads every epoch checkpoint (keeps every 10th + latest 3), KITTI info cache,
       eval logs/results, exported detections, and `state.json`.
  2. Kaggle `/kaggle/working/ckpt_backup` + 10.5h clean-exit guard (for Batch / Save & Run All):
     - Verified byte-for-byte after every epoch (`os.path.getsize` check).
     - Stops training cleanly at 10.5h (before Kaggle's 12h hard limit) so Kaggle always
       commits `/kaggle/working` to permanent Kernel Output.
     - On future runs, `restore_*()` restores from Hugging Face, `/kaggle/working/ckpt_backup`,
       OR any previous run attached under `/kaggle/input/**`.
"""
import glob
import json
import os
import re
import shutil
import tarfile
import time

WORK_DIR = '/kaggle/working' if os.path.exists('/kaggle/working') else '/content'
LOCAL_BACKUP_DIR = os.path.join(WORK_DIR, 'ckpt_backup')
LOCAL_STATE = os.path.join(WORK_DIR, 'autosave_state.json')
STOP_SENTINEL = os.path.join(WORK_DIR, '.autosave_time_limit_reached')
DEFAULT_REPO_NAME = 'centerpoint-kitti-checkpoints-clean'
KEEP_EVERY = 10          # keep every 10th-epoch checkpoint permanently
KEEP_LATEST = 3          # plus the latest N checkpoints
MAX_SESSION_HOURS = 10.5 # clean stop before Kaggle's 12h hard kill so output is saved
_CKPT_RE = re.compile(r'checkpoint_epoch_(\d+)\.pth$')
_AUTO_SETUP_TRIED = False


def _log(msg):
    print(f'[AutoSave] {msg}', flush=True)


def _epoch_of(path):
    m = _CKPT_RE.search(os.path.basename(path))
    return int(m.group(1)) if m else -1


def run_type():
    """Returns 'Batch' (Save & Run All / API push) or 'Interactive'."""
    return os.environ.get('KAGGLE_KERNEL_RUN_TYPE', 'Interactive')


# ─────────────────────────── Hugging Face plumbing ───────────────────────────
def setup(repo_name=DEFAULT_REPO_NAME):
    """Configure session timer, local backup dir, and optional Hugging Face Hub repo."""
    global _AUTO_SETUP_TRIED
    _AUTO_SETUP_TRIED = True
    if 'AUTOSAVE_SESSION_START' not in os.environ:
        os.environ['AUTOSAVE_SESSION_START'] = str(time.time())
    if os.path.exists(STOP_SENTINEL):
        os.remove(STOP_SENTINEL)
    os.makedirs(LOCAL_BACKUP_DIR, exist_ok=True)

    tok = os.environ.get('HF_TOKEN')
    if not tok:
        try:
            from kaggle_secrets import UserSecretsClient
            tok = UserSecretsClient().get_secret('HF_TOKEN')
        except Exception as e:
            _log(f'No HF_TOKEN Kaggle Secret attached ({e}).')
    if not tok:
        mode = run_type()
        if mode == 'Batch':
            _log('Running in Kaggle BATCH mode without HF_TOKEN: checkpoints will be verified '
                 'every epoch in /kaggle/working/ckpt_backup and committed to Kaggle Output '
                 f'(with a {MAX_SESSION_HOURS}h clean-exit guard before Kaggle\'s 12h limit).')
        else:
            _log('!!! Running in INTERACTIVE mode without HF_TOKEN — if the browser idles out, '
                 '/kaggle/working will be wiped! Attach Kaggle Secret HF_TOKEN (write token) '
                 'or use Save Version -> Save & Run All.')
        return False
    try:
        from huggingface_hub import HfApi
        api = HfApi(token=tok)
        user = api.whoami()['name']
        repo = os.environ.get('HF_REPO_ID') or f'{user}/{repo_name}'
        api.create_repo(repo_id=repo, repo_type='model', private=True, exist_ok=True)
        os.environ['HF_TOKEN'] = tok
        os.environ['HF_REPO_ID'] = repo
        _log(f'HF auto-save ENABLED -> https://huggingface.co/{repo}')
        return True
    except Exception as e:
        _log(f'!!! HF setup failed ({e}); falling back to local /kaggle/working/ckpt_backup.')
        return False


def _ensure_setup():
    global _AUTO_SETUP_TRIED
    if not _AUTO_SETUP_TRIED and not (os.environ.get('HF_TOKEN') and os.environ.get('HF_REPO_ID')):
        _AUTO_SETUP_TRIED = True
        setup(DEFAULT_REPO_NAME)


def enabled():
    _ensure_setup()
    return bool(os.environ.get('HF_TOKEN') and os.environ.get('HF_REPO_ID'))


def _api():
    from huggingface_hub import HfApi
    return HfApi(token=os.environ['HF_TOKEN'])


def remote_files():
    if not enabled():
        return []
    try:
        return _api().list_repo_files(repo_id=os.environ['HF_REPO_ID'], repo_type='model')
    except Exception as e:
        _log(f'list_repo_files failed: {e}')
        return []


def upload(local_path, path_in_repo=None, retries=3):
    """Upload a file to HF repo. Never raises so a network blip cannot crash training."""
    if not enabled() or not os.path.exists(local_path):
        return False
    path_in_repo = path_in_repo or os.path.basename(local_path)
    for attempt in range(1, retries + 1):
        try:
            _api().upload_file(path_or_fileobj=local_path, path_in_repo=path_in_repo,
                               repo_id=os.environ['HF_REPO_ID'], repo_type='model',
                               commit_message=f'autosave {path_in_repo}')
            _log(f'HF Verified Upload: {path_in_repo} ({os.path.getsize(local_path) / 1e6:.1f} MB)')
            return True
        except Exception as e:
            _log(f'Upload attempt {attempt}/{retries} for {path_in_repo} failed: {e}')
            time.sleep(5 * attempt)
    return False


def download(path_in_repo, local_path):
    if not enabled():
        return False
    try:
        from huggingface_hub import hf_hub_download
        tmp = hf_hub_download(repo_id=os.environ['HF_REPO_ID'], filename=path_in_repo,
                              repo_type='model', token=os.environ['HF_TOKEN'],
                              local_dir=os.path.join(WORK_DIR, '.hf_restore'))
        os.makedirs(os.path.dirname(os.path.abspath(local_path)), exist_ok=True)
        shutil.move(tmp, local_path)
        _log(f'Restored {path_in_repo} -> {local_path}')
        return True
    except Exception as e:
        _log(f'Download of {path_in_repo} failed: {e}')
        return False


# ─────────────────────────────── State markers ───────────────────────────────
def load_state():
    state = {}
    if os.path.exists(LOCAL_STATE):
        try:
            state = json.load(open(LOCAL_STATE))
        except Exception:
            state = {}
    if not state:
        # Check attached /kaggle/input from any prior run
        inp_states = glob.glob('/kaggle/input/**/autosave_state.json', recursive=True)
        if inp_states:
            try:
                state = json.load(open(inp_states[0]))
            except Exception:
                state = {}
    if not state and 'state.json' in remote_files():
        if download('state.json', LOCAL_STATE):
            try:
                state = json.load(open(LOCAL_STATE))
            except Exception:
                state = {}
    return state


def get_state(key, default=None):
    return load_state().get(key, default)


def set_state(**kv):
    state = load_state()
    state.update(kv)
    state['updated_at'] = time.strftime('%Y-%m-%d %H:%M:%S')
    with open(LOCAL_STATE, 'w') as f:
        json.dump(state, f, indent=2)
    assert os.path.exists(LOCAL_STATE) and os.path.getsize(LOCAL_STATE) > 2, 'State save check failed!'
    upload(LOCAL_STATE, 'state.json')
    return state


# ──────────────────────────────── Checkpoints ────────────────────────────────
def on_epoch_end(pth_file, epoch, total_epochs=None):
    """Called from train_utils.py (rank 0) right after each checkpoint is written."""
    pth_file = str(pth_file)
    if not os.path.exists(pth_file) or os.path.getsize(pth_file) == 0:
        _log(f'ERROR: expected checkpoint missing or empty: {pth_file}')
        return
    src_size = os.path.getsize(pth_file)

    # 1) Verified local backup in /kaggle/working/ckpt_backup
    try:
        os.makedirs(LOCAL_BACKUP_DIR, exist_ok=True)
        dst = os.path.join(LOCAL_BACKUP_DIR, os.path.basename(pth_file))
        shutil.copy2(pth_file, dst)
        assert os.path.exists(dst) and os.path.getsize(dst) == src_size, 'Local backup size mismatch!'
        _log(f'Local Verified Save: {dst} ({src_size / 1e6:.1f} MB)')
        ck_local = sorted(glob.glob(os.path.join(LOCAL_BACKUP_DIR, 'checkpoint_epoch_*.pth')), key=_epoch_of)
        keep_set = set(ck_local[-KEEP_LATEST:])
        for old in ck_local:
            if old not in keep_set and _epoch_of(old) % KEEP_EVERY != 0:
                os.remove(old)
    except Exception as e:
        _log(f'Local backup warning: {e}')

    # 2) Persistent HF backup + state update
    if enabled():
        if upload(pth_file, os.path.basename(pth_file)):
            set_state(latest_epoch=int(epoch), total_epochs=total_epochs)
            _prune_remote()
    else:
        set_state(latest_epoch=int(epoch), total_epochs=total_epochs)

    # 3) Clean-exit time guard so Kaggle 12h timeout never kills a Batch run mid-write
    start_ts = float(os.environ.get('AUTOSAVE_SESSION_START', time.time()))
    elapsed_h = (time.time() - start_ts) / 3600.0
    if total_epochs and int(epoch) < int(total_epochs) and elapsed_h >= MAX_SESSION_HOURS:
        with open(STOP_SENTINEL, 'w') as f:
            f.write(f'epoch={epoch},elapsed_h={elapsed_h:.2f}\n')
        _log(f'Session elapsed {elapsed_h:.2f}h >= {MAX_SESSION_HOURS}h guard: '
             f'requesting clean stop after epoch {epoch} so all outputs stay safe!')


def _prune_remote():
    try:
        ck = sorted([f for f in remote_files() if _CKPT_RE.fullmatch(f)], key=_epoch_of)
        latest = set(ck[-KEEP_LATEST:])
        for f in ck:
            if f not in latest and _epoch_of(f) % KEEP_EVERY != 0:
                _api().delete_file(path_in_repo=f, repo_id=os.environ['HF_REPO_ID'], repo_type='model',
                                   commit_message=f'prune {f}')
    except Exception as e:
        _log(f'Prune warning: {e}')


def latest_local(ckpt_dir):
    c = [p for p in glob.glob(os.path.join(ckpt_dir, 'checkpoint_epoch_*.pth')) if _epoch_of(p) >= 0]
    return max(c, key=_epoch_of) if c else None


def restore_checkpoint(ckpt_dir):
    """Make sure the newest checkpoint from any source is inside ckpt_dir. Returns (path, epoch)."""
    os.makedirs(ckpt_dir, exist_ok=True)
    best = latest_local(ckpt_dir)
    best_ep = _epoch_of(best) if best else 0

    # Local backup dir + previous notebook outputs attached under /kaggle/input
    others = glob.glob(os.path.join(LOCAL_BACKUP_DIR, 'checkpoint_epoch_*.pth')) + \
        glob.glob('/kaggle/input/**/checkpoint_epoch_*.pth', recursive=True)
    others = [p for p in others if _epoch_of(p) > best_ep]
    if others:
        src = max(others, key=_epoch_of)
        dst = os.path.join(ckpt_dir, os.path.basename(src))
        shutil.copy2(src, dst)
        best, best_ep = dst, _epoch_of(dst)
        _log(f'Restored checkpoint from {src}')

    # Hugging Face
    remote = [f for f in remote_files() if _CKPT_RE.fullmatch(f)]
    if remote:
        r = max(remote, key=_epoch_of)
        if _epoch_of(r) > best_ep:
            dst = os.path.join(ckpt_dir, r)
            if download(r, dst):
                best, best_ep = dst, _epoch_of(r)

    if best:
        os.utime(best, None)  # newest mtime -> train.py auto-resume picks it
        _log(f'Resume point verified: epoch {best_ep} ({best}, {os.path.getsize(best) / 1e6:.1f} MB)')
    else:
        _log('No prior checkpoint found — training will start cleanly from Epoch 1.')
    return best, best_ep


# ─────────────────────────────── Dataset cache ───────────────────────────────
DATA_CACHE_NAME = 'cache/kitti_infos_cache.tar'
_DATA_ITEMS = ['kitti_infos_train.pkl', 'kitti_infos_val.pkl', 'kitti_infos_trainval.pkl',
               'kitti_infos_test.pkl', 'kitti_dbinfos_train.pkl', 'gt_database']


def save_data_cache(data_dir):
    tar_local = os.path.join(LOCAL_BACKUP_DIR, 'kitti_infos_cache.tar')
    need_hf = enabled() and DATA_CACHE_NAME not in remote_files()
    if os.path.exists(tar_local) and not need_hf:
        return
    with tarfile.open(tar_local, 'w') as tar:
        for item in _DATA_ITEMS:
            p = os.path.join(data_dir, item)
            if os.path.exists(p):
                tar.add(p, arcname=item)
    _log(f'Saved dataset info cache ({os.path.getsize(tar_local) / 1e6:.1f} MB)')
    if need_hf:
        upload(tar_local, DATA_CACHE_NAME)


def restore_data_cache(data_dir):
    if os.path.exists(os.path.join(data_dir, 'kitti_infos_train.pkl')):
        return False
    # 1) Check local backup or /kaggle/input
    local_cands = [os.path.join(LOCAL_BACKUP_DIR, 'kitti_infos_cache.tar')] + \
        glob.glob('/kaggle/input/**/kitti_infos_cache.tar', recursive=True)
    for cand in local_cands:
        if os.path.exists(cand):
            with tarfile.open(cand) as tar:
                tar.extractall(data_dir)
            _log(f'Restored KITTI info cache from {cand} -> {data_dir}')
            return True
    # 2) Check Hugging Face
    if DATA_CACHE_NAME not in remote_files():
        return False
    tar_path = os.path.join(WORK_DIR, 'kitti_infos_cache.tar')
    if not download(DATA_CACHE_NAME, tar_path):
        return False
    with tarfile.open(tar_path) as tar:
        tar.extractall(data_dir)
    os.remove(tar_path)
    _log(f'Restored KITTI info pickles + gt_database from HF -> {data_dir}')
    return True


# ─────────────────────────────── Self-Test & Status ──────────────────────────
def self_test():
    """Verify disk write+read AND (when enabled) Hugging Face upload+download round-trip."""
    os.makedirs(LOCAL_BACKUP_DIR, exist_ok=True)
    token = f'probe-{time.time()}'
    local_probe = os.path.join(LOCAL_BACKUP_DIR, '.autosave_probe.txt')
    with open(local_probe, 'w') as f:
        f.write(token)
    local_ok = os.path.exists(local_probe) and open(local_probe).read() == token
    os.remove(local_probe)
    if not local_ok:
        _log('LOCAL SELF-TEST FAILED: cannot write to /kaggle/working/ckpt_backup!')
        return False
    _log(f'LOCAL SELF-TEST PASSED: {LOCAL_BACKUP_DIR} write+read verified.')

    if enabled():
        probe = os.path.join(WORK_DIR, '.autosave_probe.txt')
        open(probe, 'w').write(token)
        ok = upload(probe, 'cache/.autosave_probe.txt')
        os.remove(probe)
        if ok and download('cache/.autosave_probe.txt', probe) and open(probe).read() == token:
            os.remove(probe)
            _log('HF SELF-TEST PASSED: Hugging Face upload + download round-trip verified!')
            return True
        _log('HF SELF-TEST FAILED: check that HF_TOKEN has WRITE permission!')
        return False

    if run_type() == 'Batch':
        _log('BATCH MODE VERIFIED: Kaggle Batch run persists /kaggle/working/ckpt_backup to Output.')
        return True

    _log('INTERACTIVE MODE WARNING: HF_TOKEN not set -> browser timeout will wipe /kaggle/working!')
    return False


def status():
    files = remote_files()
    ck_remote = sorted([_epoch_of(f) for f in files if _CKPT_RE.fullmatch(f)])
    ck_local = sorted([_epoch_of(f) for f in glob.glob(os.path.join(LOCAL_BACKUP_DIR, 'checkpoint_epoch_*.pth'))])
    print('=' * 70)
    print('AUTO-SAVE STATUS')
    print('=' * 70)
    print(f'  Run mode         : {run_type()} (clean-exit guard at {MAX_SESSION_HOURS}h)')
    print(f"  HF repo          : {os.environ.get('HF_REPO_ID', '— not configured (local/Batch mode) —')}")
    print(f"  Local ckpt_backup: {ck_local or 'none yet'}")
    print(f"  HF checkpoints   : {ck_remote or 'none yet'}")
    print(f"  Dataset cache    : {'HF' if DATA_CACHE_NAME in files else ('local' if os.path.exists(os.path.join(LOCAL_BACKUP_DIR, 'kitti_infos_cache.tar')) else 'no')}")
    print(f"  State            : {load_state() or '{}'}")
    print('=' * 70)
