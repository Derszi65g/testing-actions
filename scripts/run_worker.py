#!/usr/bin/env python3
"""Generic, secret-free task runner for rclone and object storage transfers."""

import argparse
import base64
import configparser
import json
import os
import re
import shutil
import subprocess
import tempfile
import urllib.parse
import urllib.request


DEFAULT_BT_TRACKERS = [
    "udp://tracker.opentrackr.org:1337/announce",
    "udp://open.stealth.si:80/announce",
    "udp://tracker.torrent.eu.org:451/announce",
    "udp://exodus.desync.com:6969/announce",
    "udp://tracker.openbittorrent.com:6969/announce",
    "https://tracker.tamersunion.org:443/announce",
    "http://tracker.opentrackr.org:1337/announce",
]
TRACKERS_LIST_URL = "https://raw.githubusercontent.com/ngosang/trackerslist/master/trackers_best.txt"


def log(msg: str, quiet: bool) -> None:
    if not quiet:
        print(msg, flush=True)


def write_rclone_conf(tmp_dir: str) -> str:
    raw = os.environ.get("RCLONE_CONF", "").strip()
    if not raw:
        return ""
    if "[" not in raw:
        raw = base64.b64decode("".join(raw.split())).decode("utf-8")

    key_b64 = "".join(os.environ.get("RCLONE_KEY_B64", "").split())
    if key_b64:
        key_path = os.path.join(tmp_dir, "rprivate")
        with open(key_path, "wb") as kf:
            kf.write(base64.b64decode(key_b64))
        os.chmod(key_path, 0o600)

        cp = configparser.ConfigParser(interpolation=None)
        cp.optionxform = str
        cp.read_string(raw)
        for sec in cp.sections():
            if cp.get(sec, "type", fallback="").strip() == "sftp":
                if not cp.has_option(sec, "key_pem"):
                    cp.set(sec, "key_file", key_path)
        conf_path = os.path.join(tmp_dir, "rclone.conf")
        with open(conf_path, "w", encoding="utf-8") as f:
            cp.write(f)
        os.chmod(conf_path, 0o600)
        return conf_path

    conf_path = os.path.join(tmp_dir, "rclone.conf")
    with open(conf_path, "w", encoding="utf-8") as f:
        f.write(raw.rstrip() + "\n")
    os.chmod(conf_path, 0o600)
    return conf_path


def run_cmd(cmd: list[str], quiet: bool) -> None:
    if not quiet:
        subprocess.run(cmd, check=True)
        return
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        tail = "\n".join((res.stderr or "").splitlines()[-15:])
        raise RuntimeError(f"Command failed (rc={res.returncode}): {cmd[0]}\n{tail}")


def extract_archives(raw_dir: str, out_dir: str, quiet: bool, password: str = "") -> list[str]:
    extracted = []
    for root, _, files in os.walk(raw_dir):
        for fn in sorted(files):
            fpath = os.path.join(root, fn)
            low = fn.lower()
            if low.endswith(".rar"):
                m_part = re.search(r"\.part0*(\d+)\.rar$", low)
                if m_part and int(m_part.group(1)) != 1:
                    continue
                cmd = ["unrar", "x", "-o+"]
                if password:
                    cmd.append(f"-p{password}")
                else:
                    cmd.append("-p-")
                cmd.extend([fpath, out_dir + "/"])
                run_cmd(cmd, quiet)
            elif low.endswith((".zip", ".7z")):
                cmd = ["7z", "x", "-y"]
                if password:
                    cmd.append(f"-p{password}")
                cmd.extend([f"-o{out_dir}", fpath])
                run_cmd(cmd, quiet)
            else:
                shutil.copy2(fpath, os.path.join(out_dir, fn))

    for root, _, files in os.walk(out_dir):
        for fn in sorted(files):
            extracted.append(os.path.join(root, fn))
    return extracted


def add_dynamic_drive_remote(
    rclone_conf: str,
    root_id: str,
    template_remote: str = "",
    remote_name: str = "dyn_src",
) -> str:
    if not rclone_conf or not os.path.exists(rclone_conf):
        raise RuntimeError("RCLONE_CONF required for root_id source")

    cp = configparser.ConfigParser(interpolation=None)
    cp.optionxform = str
    cp.read(rclone_conf, encoding="utf-8")

    src_sec = template_remote.strip()
    if not src_sec:
        for sec in cp.sections():
            if cp.get(sec, "type", fallback="").strip() == "drive":
                src_sec = sec
                break
    if not src_sec or not cp.has_section(src_sec):
        raise RuntimeError("No template drive remote found in RCLONE_CONF")

    if cp.has_section(remote_name):
        cp.remove_section(remote_name)
    cp.add_section(remote_name)
    for k, v in cp.items(src_sec):
        if k in ("root_folder_id", "team_drive"):
            continue
        cp.set(remote_name, k, v)
    cp.set(remote_name, "team_drive", "")
    cp.set(remote_name, "root_folder_id", root_id.strip())

    with open(rclone_conf, "w", encoding="utf-8") as f:
        cp.write(f)
    os.chmod(rclone_conf, 0o600)
    return f"{remote_name}:"


def list_rclone_files(remote_dir: str, rclone_conf: str) -> list[str]:
    cmd = ["rclone", "lsf", "--files-only", "--recursive", remote_dir]
    if rclone_conf:
        cmd.extend(["--config", rclone_conf])
    out = subprocess.check_output(cmd, text=True)
    return [line.strip() for line in out.splitlines() if line.strip()]


_HF_EXISTING_CACHE: dict[tuple[str, str], set[str]] = {}


def get_hf_existing_files(api, repo_id: str, repo_type: str) -> set[str]:
    key = (repo_id, repo_type)
    if key not in _HF_EXISTING_CACHE:
        try:
            _HF_EXISTING_CACHE[key] = set(api.list_repo_files(repo_id=repo_id, repo_type=repo_type))
        except Exception:
            _HF_EXISTING_CACHE[key] = set()
    return _HF_EXISTING_CACHE[key]


def all_targets_already_have_file(targets: list[dict], rel_path: str) -> bool:
    if not targets:
        return False
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        return False
    for target in targets:
        if target.get("kind") != "hf":
            return False
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    norm_rel = rel_path.replace(os.sep, "/").lstrip("/")
    for target in targets:
        repo_id = target["repo_id"]
        repo_type = target.get("repo_type", "model")
        dest_dir = target.get("dest_dir", "").strip("/")
        path_in_repo = f"{dest_dir}/{norm_rel}" if dest_dir else norm_rel
        if path_in_repo not in get_hf_existing_files(api, repo_id, repo_type):
            return False
    return True


def upload_to_targets(
    targets: list[dict],
    files: list[str],
    base_root: str,
    rclone_conf: str,
    quiet: bool,
) -> None:
    for target in targets:
        kind = target.get("kind")
        if kind == "rclone":
            cmd = ["rclone", "copy", base_root, target["dest"], "--transfers", "8"]
            if rclone_conf:
                cmd.extend(["--config", rclone_conf])
            run_cmd(cmd, quiet)
        elif kind == "hf":
            token = os.environ.get("HF_TOKEN", "").strip()
            if not token:
                raise RuntimeError("HF_TOKEN missing for hf target")
            from huggingface_hub import HfApi
            from huggingface_hub.utils import disable_progress_bars

            if quiet:
                disable_progress_bars()
            api = HfApi(token=token)
            repo_id = target["repo_id"]
            repo_type = target.get("repo_type", "model")
            dest_dir = target.get("dest_dir", "").strip("/")
            existing = get_hf_existing_files(api, repo_id, repo_type)
            for fpath in files:
                rel = os.path.relpath(fpath, base_root).replace(os.sep, "/")
                path_in_repo = f"{dest_dir}/{rel}" if dest_dir else rel
                if path_in_repo in existing:
                    continue
                api.upload_file(
                    path_or_fileobj=fpath,
                    path_in_repo=path_in_repo,
                    repo_id=repo_id,
                    repo_type=repo_type,
                    commit_message="Upload asset",
                )
                existing.add(path_in_repo)


def _bdecode_next(data: bytes, idx: int) -> tuple[object, int]:
    if idx >= len(data):
        raise ValueError("Unexpected end of bencoded data")
    ch = data[idx:idx + 1]
    if ch == b"i":
        end = data.index(b"e", idx + 1)
        return int(data[idx + 1:end]), end + 1
    if ch == b"l":
        items: list[object] = []
        idx += 1
        while data[idx:idx + 1] != b"e":
            val, idx = _bdecode_next(data, idx)
            items.append(val)
        return items, idx + 1
    if ch == b"d":
        mapping: dict[bytes, object] = {}
        idx += 1
        while data[idx:idx + 1] != b"e":
            key, idx = _bdecode_next(data, idx)
            if not isinstance(key, bytes):
                raise ValueError("Bencoded dict key must be bytes")
            val, idx = _bdecode_next(data, idx)
            mapping[key] = val
        return mapping, idx + 1
    if ch.isdigit():
        colon = data.index(b":", idx)
        length = int(data[idx:colon])
        start = colon + 1
        end = start + length
        if end > len(data):
            raise ValueError("Truncated bencoded byte string")
        return data[start:end], end
    raise ValueError(f"Invalid bencode token at index {idx}")


def bdecode(data: bytes) -> object:
    val, end = _bdecode_next(data, 0)
    if end != len(data):
        raise ValueError("Trailing bytes after bencoded value")
    return val


def parse_torrent_files(torrent_path: str) -> list[tuple[int, str]]:
    with open(torrent_path, "rb") as f:
        meta = bdecode(f.read())
    if not isinstance(meta, dict) or not isinstance(meta.get(b"info"), dict):
        raise ValueError("Invalid torrent metadata")
    info = meta[b"info"]
    raw_name = info.get(b"name.utf-8") or info.get(b"name") or b""
    top_name = raw_name.decode("utf-8", errors="replace").strip() if isinstance(raw_name, bytes) else ""
    if top_name in ("", ".", ".."):
        top_name = ""

    raw_files = info.get(b"files")
    if not isinstance(raw_files, list):
        return [(1, top_name)] if top_name else []

    entries: list[tuple[int, str]] = []
    for idx, fobj in enumerate(raw_files, start=1):
        if not isinstance(fobj, dict):
            continue
        if fobj.get(b"attr") == b"p":
            continue
        raw_parts = fobj.get(b"path.utf-8") or fobj.get(b"path") or []
        if not isinstance(raw_parts, list):
            continue
        parts: list[str] = []
        is_pad = False
        for seg in raw_parts:
            if not isinstance(seg, bytes):
                continue
            s = seg.decode("utf-8", errors="replace").strip()
            if s.startswith(".pad"):
                is_pad = True
                break
            if s in ("", ".", ".."):
                continue
            parts.append(s)
        if is_pad or not parts:
            continue
        rel_path = "/".join([top_name, *parts]) if top_name else "/".join(parts)
        entries.append((idx, rel_path))
    return entries


def parse_select_file_spec(spec: str | list | None) -> set[int] | None:
    if not spec:
        return None
    selected: set[int] = set()
    if isinstance(spec, list):
        for item in spec:
            selected.add(int(item))
        return selected or None
    for part in str(spec).split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            a, b = tok.split("-", 1)
            start, end = int(a.strip()), int(b.strip())
            if end < start:
                start, end = end, start
            selected.update(range(start, end + 1))
        else:
            selected.add(int(tok))
    return selected or None


def get_bt_trackers(job: dict) -> str:
    candidates: list[str] = []
    custom = job.get("trackers")
    if isinstance(custom, list):
        candidates.extend(str(t).strip() for t in custom if str(t).strip())
    elif isinstance(custom, str) and custom.strip():
        candidates.extend(t.strip() for t in custom.split(",") if t.strip())

    live: list[str] = []
    try:
        req = urllib.request.Request(TRACKERS_LIST_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            text = resp.read().decode("utf-8", errors="replace")
            live = [line.strip() for line in text.splitlines() if line.strip() and "://" in line]
    except Exception:
        live = []

    candidates.extend(live if live else DEFAULT_BT_TRACKERS)
    seen: set[str] = set()
    deduped: list[str] = []
    for t in candidates:
        if t not in seen:
            seen.add(t)
            deduped.append(t)
    return ",".join(deduped)


def process_magnet_source(
    src: str,
    job: dict,
    job_id: str,
    s_idx: int,
    targets: list[dict],
    rclone_conf: str,
    work_dir: str,
    extract: bool,
    password: str,
    quiet: bool,
) -> int:
    meta_timeout = int(job.get("metadata_timeout", 180))
    stop_timeout = int(job.get("stop_timeout", 300))
    flatten = bool(job.get("flatten", False))
    select_set = parse_select_file_spec(job.get("select_file"))
    include_exts = [str(e).lower() for e in (job.get("include_exts") or []) if str(e).strip()]
    trackers = get_bt_trackers(job)

    meta_dir = os.path.join(work_dir, f"{job_id}_{s_idx}_meta")
    os.makedirs(meta_dir, exist_ok=True)
    total_files = 0
    try:
        meta_cmd = [
            "aria2c",
            "--dir", meta_dir,
            "--bt-metadata-only=true",
            "--bt-save-metadata=true",
            "--enable-dht=true",
            "--enable-peer-exchange=true",
            "--bt-enable-lpd=false",
            f"--bt-stop-timeout={meta_timeout}",
            "--summary-interval=0",
            "--console-log-level=error",
        ]
        if quiet:
            meta_cmd.append("--quiet=true")
        if trackers:
            meta_cmd.append(f"--bt-tracker={trackers}")
        meta_cmd.append(src)
        run_cmd(meta_cmd, quiet)

        torrent_files = [
            os.path.join(meta_dir, fn)
            for fn in sorted(os.listdir(meta_dir))
            if fn.lower().endswith(".torrent")
        ]
        if not torrent_files:
            raise RuntimeError("Torrent metadata not found")
        torrent_file = torrent_files[0]

        entries = parse_torrent_files(torrent_file)
        filtered: list[tuple[int, str]] = []
        for idx, rel_path in entries:
            low = rel_path.lower()
            if low.endswith((".torrent", ".aria2")):
                continue
            if select_set is not None and idx not in select_set:
                continue
            if include_exts and not any(low.endswith(ext) for ext in include_exts):
                continue
            filtered.append((idx, rel_path))

        groups: dict[str, list[tuple[int, str]]] = {}
        for idx, rel_path in filtered:
            if extract and re.search(r"\.part\d+\.rar$", rel_path, re.IGNORECASE):
                gk = re.sub(r"\.part\d+\.rar$", "", rel_path, flags=re.IGNORECASE)
            else:
                gk = f"{idx}:{rel_path}"
            groups.setdefault(gk, []).append((idx, rel_path))

        for f_idx, grp in enumerate(groups.values(), start=1):
            if not extract:
                check_rel = os.path.basename(grp[0][1]) if flatten else grp[0][1]
                if all_targets_already_have_file(targets, check_rel):
                    continue

            job_dir = os.path.join(work_dir, f"{job_id}_{s_idx}_{f_idx}")
            raw_dir = os.path.join(job_dir, "raw")
            out_dir = os.path.join(job_dir, "out")
            os.makedirs(raw_dir, exist_ok=True)
            os.makedirs(out_dir, exist_ok=True)
            try:
                dl_cmd = [
                    "aria2c",
                    "--dir", raw_dir,
                    "--seed-time=0",
                    "--follow-torrent=true",
                    "--bt-remove-unselected-file=true",
                    "--enable-dht=true",
                    "--enable-peer-exchange=true",
                    "--bt-enable-lpd=false",
                    f"--bt-stop-timeout={stop_timeout}",
                    "--file-allocation=none",
                    "--allow-overwrite=true",
                    "--max-connection-per-server=8",
                    "--summary-interval=0",
                    "--console-log-level=error",
                    f"--select-file={','.join(str(i) for i, _ in grp)}",
                ]
                if quiet:
                    dl_cmd.append("--quiet=true")
                if trackers:
                    dl_cmd.append(f"--bt-tracker={trackers}")
                dl_cmd.append(torrent_file)
                run_cmd(dl_cmd, quiet)

                selected_paths = [
                    os.path.join(raw_dir, rp)
                    for _, rp in grp
                    if os.path.isfile(os.path.join(raw_dir, rp))
                ]
                if not selected_paths:
                    raise RuntimeError("Downloaded torrent file missing")

                if extract:
                    keep = {os.path.abspath(p) for p in selected_paths}
                    for root, _, fns in os.walk(raw_dir):
                        for fn in fns:
                            fp = os.path.join(root, fn)
                            if os.path.abspath(fp) not in keep:
                                try:
                                    os.remove(fp)
                                except OSError:
                                    pass
                    files = extract_archives(raw_dir, out_dir, quiet, password=password)
                    base_root = out_dir
                else:
                    files = selected_paths
                    base_root = os.path.dirname(selected_paths[0]) if flatten else raw_dir

                upload_to_targets(targets, files, base_root, rclone_conf, quiet)
                total_files += len(files)
            finally:
                shutil.rmtree(job_dir, ignore_errors=True)
    finally:
        shutil.rmtree(meta_dir, ignore_errors=True)
    return total_files


def process_transfer(job: dict, rclone_conf: str, work_dir: str, dry_run: bool, quiet: bool) -> None:
    job_id = job.get("id", "unknown")
    extract = bool(job.get("extract", False))
    password = str(job.get("password") or os.environ.get("ARCHIVE_PASSWORD", "")).strip()
    targets = job.get("targets", [])
    template_remote = str(job.get("template_remote", "")).strip()

    sources: list[str] = []
    if job.get("root_ids"):
        sources = [f"root_id:{rid}" for rid in job["root_ids"] if str(rid).strip()]
    elif job.get("root_id"):
        sources = [f"root_id:{str(job['root_id']).strip()}"]
    elif job.get("sources"):
        sources = [str(s).strip() for s in job["sources"] if str(s).strip()]
    elif job.get("source"):
        sources = [str(job["source"]).strip()]
    else:
        raise ValueError(f"Job {job_id} needs source, sources, root_id, or root_ids")

    if dry_run:
        log(f"[DRY-RUN] Job {job_id}: transfer ({len(sources)} source(s)) -> {len(targets)} target(s)", quiet)
        return

    total_files = 0
    for s_idx, src_spec in enumerate(sources, start=1):
        if src_spec.startswith("root_id:"):
            rid = src_spec.split(":", 1)[1]
            src = add_dynamic_drive_remote(
                rclone_conf,
                root_id=rid,
                template_remote=template_remote,
                remote_name=f"dyn_{job_id}_{s_idx}",
            )
        else:
            src = src_spec

        if src.startswith("magnet:"):
            total_files += process_magnet_source(
                src, job, job_id, s_idx, targets, rclone_conf, work_dir, extract, password, quiet
            )
            continue

        if src.startswith(("http://", "https://")):
            fname = urllib.parse.unquote(src.split("?")[0].rstrip("/").split("/")[-1]) or "payload.bin"
            if not extract and all_targets_already_have_file(targets, fname):
                continue
            job_dir = os.path.join(work_dir, f"{job_id}_{s_idx}")
            raw_dir = os.path.join(job_dir, "raw")
            out_dir = os.path.join(job_dir, "out")
            os.makedirs(raw_dir, exist_ok=True)
            os.makedirs(out_dir, exist_ok=True)
            try:
                run_cmd([
                    "curl", "-fsSL", "-A", "Mozilla/5.0",
                    "--retry", "5", "--retry-all-errors", "--connect-timeout", "20",
                    "-C", "-", "-o", os.path.join(raw_dir, fname), src,
                ], quiet)
                base_root = out_dir if extract else raw_dir
                files = extract_archives(raw_dir, out_dir, quiet, password=password) if extract else [
                    os.path.join(r, fn) for r, _, fs in os.walk(raw_dir) for fn in sorted(fs)
                ]
                upload_to_targets(targets, files, base_root, rclone_conf, quiet)
                total_files += len(files)
            finally:
                shutil.rmtree(job_dir, ignore_errors=True)
            continue

        # Process rclone source file-by-file to keep runner disk usage minimal
        remote_files = list_rclone_files(src, rclone_conf)
        groups: dict[str, list[str]] = {}
        for rel in remote_files:
            gk = re.sub(r"\.part\d+\.rar$", "", rel, flags=re.IGNORECASE) if re.search(r"\.part\d+\.rar$", rel, re.IGNORECASE) else rel
            groups.setdefault(gk, []).append(rel)
        for f_idx, group_files in enumerate(groups.values(), start=1):
            rel_path = group_files[0]
            if not extract and all_targets_already_have_file(targets, os.path.basename(rel_path)):
                continue
            job_dir = os.path.join(work_dir, f"{job_id}_{s_idx}_{f_idx}")
            raw_dir = os.path.join(job_dir, "raw")
            out_dir = os.path.join(job_dir, "out")
            os.makedirs(raw_dir, exist_ok=True)
            os.makedirs(out_dir, exist_ok=True)
            try:
                local_ins = []
                for part_rel in group_files:
                    src_file = f"{src.rstrip('/')}/{part_rel}" if not src.endswith(":") else f"{src}{part_rel}"
                    local_part = os.path.join(raw_dir, os.path.basename(part_rel))
                    cmd = ["rclone", "copyto", src_file, local_part]
                    if rclone_conf:
                        cmd.extend(["--config", rclone_conf])
                    run_cmd(cmd, quiet)
                    local_ins.append(local_part)
                local_in = local_ins[0]

                if extract:
                    files = extract_archives(raw_dir, out_dir, quiet, password=password)
                    for lp in local_ins:
                        try:
                            os.remove(lp)
                        except OSError:
                            pass
                    base_root = out_dir
                else:
                    files = [local_in]
                    base_root = raw_dir

                upload_to_targets(targets, files, base_root, rclone_conf, quiet)
                total_files += len(files)
            finally:
                shutil.rmtree(job_dir, ignore_errors=True)
    log(f"[OK] Job {job_id} finished ({total_files} file(s))", quiet)


def process_rclone_sync(job: dict, rclone_conf: str, dry_run: bool, quiet: bool) -> None:
    job_id = job.get("id", "unknown")
    if dry_run:
        log(f"[DRY-RUN] Job {job_id}: rclone_sync", quiet)
        return
    cmd = ["rclone", "sync", job["source"], job["dest"], "--checksum", "--transfers", "16", "--checkers", "16"]
    if rclone_conf:
        cmd.extend(["--config", rclone_conf])
    run_cmd(cmd, quiet)
    log(f"[OK] Job {job_id} synced", quiet)


def process_remote_script(job: dict, rclone_conf: str, work_dir: str, dry_run: bool, quiet: bool) -> None:
    job_id = job.get("id", "unknown")
    if dry_run:
        log(f"[DRY-RUN] Job {job_id}: run_remote_script", quiet)
        return
    script_path = os.path.join(work_dir, f"{job_id}.py")
    cmd = ["rclone", "copyto", job["script_remote"], script_path]
    if rclone_conf:
        cmd.extend(["--config", rclone_conf])
    run_cmd(cmd, quiet)
    args = [str(a) for a in job.get("args", [])]
    run_cmd(["python3", script_path, *args], quiet)
    log(f"[OK] Job {job_id} script finished", quiet)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generic cloud transfer worker")
    parser.add_argument("--config", default="", help="Local JSON task manifest path")
    parser.add_argument("--dry-run", action="store_true", help="Validate jobs without transferring")
    args = parser.parse_args()

    quiet = os.environ.get("QUIET_LOGS", "0") == "1"
    stage = "init"

    try:
        with tempfile.TemporaryDirectory(prefix="cw_") as tmp_dir:
            stage = "write_rclone_conf"
            rclone_conf = write_rclone_conf(tmp_dir)
            cfg_path = args.config.strip()

            if not cfg_path:
                remote_cfg = os.environ.get("TASK_CONFIG_REMOTE", "").strip()
                if not remote_cfg:
                    if args.dry_run:
                        cfg_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "tasks.example.json")
                    else:
                        raise RuntimeError("Set --config or TASK_CONFIG_REMOTE")
                else:
                    stage = "fetch_remote_tasks"
                    cfg_path = os.path.join(tmp_dir, "tasks.json")
                    cmd = ["rclone", "copyto", remote_cfg, cfg_path]
                    if rclone_conf:
                        cmd.extend(["--config", rclone_conf])
                    run_cmd(cmd, quiet)

            stage = "parse_tasks"
            with open(cfg_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)

            jobs = manifest.get("jobs", [])
            log(f"[INFO] Loaded {len(jobs)} job(s)", quiet)

            for job in jobs:
                jtype = job.get("type")
                stage = f"job:{job.get('id', 'unknown')}:{jtype}"
                if jtype == "transfer":
                    process_transfer(job, rclone_conf, tmp_dir, args.dry_run, quiet)
                elif jtype == "rclone_sync":
                    process_rclone_sync(job, rclone_conf, args.dry_run, quiet)
                elif jtype == "run_remote_script":
                    process_remote_script(job, rclone_conf, tmp_dir, args.dry_run, quiet)
                else:
                    raise ValueError(f"Unsupported job type: {jtype}")
    except subprocess.CalledProcessError as exc:
        bin_name = os.path.basename(exc.cmd[0]) if exc.cmd else "cmd"
        print(f"[ERROR] stage={stage} tool={bin_name} exit={exc.returncode}", flush=True)
        raise SystemExit(1)
    except Exception as exc:
        print(f"[ERROR] stage={stage} type={type(exc).__name__}", flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
