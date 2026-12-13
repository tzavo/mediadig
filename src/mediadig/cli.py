"""Command line: daemon, gui, index, search, status, roots, config, doctor."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from mediadig import config


def _add_common_paths(p: argparse.ArgumentParser, *, with_roots: bool = False) -> None:
    if with_roots:
        p.add_argument("--roots", nargs="+", metavar="P", help="folders to index (overrides config.toml)")
    p.add_argument("--data-dir", metavar="D", help="isolated data directory")
    p.add_argument("--models-dir", metavar="M", help="GGUF models directory override")


def _passthrough(args: argparse.Namespace) -> list[str]:
    out: list[str] = []
    if getattr(args, "roots", None):
        out += ["--roots", *args.roots]
    if getattr(args, "models_dir", None):
        out += ["--models-dir", args.models_dir]
    return out


def _fmt_time(r: dict[str, Any]) -> str:
    if isinstance(r.get("t"), (int, float)):
        t = int(r["t"])
        return f"{t // 60:02d}:{t % 60:02d}"
    if isinstance(r.get("page"), int):
        return f"p.{r['page']}"
    return "-"


def _make_client(data_dir: str | None) -> Any:
    from mediadig.client import DaemonClient

    return DaemonClient(data_dir=data_dir)


def _cmd_daemon(args: argparse.Namespace) -> int:
    action = args.action
    if action == "run":
        from mediadig import server

        cfg = config.load(
            data_dir=args.data_dir,
            roots_override=args.roots,
            models_dir=args.models_dir,
        )
        return server.serve(
            cfg,
            mode=args.mode,
            passthrough=_passthrough(args),
            idle_exit_seconds=args.idle_exit_seconds,
            start_indexer=True if args.auto_index else None,
            roots_override=bool(args.roots),
        )

    if action == "start":
        from mediadig.client import DaemonClientError

        client = _make_client(args.data_dir)
        extra = _passthrough(args)
        if args.auto_index:
            extra.append("--auto-index")
        if args.idle_exit_seconds is not None:
            extra += ["--idle-exit-seconds", str(args.idle_exit_seconds)]
        try:
            health = client.ensure_running(mode=args.mode, extra_args=extra)
        except DaemonClientError as exc:
            sys.exit(f"mediadig: {exc}")
        print(json.dumps(health, indent=2))
        return 0

    if action == "stop":
        from mediadig.client import DaemonClientError

        client = _make_client(args.data_dir)
        try:
            res = client.shutdown()
        except DaemonClientError as exc:
            sys.exit(f"mediadig: {exc}")
        print(json.dumps(res, indent=2))
        return 0

    if action == "status":
        from mediadig.client import DaemonClientError

        client = _make_client(args.data_dir)
        try:
            health = client.health()
        except DaemonClientError as exc:
            sys.exit(f"mediadig: {exc}")
        print(json.dumps(health, indent=2))
        return 0

    if action == "install-service":
        from mediadig import service

        res = service.install_service(
            Path(args.data_dir) if args.data_dir else None,
            dry_run=args.dry_run,
        )
        print(json.dumps(res, indent=2))
        return 0

    if action == "uninstall-service":
        from mediadig import service

        res = service.uninstall_service(dry_run=args.dry_run)
        print(json.dumps(res, indent=2))
        return 0

    sys.exit(f"mediadig: unknown daemon action {action!r}")


def _cmd_gui(args: argparse.Namespace) -> int:
    try:
        from mediadig.gui.app import main as gui_main
    except ImportError as exc:
        sys.exit(
            f"mediadig: GUI dependencies unavailable ({exc}). Install with: uv sync --extra gui"
        )
    gui_argv: list[str] = []
    if args.data_dir:
        gui_argv += ["--data-dir", args.data_dir]
    if args.no_autostart:
        gui_argv.append("--no-autostart")
    if args.minimized:
        gui_argv.append("--minimized")
    return int(gui_main(gui_argv))


def _cmd_index(args: argparse.Namespace) -> int:
    from mediadig import indexer

    cfg = config.load(
        data_dir=args.data_dir,
        roots_override=args.roots,
        models_dir=args.models_dir,
    )
    if args.device:
        cfg.compute = config.ComputeConfig(
            device=args.device,
            embed_device="auto",
            ocr_device="auto",
        )
    return indexer.run(cfg, limit=args.limit, worker_ipc=args.worker_ipc)


def _cmd_search(args: argparse.Namespace) -> int:
    kinds = [k.strip() for k in args.kinds.split(",") if k.strip()] if args.kinds else None
    if args.local:
        from mediadig.llama import EmbedError, EmbedServerDown, QueryServer
        from mediadig.search import is_searchable_query, load_state, make_embedder, search
        from mediadig.textnorm import parse_query

        cfg = config.load(data_dir=args.data_dir, models_dir=args.models_dir)
        embed_source: QueryServer | str | None
        if cfg.daemon.query_embedder == "external":
            embed_source = cfg.daemon.external_embed_url
        elif cfg.daemon.query_embedder == "disabled":
            embed_source = None
        else:
            embed_source = QueryServer(cfg)
        embed = make_embedder(embed_source)
        try:
            load_vecs = False
            if is_searchable_query(args.query):
                pq = parse_query(args.query)
                try:
                    embed(pq.text[:300])
                    load_vecs = True
                except (EmbedError, EmbedServerDown):
                    load_vecs = False
            st = load_state(cfg.db, load_vecs=load_vecs) if is_searchable_query(args.query) else None
            res = (
                search(
                    st,
                    args.query,
                    args.n,
                    args.min,
                    embed if load_vecs else None,
                    kinds=kinds,
                    root_id=args.root_id,
                    match=args.match,
                )
                if st is not None
                else {"query": args.query, "semantic": False, "total_returned": 0, "results": []}
            )
        finally:
            embed.close()  # type: ignore[attr-defined]
    else:
        from mediadig.client import DaemonClientError

        client = _make_client(args.data_dir)
        try:
            if args.auto_start:
                client.ensure_running()
            res = client.search(
                args.query,
                n=args.n,
                min_score=args.min,
                kinds=kinds,
                root_id=args.root_id,
                match=args.match,
            )
        except DaemonClientError as exc:
            sys.exit(f"mediadig: {exc}")

    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    if not res.get("semantic"):
        print("(meaning search unavailable: query encoder not reachable)", file=sys.stderr)
    for r in res.get("results", []):
        line = f"{r['score']:7.3f}  {r['match']:<7}  {_fmt_time(r):>6}  {r['path']}"
        if r.get("snippet"):
            line += f"  | {r['snippet']}"
        print(line)
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    from mediadig.client import DaemonClientError

    client = _make_client(args.data_dir)
    try:
        data = client.status()
    except DaemonClientError as exc:
        sys.exit(f"mediadig: {exc}")
    print(json.dumps(data, ensure_ascii=False, indent=2))
    return 0


def _cmd_roots(args: argparse.Namespace) -> int:
    from mediadig.client import DaemonClientError

    client = _make_client(args.data_dir)
    try:
        if args.roots_cmd == "list":
            res = client.list_roots()
        elif args.roots_cmd == "add":
            res = client.add_root(args.path, enabled=not args.disabled)
        elif args.roots_cmd == "remove":
            res = client.remove_root(args.root_id, purge=not args.keep_files)
        elif args.roots_cmd == "reindex":
            res = client.reindex_root(args.root_id)
        else:
            sys.exit(f"mediadig: unknown roots command {args.roots_cmd!r}")
    except DaemonClientError as exc:
        sys.exit(f"mediadig: {exc}")
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def _cmd_config(args: argparse.Namespace) -> int:
    from mediadig.client import DaemonClientError

    client = _make_client(args.data_dir)
    try:
        if args.cfg_cmd == "show":
            res = client.get_config()
        elif args.cfg_cmd == "set":
            payload: dict[str, Any] = {}
            if args.device or args.embed_device or args.ocr_device:
                comp: dict[str, Any] = {}
                if args.device:
                    comp["device"] = args.device
                if args.embed_device:
                    comp["embed_device"] = args.embed_device
                if args.ocr_device:
                    comp["ocr_device"] = args.ocr_device
                payload["compute"] = comp
            if args.query_embedder or args.keep_running is not None:
                dm: dict[str, Any] = {}
                if args.query_embedder:
                    dm["query_embedder"] = args.query_embedder
                if args.keep_running is not None:
                    dm["keep_running_on_gui_exit"] = args.keep_running
                payload["daemon"] = dm
            res = client.patch_config(payload)
        elif args.cfg_cmd in ("set-sample-rate", "preview-sample-rate"):
            cur = client.get_sample_rates()
            payload = {
                "global_default": cur["global_default"],
                "by_ext": dict(cur["by_ext"]),
                "by_root": {
                    rid: {"default": entry["default"], "by_ext": dict(entry["by_ext"])}
                    for rid, entry in cur["by_root"].items()
                },
            }
            val: float | None = None if args.clear else args.seconds
            if args.root_id is None and args.ext is None:
                if val is None:
                    sys.exit("mediadig: global default sample rate cannot be cleared")
                payload["global_default"] = val
            elif args.root_id is None and args.ext is not None:
                if val is None:
                    payload["by_ext"].pop(args.ext.lower(), None)
                else:
                    payload["by_ext"][args.ext.lower()] = val
            elif args.root_id is not None and args.ext is None:
                entry = payload["by_root"].setdefault(str(args.root_id), {"default": None, "by_ext": {}})
                entry["default"] = val
            else:
                entry = payload["by_root"].setdefault(str(args.root_id), {"default": None, "by_ext": {}})
                if val is None:
                    entry["by_ext"].pop(args.ext.lower(), None)
                else:
                    entry["by_ext"][args.ext.lower()] = val

            if args.cfg_cmd == "preview-sample-rate":
                res = client.preview_sample_rates(payload)
            else:
                res = client.put_sample_rates(payload)
        else:
            sys.exit(f"mediadig: unknown config command {args.cfg_cmd!r}")
    except DaemonClientError as exc:
        sys.exit(f"mediadig: {exc}")
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    from mediadig import hardware

    cfg = config.load(data_dir=args.data_dir, models_dir=args.models_dir)
    rc, report = hardware.run_doctor(cfg, smoke=not args.no_smoke)
    print(report)
    return rc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="mediadig")
    sub = ap.add_subparsers(dest="cmd", required=True)

    # daemon (replaces legacy `serve`)
    p = sub.add_parser("daemon", help="run or manage the background search and indexing daemon")
    p.add_argument(
        "action",
        nargs="?",
        default="run",
        choices=("run", "start", "stop", "status", "install-service", "uninstall-service"),
        help="daemon lifecycle action (default: run in foreground)",
    )
    p.add_argument("--mode", choices=("standalone", "gui-managed"), default="standalone")
    p.add_argument("--idle-exit-seconds", type=float, default=None, help="stop daemon after N idle seconds")
    p.add_argument("--auto-index", action="store_true", help="start indexing immediately on daemon startup")
    p.add_argument("--dry-run", action="store_true", help="print OS service template without installing")
    _add_common_paths(p, with_roots=True)

    # gui
    p = sub.add_parser("gui", help="launch the PySide6 desktop application")
    p.add_argument("--data-dir", metavar="D", help="isolated data directory")
    p.add_argument("--no-autostart", action="store_true", help="do not auto-launch daemon")
    p.add_argument("--minimized", action="store_true", help="start minimized to system tray")

    # index
    p = sub.add_parser("index", help="index configured folders once")
    _add_common_paths(p, with_roots=True)
    p.add_argument("--limit", type=int, metavar="N", help="process at most N queued files")
    p.add_argument("--device", help="override compute device for this run (auto, cpu, cuda, vulkan, rocm, metal)")
    p.add_argument("--worker-ipc", action="store_true", help="emit NDJSON progress on stdout and read stdin commands")

    # search
    p = sub.add_parser("search", help="search the index via daemon or --local")
    p.add_argument("query")
    p.add_argument("-n", type=int, default=10)
    p.add_argument("--min", type=float, default=0.0, help="minimum score")
    p.add_argument("--kinds", help="comma-separated file kinds (image,video,gif,pdf,docx,txt)")
    p.add_argument("--root-id", type=int, default=None, help="filter to a single indexed root ID")
    p.add_argument("--match", choices=("all", "words", "meaning", "both"), default="all")
    p.add_argument("--json", action="store_true")
    p.add_argument("--local", action="store_true", help="search SQLite directly in-process")
    p.add_argument("--auto-start", action="store_true", help="auto-launch daemon if not running")
    _add_common_paths(p)

    # status
    p = sub.add_parser("status", help="show daemon and indexer status")
    p.add_argument("--data-dir", metavar="D", help="isolated data directory")

    # roots
    p_roots = sub.add_parser("roots", help="manage indexed folders")
    p_roots.add_argument("--data-dir", metavar="D", help="isolated data directory")
    rsub = p_roots.add_subparsers(dest="roots_cmd", required=True)
    rsub.add_parser("list", help="list indexed folders")
    p_ra = rsub.add_parser("add", help="add an indexed folder")
    p_ra.add_argument("path")
    p_ra.add_argument("--disabled", action="store_true")
    p_rr = rsub.add_parser("remove", help="remove an indexed folder by root ID")
    p_rr.add_argument("root_id", type=int)
    p_rr.add_argument("--keep-files", action="store_true", help="do not purge DB rows under removed root")
    p_rx = rsub.add_parser("reindex", help="queue reindex for a folder by root ID")
    p_rx.add_argument("root_id", type=int)

    # config
    p_cfg = sub.add_parser("config", help="inspect or update daemon configuration and sample rates")
    p_cfg.add_argument("--data-dir", metavar="D", help="isolated data directory")
    csub = p_cfg.add_subparsers(dest="cfg_cmd", required=True)
    csub.add_parser("show", help="show effective daemon config")
    p_cs = csub.add_parser("set", help="update compute or daemon settings")
    p_cs.add_argument("--device", help="compute device (auto, cpu, cuda, vulkan, rocm, metal)")
    p_cs.add_argument("--embed-device", help="embedding device override")
    p_cs.add_argument("--ocr-device", help="OCR provider override")
    p_cs.add_argument("--query-embedder", choices=("managed", "external", "disabled"))
    p_cs.add_argument("--keep-running", action=argparse.BooleanOptionalAction, default=None)
    for cname, chelp in (
        ("set-sample-rate", "set or clear a sample-rate rule"),
        ("preview-sample-rate", "preview re-indexing impact for a sample-rate change"),
    ):
        p_sr = csub.add_parser(cname, help=chelp)
        p_sr.add_argument("--root-id", type=int, default=None, help="scope to a specific root ID")
        p_sr.add_argument("--ext", default=None, help="scope to a specific extension (.gif, .mp4, ...)")
        p_sr.add_argument("--seconds", type=float, default=2.0, help="interval in seconds [0.25, 60.0]")
        p_sr.add_argument("--clear", action="store_true", help="clear this override so it inherits")

    # doctor
    p = sub.add_parser("doctor", help="diagnose hardware, binaries, models, and runtime extras")
    _add_common_paths(p)
    p.add_argument("--no-smoke", action="store_true", help="skip OCR smoke test")

    args = ap.parse_args(argv)
    dispatch = {
        "daemon": _cmd_daemon,
        "gui": _cmd_gui,
        "index": _cmd_index,
        "search": _cmd_search,
        "status": _cmd_status,
        "roots": _cmd_roots,
        "config": _cmd_config,
        "doctor": _cmd_doctor,
    }
    return dispatch[args.cmd](args)
