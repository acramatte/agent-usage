"""agent-usage: skills, tool calls and model usage across local coding agents."""
import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import webbrowser
from importlib.metadata import version
from pathlib import Path

from . import registry

EPILOG = """\
examples:
  agent-usage agents                  which agents are on this machine
  agent-usage ingest                  read their transcripts into the data dir
  agent-usage dashboard               build the page and open it
  agent-usage sync --repo me/usage    share the data with your other machines

environment:
  AGENT_USAGE_DATA     data dir (default: $XDG_DATA_HOME/agent-usage)
  AGENT_USAGE_HF_REPO  default --repo for sync

Run 'agent-usage <command> -h' for a command's options."""


def default_data_dir():
    if d := os.environ.get("AGENT_USAGE_DATA"):
        return Path(d).expanduser()
    xdg = os.environ.get("XDG_DATA_HOME") or "~/.local/share"
    return Path(xdg).expanduser() / "agent-usage"


def agents(args):
    from .ingest import ADAPTERS

    rows = []
    for e in registry.load():
        keep = ADAPTERS[e["id"]][1] if e["id"] in ADAPTERS else (lambda p: True)
        n = len(registry.files_for(e["id"], keep))
        rows.append(dict(id=e["id"], name=e["display_name"], found=n > 0, files=n,
                         ingest=e["id"] in ADAPTERS))
    rows.sort(key=lambda r: (not r["found"], not r["ingest"], r["id"]))
    if args.json:
        print(json.dumps(rows, indent=2))
        return
    print(f"{'id':14} {'agent':24} {'found':5} {'files':>6}  ingest")
    for r in rows:
        print(f"{r['id']:14} {r['name'][:24]:24} {'yes' if r['found'] else 'no':5} "
              f"{r['files']:>6}  {'yes' if r['ingest'] else 'no'}")


def ingest(args):
    from .ingest import run, run_amp

    (run_amp if args.amp else run)(args.data_dir, args.machine)


def open_page(path):
    uri = path.resolve().as_uri()
    opener = shutil.which("xdg-open")
    if opener and (os.environ.get("WAYLAND_DISPLAY") or os.environ.get("DISPLAY")):
        # Detached and silenced: the browser it starts would otherwise write its
        # logs to this terminal after we exit, over the shell prompt.
        subprocess.Popen([opener, uri], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True)
    else:
        webbrowser.open(uri)


def dashboard(args):
    from .dashboard import build

    out = build(args.data_dir, args.out or args.data_dir / "dashboard.html")
    if not args.no_open:
        open_page(out)


def machine_name(s):
    """--machine names files in the data dir and the dataset: no path parts."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", s):
        raise argparse.ArgumentTypeError(f"not a valid machine name: {s!r}")
    return s


AMP = "ampcode"


OWNERS = "owners.json"  # in the dataset: Amp's file -> the machine that writes it
AMP_STATE = "amp-threads.json"  # Amp's thread records, pushed with the events they describe


def files_of(machine):
    return [f"{kind}-{machine}.{ext}" for kind, ext in (("events", "parquet"), ("skills", "json"))]


def own_files(machine, data_dir, owners, take_over=False):
    """This machine's files, plus Amp's (and its thread records) when owners.json
    names this machine; and owners with this machine's claims. One machine owns
    Amp's files: it pushes them and never pulls them. A machine that runs
    `ingest --amp` (it keeps amp-threads.json) claims them while nobody owns
    them; any machine claims them with take_over."""
    owners = dict(owners)
    for f in files_of(AMP):
        if take_over or ((data_dir / AMP_STATE).exists() and owners.get(f, machine) == machine):
            owners[f] = machine
    amp = [f for f in files_of(AMP) if owners.get(f) == machine]
    return files_of(machine) + amp + ([AMP_STATE] if amp else []), owners


def adopt_amp(remote, previous, data_dir, download):
    """Taking over Amp's files from `previous`: its events and thread records
    replace this machine's, so the records keep describing the events. Records
    an older version never pushed are missing: then the local ones are marked
    stale, and every thread is read again without losing its cost meanwhile."""
    from .amp import mark_stale

    for f in files_of(AMP) + [AMP_STATE]:
        if f in remote:
            download(f)
            print(f"adopted {previous}'s {f}")
    if AMP_STATE not in remote and (data_dir / AMP_STATE).exists():
        mark_stale(data_dir / AMP_STATE)
        print(f"{previous} pushed no {AMP_STATE}: every Amp thread is read again by the next ingest --amp")


SHARED = re.compile(r"(events-[^/]+\.parquet|skills-[^/]+\.json)")


def to_pull(remote, own, data_dir):
    """Dataset files to download: every other machine's, and this machine's own
    only when missing here (a reinstall). An existing local copy is never older
    than the pushed one, and replacing it would lose sessions since pruned."""
    return [f for f in remote
            if SHARED.fullmatch(f) and not (f in own and (data_dir / f).exists())]


def sync(args):
    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError:
        raise SystemExit("sync needs huggingface_hub: uv tool install 'agent-usage[sync]'")
    api = HfApi()
    api.create_repo(args.repo, repo_type="dataset", private=True, exist_ok=True)
    # private=True only applies when the dataset is new; an existing one keeps its visibility.
    if not api.repo_info(args.repo, repo_type="dataset").private and not args.allow_public:
        raise SystemExit(f"{args.repo} is public; refusing to sync (pass --allow-public to override)")
    remote = api.list_repo_files(args.repo, repo_type="dataset")
    owners = {}
    if OWNERS in remote:
        owners = json.loads(Path(hf_hub_download(args.repo, OWNERS, repo_type="dataset")).read_text())
    own, claimed = own_files(args.machine, args.data_dir, owners, args.take_over)
    previous = owners.get(f"events-{AMP}.parquet")
    if args.take_over and previous not in (None, args.machine):
        # Forced: a local copy rewritten since it was pulled can still match the pulled metadata.
        adopt_amp(remote, previous, args.data_dir, lambda f: hf_hub_download(
            args.repo, f, repo_type="dataset", local_dir=args.data_dir, force_download=True))
    if claimed != owners:
        api.upload_file(path_or_fileobj=json.dumps(claimed, indent=1).encode(), path_in_repo=OWNERS,
                        repo_id=args.repo, repo_type="dataset",
                        commit_message=f"agent-usage: {args.machine} owns Amp's files")
        print(f"{args.machine} now owns {', '.join(f for f in claimed if claimed[f] != owners.get(f))}")
    if (args.data_dir / AMP_STATE).exists():
        for f, m in claimed.items():
            if m != args.machine and (args.data_dir / f).exists():
                print(f"{f} belongs to {m}: not pushing this machine's copy, pulling {m}'s "
                      "(--take-over makes this machine its owner)")
    # Push only this machine's files: other machines' copies here may be stale.
    paths = [args.data_dir / n for n in own if (args.data_dir / n).exists()]
    if not paths:
        print(f"nothing to push for {args.machine} in {args.data_dir} (run ingest first)")
    for p in paths:
        api.upload_file(path_or_fileobj=p, path_in_repo=p.name, repo_id=args.repo,
                        repo_type="dataset", commit_message=f"agent-usage: {p.name}")
        print(f"pushed {p.name} to {args.repo}")
    for f in to_pull(remote, own, args.data_dir):
        hf_hub_download(args.repo, f, repo_type="dataset", local_dir=args.data_dir)
        print(f"pulled {f} from {args.repo}")


def main(argv=None):
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data-dir", type=Path, default=default_data_dir(),
                        help="where events-*.parquet live (default: $AGENT_USAGE_DATA "
                             "or $XDG_DATA_HOME/agent-usage)")
    machine = argparse.ArgumentParser(add_help=False)
    machine.add_argument("--machine", type=machine_name,
                         help=f"default: this host's name ('{AMP}' for ingest --amp)")

    ap = argparse.ArgumentParser(prog="agent-usage", usage="%(prog)s [-h] [-V] <command> [options]",
                                 description=__doc__, epilog=EPILOG,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-V", "--version", action="version",
                    version=f"%(prog)s {version('agent-usage')}")
    sub = ap.add_subparsers(dest="command", metavar="<command>", title="commands")

    def command(name, fn, summary, description, parents=()):
        p = sub.add_parser(name, prog=f"agent-usage {name}", parents=list(parents), help=summary,
                           description=description)
        p.set_defaults(fn=fn)
        return p

    p = command("agents", agents, "detected agents, session files, ingested yes/no",
                "List the agents the registry knows, how many session files each has on "
                "this machine, and whether ingest reads them.")
    p.add_argument("--json", action="store_true", help="print the list as JSON")
    p = command("ingest", ingest, "transcripts -> events-<machine>.parquet",
                "Read every supported agent's local transcripts into "
                "<data dir>/events-<machine>.parquet. Rows of sessions an agent has "
                "since pruned from disk are kept.", [common, machine])
    p.add_argument("--amp", action="store_true",
                   help=f"Amp threads from ampcode.com (needs the amp CLI) -> events-{AMP}.parquet")
    p = command("dashboard", dashboard, "build the HTML page and open it",
                "Build one self-contained HTML page from every events-*.parquet in the "
                "data dir and open it in the browser.", [common])
    p.add_argument("--out", type=Path, help="default: <data dir>/dashboard.html")
    p.add_argument("--no-open", action="store_true", help="build the page without opening it")
    p = command("sync", sync, "push this machine's parquet to a Hugging Face dataset, "
                "pull the other machines'",
                "Push this machine's files to a private Hugging Face dataset and pull the "
                "other machines'. Needs 'agent-usage[sync]' and a Hugging Face login.",
                [common, machine])
    p.add_argument("--repo", metavar="USER/DATASET", default=os.environ.get("AGENT_USAGE_HF_REPO"),
                   help="the dataset (default: $AGENT_USAGE_HF_REPO)")
    p.add_argument("--allow-public", action="store_true",
                   help="sync even if the dataset already exists and is public")
    p.add_argument("--take-over", action="store_true",
                   help=f"make this machine the owner of {AMP}'s files, adopting the previous "
                        "owner's events and thread records")

    # Known args first, so an unknown one is reported with its command's usage.
    args, extra = ap.parse_known_args(argv)
    if not args.command:
        ap.print_help(sys.stderr)
        raise SystemExit(2)
    cmd = sub.choices[args.command]
    if extra:
        cmd.error(f"unrecognized arguments: {' '.join(extra)}")
    if args.command == "sync" and not args.repo:
        cmd.error("--repo USER/DATASET is required (or set AGENT_USAGE_HF_REPO)")
    if "machine" in args and not args.machine:
        args.machine = AMP if getattr(args, "amp", False) else socket.gethostname().split(".")[0]
    try:
        args.fn(args)
    except KeyboardInterrupt:
        raise SystemExit(130)


if __name__ == "__main__":
    main()
