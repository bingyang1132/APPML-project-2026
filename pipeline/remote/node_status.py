"""Status of every launched tag on this node (run ON the node by remote_status.sh; system python 3.8 is enough).

    python3 node_status.py [tag ...]
"""
import json, os, sys, time
from pathlib import Path

N = Path(os.environ.get('APPML_NODE_DIR') or Path.home() / 'appml-node')


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except (OSError, ValueError):
        return False


def group_procs(pgid):
    n = 0
    for p in Path('/proc').iterdir():
        if p.name.isdigit():
            try:
                if os.getpgid(int(p.name)) == pgid:
                    n += 1
            except OSError:
                pass
    return n


def count(f):
    ok = err = 0
    if f.exists():
        for l in open(f):
            l = l.strip()
            if not l:
                continue
            try:
                r = json.loads(l)
            except ValueError:
                continue
            if 'error' in r:
                err += 1
            else:
                ok += 1
    return ok, err


def main():
    tags = sys.argv[1:] or sorted(p.name for p in (N / 'run').iterdir() if p.is_dir()) if (N / 'run').exists() else []
    la = os.getloadavg()
    st = os.statvfs(str(N))
    print(f'{os.uname()[1]}: load {la[0]:.1f} {la[1]:.1f} {la[2]:.1f} on {os.cpu_count()} threads, '
          f'{N} free {st.f_bavail * st.f_frsize / 2**30:.0f} GB, {time.strftime("%F %T")}')
    for tag in tags:
        run, out = N / 'run' / tag, N / 'out' / tag
        pid = int((run / 'pid').read_text().split()[0]) if (run / 'pid').exists() else None
        live = pid is not None and alive(pid)
        ec = (run / 'exit_code').read_text().strip() if (run / 'exit_code').exists() else None
        state = 'RUNNING' if live else ('STOPPED' if (run / 'stopped').exists() else
                                        ('DONE' if ec == '0' else (f'EXITED rc={ec}' if ec is not None else 'DEAD')))
        try:
            plan = json.load(open(run / 'plan.json'))
        except (OSError, ValueError):
            plan = []
        tot_ok = tot_err = tot_want = 0
        rows = []
        for g in plan:
            ok, err = count(out / f"{g['name']}.jsonl")
            want = 2 * g.get('games', 0)
            tot_ok += ok; tot_err += err; tot_want += want
            rows.append(f"    {g['name']:28s} {ok:5d}/{want:<5d} done" + (f'  {err} errors' if err else ''))
        nproc = group_procs(pid) if live else 0
        last = ''
        if (run / 'runner.log').exists():
            ls = [l.rstrip() for l in open(run / 'runner.log', errors='replace') if l.strip()]
            last = ls[-1][:160] if ls else ''
        mt = time.strftime('%F %T', time.localtime((run / 'runner.log').stat().st_mtime)) if (run / 'runner.log').exists() else '-'
        print(f'  [{tag}] {state} pgid {pid} ({nproc} procs)  {tot_ok}/{tot_want} games, {tot_err} errors; log {mt}')
        print('\n'.join(rows))
        if last:
            print(f'    log: {last}')


if __name__ == '__main__':
    main()
