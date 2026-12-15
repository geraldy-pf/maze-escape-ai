"""
batch_run.py
============
Menjalankan BANYAK percobaan sekaligus, masing-masing dengan maze (dataset)
yang BERBEDA, dan otomatis MELANJUTKAN nomor folder `percobaan_XXX` terakhir
di `outdir` (kecuali `--clean` dipakai untuk mulai ulang dari 001):

    output/
    ├── percobaan_001/
    │   ├── hasil_akhir.png   # visualisasi akhir (ground truth + peta agent)
    │   ├── simulasi.gif      # animasi proses eksplorasi
    │   ├── maze.txt          # dataset maze-nya (bisa diputar ulang: main.py --maze-file)
    │   └── log.txt           # info maze, trace langkah, peta ASCII agent
    ├── percobaan_002/
    ├── ...
    └── ringkasan.csv         # rekap semua percobaan (otomatis ditambah, tidak menimpa)

Contoh:
    python batch_run.py --n 200 --clean          # mulai dari awal: percobaan_001..200
    python batch_run.py --n 1                    # lanjut buat folder berikutnya (mis. percobaan_201)
    python batch_run.py --n 200 --vary-size      # ukuran & jumlah item ikut diacak
    python batch_run.py --n 10 --no-gif          # cepat, tanpa GIF
"""

import argparse
import os
import random
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from maze_env import MazeEnvironment, generate_random_maze, place_portals, validate_maze
from agent import MazeAgent
from experiment_utils import (
    fingerprint,
    load_summary_history,
    next_experiment_number,
    save_experiment_outputs,
    write_summary_csv,
)


def build_datasets(args, start_no, seen, start_seed):
    """Buat N maze unik & tervalidasi (tidak duplikat dengan percobaan sebelumnya)."""
    datasets = []
    seed = start_seed
    skipped = 0
    while len(datasets) < args.n:
        rng = random.Random(seed)
        if args.vary_size:
            rows = rng.randint(args.min_size, args.max_size)
            cols = rng.randint(args.min_size, args.max_size)
            n_items = rng.randint(args.min_items, args.max_items)
        else:
            rows, cols, n_items = args.rows, args.cols, args.items
        grid, start, exit_pos, items = generate_random_maze(
            rows, cols, n_items, rng=rng, loop_factor=args.loop
        )
        portal_pairs = place_portals(grid, start, exit_pos, items, args.portals, rng=rng)

        ok, _ = validate_maze(grid, start, exit_pos, items, portal_pairs)
        fp = fingerprint(grid, start, exit_pos, items, portal_pairs)
        if ok and fp not in seen:
            seen.add(fp)
            datasets.append({
                "no": start_no + len(datasets),
                "seed": seed,
                "rows": rows,
                "cols": cols,
                "grid": grid,
                "start": start,
                "exit": exit_pos,
                "items": items,
                "portals": portal_pairs,
                "fingerprint": fp,
            })
        else:
            skipped += 1
        seed += 1
    return datasets, skipped


def run_one(ds, args):
    """Jalankan 1 percobaan + simpan semua output ke foldernya sendiri."""
    t0 = time.time()
    folder = os.path.join(args.outdir, f"percobaan_{ds['no']:03d}")
    env = MazeEnvironment(
        ds["grid"], ds["start"], ds["exit"], ds["items"], portal_pairs=ds["portals"]
    )
    vision = (env.rows + env.cols) if args.fully_observable else args.vision
    agent = MazeAgent(env, vision_radius=vision)
    status, n_steps = agent.run()

    _, _, summary_row = save_experiment_outputs(
        folder=folder,
        no=ds["no"],
        seed=ds["seed"],
        logical_rows=ds["rows"],
        logical_cols=ds["cols"],
        env=env,
        agent=agent,
        status=status,
        n_steps=n_steps,
        fully_observable=args.fully_observable,
        fp=ds["fingerprint"],
        make_gif=not args.no_gif,
        t_start=t0,
    )
    return summary_row


def build_parser():
    p = argparse.ArgumentParser(description="Batch banyak percobaan Maze Escape BFS")
    p.add_argument("--n", type=int, default=200, help="jumlah percobaan baru (default 200)")
    p.add_argument("--rows", type=int, default=10)
    p.add_argument("--cols", type=int, default=10)
    p.add_argument("--items", type=int, default=5)
    p.add_argument("--portals", type=int, default=2)
    p.add_argument("--vision", type=int, default=1)
    p.add_argument("--loop", type=float, default=0.08)
    p.add_argument("--vary-size", action="store_true",
                   help="acak ukuran maze & jumlah item tiap percobaan")
    p.add_argument("--min-size", type=int, default=8)
    p.add_argument("--max-size", type=int, default=14)
    p.add_argument("--min-items", type=int, default=3)
    p.add_argument("--max-items", type=int, default=8)
    p.add_argument("--start-seed", type=int, default=None,
                   help="seed awal (default: otomatis lanjut setelah seed terakhir)")
    p.add_argument("--fully-observable", action="store_true")
    p.add_argument("--no-gif", action="store_true", help="lewati pembuatan GIF (jauh lebih cepat)")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                   help="jumlah proses paralel")
    p.add_argument("--outdir", type=str, default="output")
    p.add_argument("--clean", action="store_true",
                   help="hapus percobaan_* & ringkasan.csv lama sebelum mulai dari 001")
    return p


def main():
    args = build_parser().parse_args()
    if args.n < 1:
        print("Nilai --n minimal 1.")
        return
    os.makedirs(args.outdir, exist_ok=True)
    if args.clean:
        for name in os.listdir(args.outdir):
            if name.startswith("percobaan_"):
                shutil.rmtree(os.path.join(args.outdir, name), ignore_errors=True)
        csv_old = os.path.join(args.outdir, "ringkasan.csv")
        if os.path.isfile(csv_old):
            os.remove(csv_old)

    start_no = next_experiment_number(args.outdir)
    existing_rows, seen, max_seed = load_summary_history(args.outdir)
    start_seed = args.start_seed if args.start_seed is not None else max(max_seed + 1, start_no)

    print(f"Membuat {args.n} dataset maze unik (mulai dari percobaan_{start_no:03d})...")
    datasets, skipped = build_datasets(args, start_no, seen, start_seed)
    end_no = datasets[-1]["no"]
    print(f"  -> {len(datasets)} maze unik siap: percobaan_{start_no:03d}..{end_no:03d} "
          f"(seed {datasets[0]['seed']}..{datasets[-1]['seed']}, {skipped} dilewati)")
    print(f"Menjalankan simulasi dengan {min(args.workers, len(datasets))} proses paralel "
          f"({'tanpa' if args.no_gif else 'dengan'} GIF)...\n")

    t0 = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(datasets))) as ex:
        futures = {ex.submit(run_one, ds, args): ds["no"] for ds in datasets}
        for i, fut in enumerate(as_completed(futures), 1):
            no = futures[fut]
            try:
                r = fut.result()
                results.append(r)
                print(f"[{i:>3}/{len(datasets)}] percobaan_{no:03d}: {r['status']:<8} "
                      f"{r['langkah']:>4} langkah, item {r['item_terkumpul']}/{r['items']} "
                      f"({r['durasi_detik']}s)")
            except Exception as e:
                print(f"[{i:>3}/{len(datasets)}] percobaan_{no:03d}: ERROR {e!r}")
                results.append({"percobaan": no, "status": f"error: {e!r}"})

    csv_path = write_summary_csv(args.outdir, existing_rows + results)

    ok = [r for r in results if r.get("status") == "success"]
    print("\n" + "=" * 60)
    print(f" SELESAI dalam {time.time() - t0:.1f} detik")
    print(f" Berhasil : {len(ok)}/{len(results)} percobaan baru "
          f"(percobaan_{start_no:03d}..{end_no:03d})")
    if ok:
        steps = [r["langkah"] for r in ok]
        print(f" Langkah  : rata-rata {sum(steps) / len(steps):.1f}, min {min(steps)}, max {max(steps)}")
    print(f" Rekap    : {csv_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
