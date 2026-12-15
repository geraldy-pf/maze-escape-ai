"""
main.py
=======
Entry point simulasi "Maze Escape & Item Collector Agent Berbasis BFS".

Setiap kali dijalankan, hasil otomatis disimpan ke folder percobaan berikutnya
(`output/percobaan_001/`, `percobaan_002/`, dst.) berisi `hasil_akhir.png`,
`simulasi.gif`, `maze.txt`, dan `log.txt`, serta dicatat ke `output/ringkasan.csv`.

Contoh pemakaian:
    python main.py
    python main.py --rows 12 --cols 12 --items 6 --seed 42 --animate
    python main.py --maze-file contoh_maze.txt --animate
    python main.py --fully-observable        # eksperimen: matikan Partially Observable
    python main.py --portals 0               # matikan gimmick teleport portal
    python main.py --no-gif                  # lewati pembuatan GIF agar lebih cepat
"""

import argparse
import os
import random
import time

from maze_env import (
    MazeEnvironment,
    generate_random_maze,
    load_maze_from_text,
    place_portals,
    validate_maze,
)
from agent import MazeAgent
from experiment_utils import (
    append_summary_row,
    fingerprint,
    known_map_text,
    load_summary_history,
    next_experiment_number,
    save_experiment_outputs,
)


def print_known_map(agent, env):
    """Cetak representasi teks peta yang SUDAH diketahui agent saat ini."""
    print(known_map_text(agent, env))


def build_parser():
    p = argparse.ArgumentParser(description="Simulasi Maze Escape & Item Collector Agent (BFS)")
    p.add_argument("--rows", type=int, default=10, help="jumlah baris sel logis maze (default 10)")
    p.add_argument("--cols", type=int, default=10, help="jumlah kolom sel logis maze (default 10)")
    p.add_argument("--items", type=int, default=5, help="jumlah item yang disebar (default 5)")
    p.add_argument("--vision", type=int, default=1,
                    help="radius sensor agent dalam langkah Manhattan (default 1 = tetangga langsung)")
    p.add_argument("--loop", type=float, default=0.08,
                    help="proporsi dinding ekstra yang dibuka agar ada rute memutar (default 0.08)")
    p.add_argument("--portals", type=int, default=2,
                    help="jumlah pasang portal teleport dua arah di dead-end (default 2, 0 = nonaktif)")
    p.add_argument("--seed", type=int, default=None, help="seed random agar hasil bisa direproduksi")
    p.add_argument("--maze-file", type=str, default=None,
                    help="path file teks maze custom (#/./S/E/I/1-9), menggantikan maze random")
    p.add_argument("--fully-observable", action="store_true",
                    help="eksperimen: paksa agent langsung tahu seluruh peta (vision radius maksimum)")
    p.add_argument("--animate", action="store_true",
                    help="buat animasi GIF (aktif otomatis kecuali --no-gif dipakai)")
    p.add_argument("--no-gif", action="store_true", help="lewati pembuatan animasi GIF")
    p.add_argument("--outdir", type=str, default="output", help="folder utama output percobaan")
    return p


def _generate_unique_maze(args, seen_fps, start_seed):
    seed = start_seed
    while True:
        rng = random.Random(seed)
        grid, start, exit_pos, items = generate_random_maze(
            args.rows, args.cols, args.items, rng=rng, loop_factor=args.loop
        )
        portal_pairs = place_portals(grid, start, exit_pos, items, args.portals, rng=rng)
        ok, _ = validate_maze(grid, start, exit_pos, items, portal_pairs)
        fp = fingerprint(grid, start, exit_pos, items, portal_pairs)
        if ok and fp not in seen_fps:
            return grid, start, exit_pos, items, portal_pairs, seed, fp
        seed += 1


def main():
    t0 = time.time()
    args = build_parser().parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    no = next_experiment_number(args.outdir)
    _, seen_fps, max_seed = load_summary_history(args.outdir)

    if args.maze_file:
        with open(args.maze_file, "r", encoding="utf-8") as f:
            grid, start, exit_pos, items, portal_pairs = load_maze_from_text(f.read())
        seed_label = "custom"
        logical_rows = (len(grid) - 1) // 2
        logical_cols = (len(grid[0]) - 1) // 2
        fp = fingerprint(grid, start, exit_pos, items, portal_pairs)
    elif args.seed is not None:
        rng = random.Random(args.seed)
        grid, start, exit_pos, items = generate_random_maze(
            args.rows, args.cols, args.items, rng=rng, loop_factor=args.loop
        )
        portal_pairs = place_portals(grid, start, exit_pos, items, args.portals, rng=rng)
        seed_label = args.seed
        logical_rows, logical_cols = args.rows, args.cols
        fp = fingerprint(grid, start, exit_pos, items, portal_pairs)
    else:
        grid, start, exit_pos, items, portal_pairs, seed_label, fp = _generate_unique_maze(
            args, seen_fps, max(max_seed + 1, no)
        )
        logical_rows, logical_cols = args.rows, args.cols

    env = MazeEnvironment(grid, start, exit_pos, items, portal_pairs=portal_pairs)
    vision_radius = (env.rows + env.cols) if args.fully_observable else args.vision
    agent = MazeAgent(env, vision_radius=vision_radius)

    gimmick_desc = (f"teleport portal dua arah ({len(env.portal_pairs)} pasang)"
                     if env.portal_pairs else "belum ada")

    print("=" * 62)
    print(f" SIMULASI PERCOBAAN #{no}: Maze Escape & Item Collector (BFS)")
    print("=" * 62)
    print(f" Seed                 : {seed_label}")
    print(f" Ukuran grid aktual   : {env.rows} x {env.cols}")
    print(f" Jumlah item          : {env.total_items}")
    print(f" Start -> Exit        : {env.start} -> {env.exit_pos}")
    print(" Keputusan Pertimbangan:")
    print(f"   1. Observability    : {'Fully' if args.fully_observable else 'Partially'} Observable"
          f" (radius sensor = {vision_radius})")
    print("   2. Jumlah agent     : Single Agent")
    print("   3. Algoritma        : Pure BFS (tanpa heuristic)")
    print(f"   4. Elemen tambahan  : {gimmick_desc}")
    print("-" * 62)

    status, n_steps = agent.run()

    for entry in agent.log:
        print(f" Langkah {entry['step']:>3} -> pindah ke {entry['to']} "
              f"| aksi: {entry['action']}")

    print("-" * 62)
    if status == "success":
        print(f" HASIL: BERHASIL keluar labirin dalam {n_steps} langkah, "
              f"{len(agent.collected_items)}/{env.total_items} item terkumpul.")
    elif status == "buntu":
        print(f" HASIL: BUNTU setelah {n_steps} langkah -- tidak ada area tersisa "
              f"untuk dijelajahi (maze mungkin tidak solvable dari sini).")
    else:
        print(f" HASIL: TIMEOUT setelah {n_steps} langkah (melebihi batas {agent.max_steps}).")

    print("\n Peta yang diketahui agent pada akhir simulasi:")
    print_known_map(agent, env)

    folder = os.path.join(args.outdir, f"percobaan_{no:03d}")
    make_gif = not args.no_gif
    png_path, gif_path, summary_row = save_experiment_outputs(
        folder=folder,
        no=no,
        seed=seed_label,
        logical_rows=logical_rows,
        logical_cols=logical_cols,
        env=env,
        agent=agent,
        status=status,
        n_steps=n_steps,
        fully_observable=args.fully_observable,
        fp=fp,
        make_gif=make_gif,
        t_start=t0,
    )
    csv_path = append_summary_row(args.outdir, summary_row)

    print(f"\n Folder percobaan      : {folder}")
    print(f" Visualisasi akhir     : {png_path}")
    if gif_path:
        print(f" Animasi eksplorasi    : {gif_path}")
    print(f" Rekap diperbarui      : {csv_path}")


if __name__ == "__main__":
    main()
