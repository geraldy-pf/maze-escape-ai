"""
experiment_utils.py
===================
Helper bersama untuk `main.py` dan `batch_run.py`:
  - Penomoran folder percobaan otomatis (`percobaan_001`, `percobaan_002`, ...),
    selalu melanjutkan nomor tertinggi yang sudah ada di folder output.
  - Sidik jari maze (SHA-1) & pembacaan/penambahan `ringkasan.csv` agar tidak
    ada dataset duplikat dan rekap lama tidak tertimpa.
  - Penyimpanan artefak tiap percobaan (`maze.txt`, `log.txt`, `hasil_akhir.png`,
    `simulasi.gif`).
"""

import csv
import hashlib
import os
import re
import time

from maze_env import maze_to_text

SUMMARY_FIELDS = [
    "percobaan", "seed", "rows", "cols", "items", "portals", "status",
    "langkah", "item_terkumpul", "teleport", "persen_peta_diketahui",
    "durasi_detik", "fingerprint",
]

_FOLDER_RE = re.compile(r"^percobaan_(\d+)$")


def next_experiment_number(outdir):
    """Cari nomor `percobaan_XXX` tertinggi di `outdir`, kembalikan nomor berikutnya."""
    if not os.path.isdir(outdir):
        return 1
    max_no = 0
    for name in os.listdir(outdir):
        m = _FOLDER_RE.match(name)
        if m and os.path.isdir(os.path.join(outdir, name)):
            max_no = max(max_no, int(m.group(1)))
    return max_no + 1


def fingerprint(grid, start, exit_pos, items, portal_pairs):
    """Sidik jari SHA-1 unik untuk kombinasi labirin + start + exit + item + portal."""
    portals = sorted(tuple(sorted(p)) for p in portal_pairs)
    raw = repr((grid, start, exit_pos, sorted(items), portals))
    return hashlib.sha1(raw.encode()).hexdigest()


def load_summary_history(outdir):
    """
    Baca `outdir/ringkasan.csv` (jika ada) dan kembalikan:
      (rows_lama, set_fingerprint_lama, seed_terbesar_lama)
    """
    csv_path = os.path.join(outdir, "ringkasan.csv")
    if not os.path.isfile(csv_path):
        return [], set(), 0

    rows, seen, max_seed = [], set(), 0
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)
            fp = row.get("fingerprint")
            if fp:
                seen.add(fp)
            try:
                max_seed = max(max_seed, int(row.get("seed", 0)))
            except (TypeError, ValueError):
                pass
    return rows, seen, max_seed


def write_summary_csv(outdir, rows):
    """Tulis `outdir/ringkasan.csv` terurut berdasarkan nomor percobaan."""
    os.makedirs(outdir, exist_ok=True)
    csv_path = os.path.join(outdir, "ringkasan.csv")

    def sort_key(r):
        try:
            return int(r.get("percobaan", 0))
        except (TypeError, ValueError):
            return 0

    ordered = sorted(rows, key=sort_key)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(ordered)
    return csv_path


def append_summary_row(outdir, new_row):
    """Tambahkan 1 baris hasil ke `outdir/ringkasan.csv` tanpa menimpa baris lama."""
    existing, _, _ = load_summary_history(outdir)
    existing.append(new_row)
    return write_summary_csv(outdir, existing)


def known_map_text(agent, env):
    """Representasi ASCII dari peta yang sudah diketahui agent."""
    lines = []
    for r in range(env.rows):
        row = ""
        for c in range(env.cols):
            cell = (r, c)
            if cell == agent.pos:
                row += "A"
            elif cell == env.start:
                row += "S"
            elif cell == agent.known_exit:
                row += "E"
            elif cell in agent.known_items - agent.collected_items:
                row += "*"
            elif cell in agent.known_portals:
                row += str(agent.known_portals[cell] % 10)
            elif agent.known_map.get(cell) == "wall":
                row += "#"
            elif agent.known_map.get(cell) == "free":
                row += "."
            else:
                row += " "
        lines.append(row)
    return "\n".join(lines)


def save_experiment_outputs(
    folder, no, seed, logical_rows, logical_cols, env, agent, status, n_steps,
    fully_observable=False, fp=None, make_gif=True, t_start=None,
):
    """Simpan `maze.txt`, `log.txt`, `hasil_akhir.png`, dan (opsional) `simulasi.gif`."""
    from visualize import plot_final_result, make_animation

    t0 = t_start if t_start is not None else time.time()
    os.makedirs(folder, exist_ok=True)
    fp = fp or fingerprint(env.grid, env.start, env.exit_pos, env.original_items, env.portal_pairs)
    n_teleport = sum(1 for e in agent.log if e["action"].endswith("+teleport"))

    with open(os.path.join(folder, "maze.txt"), "w", encoding="utf-8") as f:
        f.write(maze_to_text(env.grid, env.start, env.exit_pos, env.original_items, env.portal_pairs))

    with open(os.path.join(folder, "log.txt"), "w", encoding="utf-8") as f:
        f.write(f"PERCOBAAN {no}\n")
        f.write(f"Seed            : {seed}\n")
        f.write(f"Sidik jari maze : {fp}\n")
        f.write(f"Ukuran logis    : {logical_rows} x {logical_cols} "
                f"(grid aktual {env.rows} x {env.cols})\n")
        f.write(f"Jumlah item     : {env.total_items}\n")
        f.write(f"Portal          : {len(env.portal_pairs)} pasang\n")
        f.write(f"Start -> Exit   : {env.start} -> {env.exit_pos}\n")
        f.write(f"Observability   : {'Fully' if fully_observable else 'Partially'} "
                f"(radius {agent.vision_radius})\n")
        f.write("-" * 60 + "\n")
        for e in agent.log:
            f.write(f"Langkah {e['step']:>4} -> {e['to']} | aksi: {e['action']}\n")
        f.write("-" * 60 + "\n")
        f.write(f"HASIL: {status.upper()} | langkah: {n_steps} | item: "
                f"{len(agent.collected_items)}/{env.total_items} | teleport: {n_teleport}\n\n")
        f.write("Peta yang diketahui agent di akhir:\n")
        f.write(known_map_text(agent, env) + "\n")

    png_path = os.path.join(folder, "hasil_akhir.png")
    plot_final_result(env, agent, png_path)

    gif_path = None
    if make_gif:
        gif_path = os.path.join(folder, "simulasi.gif")
        make_animation(env, agent, gif_path)

    known_free = sum(1 for t in agent.known_map.values() if t == "free")
    total_free = sum(row.count("free") for row in env.grid)
    summary_row = {
        "percobaan": no,
        "seed": seed,
        "rows": logical_rows,
        "cols": logical_cols,
        "items": env.total_items,
        "portals": len(env.portal_pairs),
        "status": status,
        "langkah": n_steps,
        "item_terkumpul": len(agent.collected_items),
        "teleport": n_teleport,
        "persen_peta_diketahui": round(100 * known_free / total_free, 1) if total_free else 0.0,
        "durasi_detik": round(time.time() - t0, 2),
        "fingerprint": fp,
    }
    return png_path, gif_path, summary_row
