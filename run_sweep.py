from multiprocessing import Pool
from tqdm import tqdm
import time
from utils import *


def main():
    sweep = build_sweep()
    total_jobs = len(sweep)
    print(f"Total jobs: {total_jobs}")

    NUM_WORKERS = 13

    start = time.time()

    with Pool(NUM_WORKERS) as pool:
        progress = tqdm(pool.imap_unordered(worker, sweep), total=total_jobs)

        for _ in progress:
            elapsed = time.time() - start
            done = progress.n
            remaining = total_jobs - done

            # average time per job
            avg_time = elapsed / max(done, 1)

            # ETA
            eta = remaining * avg_time

            progress.set_postfix({
                "elapsed": f"{elapsed:.1f}s",
                "eta": f"{eta:.1f}s"
            })

    total_time = time.time() - start
    print(f"\nAll jobs complete. Total runtime: {total_time:.2f} seconds.")

if __name__ == "__main__":
    main()
