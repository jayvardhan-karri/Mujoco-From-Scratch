# pathlib, with-statements, and the if __name__ == "__main__" pattern.
from pathlib import Path

HERE = Path(__file__).parent              # the folder this script lives in
LOG = HERE / "fall_log.csv"               # the / operator joins path parts


def write_log(path, rows):
    # "with" opens the file and guarantees it is closed again, even if an error happens.
    with open(path, "w", encoding="utf-8") as f:
        f.write("t,z\n")
        for t, z in rows:
            f.write(f"{t:.2f},{z:.4f}\n")


def main():
    rows = [(i * 0.1, 1.0 - 0.5 * 9.81 * (i * 0.1) ** 2) for i in range(4)]
    write_log(LOG, rows)
    print("folder :", HERE.name)
    print("file   :", LOG.name, "| suffix:", LOG.suffix, "| exists:", LOG.exists())
    print(LOG.read_text(encoding="utf-8"), end="")
    LOG.unlink()                          # delete the file again (keep the examples folder tidy)


if __name__ == "__main__":                # True when run as a script, False when imported
    main()
