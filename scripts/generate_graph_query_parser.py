import subprocess
from pathlib import Path

from antlerinator.download import download


def main():
    root = Path(__file__).resolve().parents[1]
    subprocess.run(
        [
            "java",
            "-jar",
            download(lazy=True),
            "-Dlanguage=Python3",
            "-Xexact-output-dir",
            "-o",
            "project/_generated",
            "project/GraphQuery.g4",
        ],
        cwd=root,
        check=True,
    )


if __name__ == "__main__":
    main()
