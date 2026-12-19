"""
Finding files whose stored (absolute) path came from another computer.

Trained models store absolute paths (e.g. kan.pt -> its surrogate.pt, a surrogate -> its data files). With the same
folder synchronised on several computers (OneDrive), the start of such a path differs: C:\\Users\\EscuderoLopezM\\
OneDrive - ...\\aKAN\\scripts\\results\\... on one, C:\\Users\\manel\\OneDrive - ...\\aKAN\\scripts\\results\\... on the
other. find_file() keeps the stored path if it exists; otherwise it tries ever shorter tails of it (results\\surrogate\\
...\\surrogate.pt, ...) below the akan folder, the current folder and any hint folders (e.g. the folder of the kan.pt),
and takes the first one that exists. Windows and POSIX separators both work.
"""
import os
import re

AKAN_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def find_file(path, hints=(), required=True, min_parts=2):
    """The stored path if it exists, else the same file found below AKAN_ROOT, the current folder or a hint folder
    (matching the longest tail of the stored path, at least min_parts components). None (required=False) or
    FileNotFoundError if not found."""
    if path is None:
        return None
    p = str(path)
    if os.path.exists(p):
        return p
    parts = [q for q in re.split(r'[\\/]+', p) if q and not re.fullmatch(r'[A-Za-z]:', q)]
    bases = []
    for b in [AKAN_ROOT, os.getcwd(), *[h for h in hints if h]]:
        b = os.path.abspath(b)
        if b not in bases:
            bases.append(b)
    for i in range(len(parts) - min_parts + 1):
        tail = parts[i:]
        for b in bases:
            cand = os.path.join(b, *tail)
            if os.path.exists(cand):
                return cand
    if required:
        raise FileNotFoundError(
            f"{p} not found, and no file with the same trailing path below {AKAN_ROOT}, {os.getcwd()}"
            + (f" or {', '.join(h for h in hints if h)}" if any(hints) else "")
            + ". If the file was created on another computer, copy / sync it into this akan folder, keeping its "
              "folder structure (e.g. results/surrogate/...).")
    return None
