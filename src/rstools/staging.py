"""Copy data files to fast local storage before processing."""

from pathlib import Path
import shutil


def stage_files(src, nfiles=None, dst="/lscratch", patterns=("*.fits", "*.asdf")):
    """
    Copy the first data files from a source folder to fast local storage.

    The files in ``src`` that match any of ``patterns`` are sorted by name, and the
    first ``nfiles`` are copied to ``dst``. A file already in ``dst`` with the same
    size as the original is skipped, so repeated calls copy only what is missing.

    Parameters
    ----------
    src : str or pathlib.Path
        Folder holding the original files, e.g. an S3 bucket mounted on the
        instance.
    nfiles : int, optional
        Number of files to stage, taken in name order. Default ``None`` stages
        every matching file.
    dst : str or pathlib.Path, optional
        Destination folder, typically on instance storage. Created if it does not
        exist. Default is ``/lscratch``.
    patterns : str or sequence of str, optional
        Glob patterns of the files to stage. Default ``("*.fits", "*.asdf")``
        takes FITS files and ASDF files (e.g. Roman Space Telescope data).

    Returns
    -------
    staged : list of pathlib.Path
        Paths of the staged files in ``dst``, in name order.

    Raises
    ------
    FileNotFoundError
        If ``src`` is not a folder.

    Notes
    -----
    1) A file in ``dst`` whose size differs from the original, such as one left by
       an interrupted copy, is copied again.
    2) Each file is first copied under a temporary ``.part`` name and renamed when
       complete, so a partial copy never carries the real file name.
    3) Instance storage is erased when an AWS instance is stopped (not on reboot).
       Call this again after a stop and start to recopy the files.
    4) Algorithm designed by Bernard J. Rauscher, Principal Scientist, Rauscher
       Scientific LLC. Implementation and documentation assisted by AI
       (Claude and Gemini).

    Examples
    --------
    >>> files = stage_files("/home/ubuntu/s3-bucket/data", 5)   # doctest: +SKIP
    present data_000.fits
    copied  data_001.fits
    ...
    """
    src, dst = Path(src), Path(dst)
    if not src.is_dir():
        raise FileNotFoundError(f"Source folder not found: {src}")
    if isinstance(patterns, str):
        patterns = (patterns,)

    # A set, so a file matched by two patterns is staged once.
    found = sorted({f for p in patterns for f in src.glob(p) if f.is_file()},
                   key=lambda f: f.name)
    if nfiles is not None:
        found = found[:nfiles]

    dst.mkdir(parents=True, exist_ok=True)
    staged = []
    for f in found:
        target = dst / f.name
        if not target.exists() or target.stat().st_size != f.stat().st_size:
            tmp = target.with_name(target.name + ".part")
            shutil.copyfile(f, tmp)
            tmp.rename(target)
            print(f"copied  {f.name}")
        else:
            print(f"present {f.name}")
        staged.append(target)
    return staged
