import ctypes
import errno
import os
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile


AT_FDCWD = -100
RENAME_NOREPLACE = 1


def _publish_output(temporary, path):
    try:
        os.link(temporary, path)
    except OSError as error:
        if error.errno not in (errno.EPERM, errno.EOPNOTSUPP, errno.ENOSYS):
            raise
        # exFAT supports atomic rename without replacement but lacks hard links.
        rename = getattr(ctypes.CDLL(None, use_errno=True), "renameat2", None)
        if rename is None:
            raise
        if rename(AT_FDCWD, os.fsencode(temporary), AT_FDCWD, os.fsencode(path), RENAME_NOREPLACE) != 0:
            code = ctypes.get_errno()
            raise OSError(code, os.strerror(code), path) from error


@contextmanager
def new_outputs(paths):
    with ExitStack() as stack:
        staged = []
        for path in paths:
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                raise FileExistsError(f"输出已存在：{path}")
            temporary = NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False)
            stack.callback(Path(temporary.name).unlink, missing_ok=True)
            staged.append(stack.enter_context(temporary))
        yield staged
        published = []
        try:
            for temporary, path in zip(staged, paths):
                temporary.flush()
                _publish_output(temporary.name, path)
                published.append(path)
        except BaseException:
            for path in published:
                path.unlink(missing_ok=True)
            raise


@contextmanager
def new_output(path):
    with new_outputs((path,)) as (stream,):
        yield stream
