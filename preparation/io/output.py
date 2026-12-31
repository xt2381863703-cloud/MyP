import os
from contextlib import ExitStack, contextmanager
from tempfile import NamedTemporaryFile


@contextmanager
def new_outputs(paths):
    with ExitStack() as stack:
        staged = []
        for path in paths:
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                raise FileExistsError(f"输出已存在：{path}")
            staged.append(stack.enter_context(NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.")))
        yield staged
        linked = []
        try:
            for temporary, path in zip(staged, paths):
                temporary.flush()
                os.link(temporary.name, path)
                linked.append(path)
        except BaseException:
            for path in linked:
                path.unlink(missing_ok=True)
            raise


@contextmanager
def new_output(path):
    with new_outputs((path,)) as (stream,):
        yield stream
