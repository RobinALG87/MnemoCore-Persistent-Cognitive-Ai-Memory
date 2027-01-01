"""``python -m mnemocore``: the same command as ``mnemocore``, with quicker hooks."""

import io
import sys

from mnemocore.cli import hook_entry


def main() -> int:
    words = sys.argv[1:]
    event = None
    if words:
        settled, event = hook_entry.settle(words)
        if settled:
            return 0
    from mnemocore.cli.v3_cli import main as run

    return run(words, stdin=None if event is None else io.BytesIO(event))


if __name__ == "__main__":
    raise SystemExit(main())
