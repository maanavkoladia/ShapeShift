"""CLI for one cycle-by-cycle GEMM; standard library only."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path

from systolic import Config, Gemm, Simulator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=int, required=True)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--rows", type=int, default=64)
    parser.add_argument("--cols", type=int, default=64)
    parser.add_argument("--wave-rows", type=int, default=128)
    parser.add_argument("--clock-mhz", type=float)
    parser.add_argument("--matrices", type=Path, help='JSON object containing "a" and "b" integer matrices')
    parser.add_argument("--output", type=Path, help="Full result JSON, including PE counts")
    parser.add_argument("--trace", type=Path, help="Stream one JSON record per cycle")
    parser.add_argument("--detailed-trace", action="store_true", help="Include active PE coordinates")
    args = parser.parse_args()
    try:
        cfg = Config(args.rows, args.cols, args.wave_rows, args.clock_mhz)
        shape = Gemm(args.m, args.k, args.n)
        matrices = json.loads(args.matrices.read_text()) if args.matrices else {}
        if args.matrices and ("a" not in matrices or "b" not in matrices):
            raise ValueError('Matrix JSON requires both "a" and "b"')
        paths = [p.resolve() for p in (args.matrices, args.output, args.trace) if p]
        if len(set(paths)) != len(paths):
            raise ValueError("Input, result, and trace paths must be distinct")
        with ExitStack() as stack:
            stream = None
            if args.trace:
                args.trace.parent.mkdir(parents=True, exist_ok=True)
                stream = stack.enter_context(args.trace.open("w", encoding="utf-8"))
            callback = (lambda record: stream.write(json.dumps(record) + "\n")) if stream else None
            result = Simulator(cfg).run(shape, matrices.get("a"), matrices.get("b"),
                                        callback, args.detailed_trace)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result["summary"], indent=2))
    except (ValueError, OSError, TypeError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
