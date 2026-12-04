from __future__ import annotations

import argparse


def main() -> None:
    ap = argparse.ArgumentParser(prog="monitor")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="run the API + web UI")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    sub.add_parser("demo", help="generate SYNTHETIC demo sessions")
    sub.add_parser("eval", help="evaluate on the Held-out Set")
    args = ap.parse_args()
    if args.cmd == "serve":
        import uvicorn
        uvicorn.run("server.main:app", host=args.host, port=args.port)
    elif args.cmd == "demo":
        from .demo.make_synthetic import main as m
        m()
    elif args.cmd == "eval":
        from .eval.evaluate import main as m
        m()


if __name__ == "__main__":
    main()
