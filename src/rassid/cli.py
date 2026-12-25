"""Command line: rassid run | bayes | report | site | pdf | serve | download"""

from __future__ import annotations

import argparse


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="rassid", description=__doc__)
    p.add_argument("command", choices=["run", "bayes", "report", "site", "pdf", "serve", "download"])
    p.add_argument("--line", default="wkcomp", help="pdf: line of business")
    p.add_argument("--code", type=int, help="pdf: insurer code")
    p.add_argument("--year", type=int, default=2007, help="pdf: valuation date, 1998 to 2007")
    p.add_argument("--language", default="en", choices=["en", "fr"], help="pdf: language of the report")
    p.add_argument("--out", default="reserve_report.pdf", help="pdf: file to write")
    a = p.parse_args(argv)
    if a.command == "download":
        from rassid.data.source import fetch

        for group in ("design", "test", "published"):
            fetch(group)
    elif a.command == "run":
        from rassid.pipeline import main as job

        job()
    elif a.command == "bayes":
        from rassid.data.panel import load_panel
        from rassid.pipeline import step_bayes

        step_bayes(load_panel("full"))
    elif a.command == "report":
        from rassid.report import write

        write()
    elif a.command == "site":
        from rassid.site.build import build

        print(build())
    elif a.command == "pdf":
        from rassid.pdf import write as job

        print(job(a.line, a.code, a.year, a.language, a.out))
    else:
        import uvicorn

        uvicorn.run("rassid.api.main:app", host="0.0.0.0", port=8000)


if __name__ == "__main__":
    main()
