"""Rebuild the numerical results, five-page paper, technical appendix and release bundles."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
LATEX = ROOT / "latex"
PAPER = ROOT / "paper"
BUILD = ROOT / "build"


def run_python(script, *args, env):
    subprocess.run([sys.executable, "-B", script, *args], cwd=SRC, env=env, check=True)


def bundle(path, members, relative_to, scratch):
    staged = scratch / path.name
    with ZipFile(staged, "w", compression=ZIP_DEFLATED) as archive:
        for member in sorted(set(members)):
            archive.write(member, member.relative_to(relative_to))
    with ZipFile(staged) as archive:
        if archive.testzip() is not None:
            raise ValueError(f"Could not verify {staged.name}")
    shutil.copyfile(staged, path)


def package_release(scratch):
    source = [LATEX / "main.tex", LATEX / "appendix.tex", LATEX / "neurips_2026.sty",
              *LATEX.joinpath("figures").glob("*.pdf")]
    bundle(BUILD / "overleaf.zip", source, LATEX, scratch)

    replication = [ROOT / "README.md", ROOT / ".gitattributes", ROOT / ".gitignore",
                   ROOT / "requirements.txt", ROOT / "reproduce.py",
                   *SRC.glob("*.py")]
    for directory in (ROOT / "data", ROOT / "results"):
        replication.extend(directory.glob("*.csv"))
        replication.extend(directory.glob("*.json"))
    bundle(BUILD / "submission.zip", [*source, *replication, PAPER / "main.pdf",
                                      PAPER / "appendix.pdf", LATEX / "figures/welfare_frontier.png"], ROOT, scratch)


def check_printed_exhibits(paper_pages, appendix_pages):
    """Compare the typeset procurement examples, frequencies and policy payoffs with their source rows."""
    results = ROOT / "results"
    documents = {"paper": paper_pages, "appendix": appendix_pages}
    normalized = {name: [" ".join(page.replace("−", "-").split()) for page in pages]
                  for name, pages in documents.items()}

    def check(document, page, text):
        if text not in normalized[document][page - 1]:
            raise ValueError(f"{document.title()} page {page} disagrees with a generated exhibit: {text}")

    def rows(name):
        with (results / name).open(newline="") as stream:
            return list(csv.DictReader(stream))

    for row in rows("contracts.csv"):
        if row["contract"] == "Public screen":
            continue
        if row["split"] == "design":
            check("paper", 4, f'{float(row["p_if_screen_1"]):.2%}')
            check("paper", 4, f'${float(row["principal_expenditure_above_base_per_1000_high"]):.2f}')
        else:
            for key in ("boot_lo_per_1000", "boot_hi_per_1000"):
                check("appendix", 7, f"{float(row[key]):.6f}")
    for row in rows("fine_thresholds.csv"):
        check("paper", 4, f'{float(row["minimum_fine_cents"]):.4f}')

    six = json.loads((results / "summary.json").read_text())["six_cent_design_comparison"]
    for key, label in (("public_only", "Public bonus only"), ("audited", "Bonus with verified testing")):
        plan = six[key]
        check("paper", 5, f'{label} ${plan["buyer_spending_above_base_USD_per_1000"]:.2f} '
                          f'${plan["verification_resources_USD_per_1000"]:.2f}')
    check("paper", 5, f'${six["audited"]["buyer_gain_over_base_L_USD_per_1000"]:.2f}')

    for row in rows("cell_frequencies.csv"):
        counts = " ".join(row[k] for k in ("n_high", "n_low", "high_only", "low_only", "both", "neither"))
        check("appendix", 7, f'({row["x"]},{row["y"]}) {counts}')
    for row in rows("split_summary.csv"):
        check("appendix", 7, f'{row["issues"]}/{row["permutations"]} {row["holdout_weak_ic_count"]}/{row["issues"]}')

    payoffs = rows("routing_payoffs.csv")
    policies = ("direct_70B", "direct_8B", "upgrade_on_quick_fail", "upgrade_on_quick_pass", "always_upgrade")
    for split, offer in sorted({(r["split"], r["offer"]) for r in payoffs}):
        by_policy = {r["policy"]: r for r in payoffs if (r["split"], r["offer"]) == (split, offer)}
        high = by_policy["direct_70B"]
        amounts = [high["buyer_spending_above_base_USD_per_1000"], high["verification_USD_per_1000"]]
        amounts.extend(by_policy[p]["seller_profit_including_base_USD_per_1000"] for p in policies)
        check("appendix", 8, " ".join(f"{float(amount):.3f}" for amount in amounts))


def build_papers(scratch, env):
    documents = {}
    for stem in ("main", "appendix"):
        build = scratch / stem
        build.mkdir()
        subprocess.run(["latexmk", "-pdf", "-silent", "-halt-on-error", "-interaction=nonstopmode",
                        f"-outdir={build}", f"{stem}.tex"], cwd=LATEX, env=env, check=True)
        log = (build / f"{stem}.log").read_text()
        if any(message in log for message in ("undefined references", "undefined citations", "Overfull ")):
            raise ValueError(f"Check typesetting in {stem}")
        pdf = build / f"{stem}.pdf"
        documents[stem] = subprocess.check_output(["pdftotext", "-layout", str(pdf), "-"]).decode().split("\f")[:-1]

    paper, appendix = documents["main"], documents["appendix"]
    if len(paper) != 5 or "References" not in paper[4]:
        raise ValueError("Expected a five-page paper with references on page 5")
    if len(appendix) != 9 or "technical appendix" not in appendix[0].lower():
        raise ValueError("Expected a nine-page technical appendix")
    check_printed_exhibits(paper, appendix)
    PAPER.mkdir(exist_ok=True)
    for stem in documents:
        shutil.copyfile(scratch / stem / f"{stem}.pdf", PAPER / f"{stem}.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-cache", type=Path, help="Rebuild the rows from pinned upstream files. Missing inputs are downloaded here.")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="stat211-reproduce-") as folder:
        scratch = Path(folder)
        env = dict(os.environ, MPLCONFIGDIR=str(scratch / "mpl"), SOURCE_DATE_EPOCH="1796342400")
        if args.raw_cache is not None:
            raw = scratch / "rebuilt"
            run_python("build_data.py", "--cache", str(args.raw_cache.resolve()), "--output-dir", str(raw), env=env)
            for name in ("sources.json", "paired_tasks.csv"):
                if (raw / name).read_bytes() != (ROOT / "data" / name).read_bytes():
                    raise ValueError(f"Raw rebuild differs from packaged {name}")
        for script in ("contract_analysis.py", "routing_revision.py", "split_revision.py", "economic_revision.py",
                       "verify_contracts.py", "verify_revision.py", "test_routing_revision.py", "plot_welfare.py"):
            run_python(script, env=env)
        run_python("economic_revision.py", "--plot", env=env)
        BUILD.mkdir(exist_ok=True)
        build_papers(scratch, env)
        package_release(scratch)
    print("Rebuilt all exhibits, paper/main.pdf, paper/appendix.pdf and the two release ZIPs in build/.")


if __name__ == "__main__":
    main()
