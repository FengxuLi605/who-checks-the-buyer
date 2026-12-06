# Who Checks the Buyer? Credible Bonuses for AI Services

A buyer hires an AI provider to write code. The provider chooses how much computation to use, and only the buyer can check the answer against its own records. Why should the provider incur the cost of a larger model when the buyer could skip the test or hide a passing result to avoid paying the bonus?

The paper studies a contract that uses a public screen to select deliveries for private testing. An independent verifier can inspect a receipt to establish whether the buyer ran the assigned test and reported its result honestly. We characterize the incentives a bounded bonus can provide, derive a rule for setting contract terms from paired observations, and compare the buyer’s spending with the joint gains to buyer and provider.

| Document | PDF | LaTeX |
| --- | --- | --- |
| Research paper, including references | [Paper (5 pages)](paper/main.pdf) | [main.tex](latex/main.tex) |
| Technical appendix A–I, including proofs and empirical details | [Appendix (9 pages)](paper/appendix.pdf) | [appendix.tex](latex/appendix.tex) |

## Findings

The analysis uses archived Llama 3 8B and 70B Instruct answers to the same 1,140 BigCodeBench tasks. We fit the contracts on 800 tasks and evaluate their posted terms on 340 previously examined tasks. The answers and functional grades come from the benchmark. Payments, audits and routing decisions are counterfactual. Bonus caps apply per order. Spending and profit differences below are in dollars per 1,000 orders under the paper’s tariff and token assumptions.

- At the five-cent bonus cap, public checks alone can give 70B a payment advantage of at most $1.75 on the design sample, below its $1.85 extra compute cost. Under the $7.45 verified offer, the provider earns the same profit using 70B or 8B directly. It can earn $0.27 more by starting with 8B and escalating only after a public failure.
- A contract that gives direct 70B a strict advantage over all four alternatives on the design sample costs the buyer $8.98 above the base fee. On holdout, direct 70B leads its most profitable alternative by $0.036. This comparison covers the five policies studied.
- At a common six-cent cap, making direct 70B as profitable as direct 8B costs the buyer $40.17 above the base fee with public bonuses alone, or $7.36 with verified testing. The latter figure includes $1.26 for tests and audits. At ten cents per additional functional pass, only the verified offer is worth signing. Relative to ordering 8B, the buyer gains $4.27 and the two parties together gain $8.51. [Archived contract comparisons](results/summary.json)

## Repository

| Location | Contents |
| --- | --- |
| [paper/](paper/) | Final PDFs of the article and technical appendix. |
| [latex/](latex/) | Editable article and appendix, NeurIPS style file and figures. |
| [src/](src/) | Data reconstruction, contract optimization, experiment scripts, numerical checks and plotting. |
| [data/](data/) | [Paired task records](data/paired_tasks.csv), [upstream sources and checksums](data/sources.json), and the [tariff snapshot](data/public_terms.json). |
| [results/](results/) | Archived contract terms, payoffs, uncertainty estimates and sensitivity tables in CSV and JSON. |

## Reproduction

From the repository root, use Python 3.11 (tested with 3.11.4). Building the PDFs also requires pdfLaTeX and `latexmk` (tested with TeX Live 2023), and Poppler’s `pdftotext` for checking the printed exhibits.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
```

Once the dependencies are installed, the command runs offline using the included data. It regenerates the results and figures, builds both PDFs in `paper/`, checks their printed exhibits, and writes the Overleaf and submission ZIPs to `build/`.

To reconstruct the paired data from the four pinned BigCodeBench files, run `python reproduce.py --raw-cache ../bigcodebench-cache`. The first run downloads any missing inputs, verifies their checksums, and compares the reconstructed records with the included CSV.

To rebuild just the two PDFs from the archived figures, run these commands from the repository root.

```sh
mkdir -p build/latex
latexmk -cd -pdf -outdir=../build/latex latex/main.tex latex/appendix.tex
cp build/latex/main.pdf build/latex/appendix.pdf paper/
```
