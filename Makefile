.PHONY: all test lint bayes
all:                         # every number, the report and the page: about 3 minutes
	rassid run && python experiments/learners.py && rassid report && rassid site
	rassid pdf --language en --out docs/examples/reserve_report_en.pdf
	rassid pdf --language fr --line ppauto --out docs/examples/rapport_provision_fr.pdf
bayes:                       # the Bayesian comparison, about 20 minutes, needs pip install -e ".[bayes]"
	rassid bayes
test:
	pytest -q
lint:
	ruff check .
