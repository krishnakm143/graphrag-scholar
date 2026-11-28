.PHONY: install test lint format run eval export neo4j-up neo4j-load docker clean

install:
	pip install -e ".[dev]"

test:
	python -m pytest -q

lint:
	ruff check src tests

format:
	ruff format src tests && ruff check --fix src tests

run:
	uvicorn graphrag.api:app --reload --port 8000

eval:
	python -m graphrag.evaluate --ablations --out reports/eval_results.json

export:
	graphrag export --format json -o reports/graph.json
	graphrag export --format cypher -o reports/graph.cypher

neo4j-up:
	docker compose --profile neo4j up -d neo4j

neo4j-load: export
	docker compose exec -T neo4j cypher-shell -u neo4j -p graphrag-dev -f /import/graph.cypher

docker:
	docker compose up --build api

clean:
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info src/*.egg-info .cache
