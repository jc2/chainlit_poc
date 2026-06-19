.PHONY: up down build logs list-models db-up db-init clean-db

db-up:
	docker compose up -d db pgweb

db-init:
	PYTHONPATH=. uv run python scripts/db_init.py

up:
	docker compose up -d

down:
	docker compose down -v

clean-db:
	rm -rf ./db_data

build:
	docker compose up -d --build

logs:
	docker compose logs -f

list-models:
	PYTHONPATH=. uv run python scripts/list_models.py
