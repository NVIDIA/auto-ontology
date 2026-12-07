#!/bin/zsh
# ABOUTME: Brings up one clone stack, waits for its ingest, runs the Nemotron semantic compile once, turns compile off,
# ABOUTME: prints the counts and stops the stack again (Docker memory is small; compile one or two clones at a time).
# SPDX-License-Identifier: Apache-2.0
set -e
cd "$(dirname "$0")"
stack=$1; port=$2
docker compose -p $stack --env-file .env --env-file stacks/$stack.env up -d 2>&1 | grep -E 'rror' || true
for i in $(seq 1 200); do docker logs $stack-ingestion-service 2>&1 | grep -q -E 'ingest: (finished|.*failed)|giving up' && break; sleep 6; done
docker logs $stack-ingestion-service 2>&1 | grep -E 'ingest: finished|failed' | tail -1 | cut -c1-160
until [ "$(docker inspect -f '{{.State.Health.Status}}' $stack-frontend 2>/dev/null)" = healthy ]; do sleep 3; done
set -a; . ./.env; set +a
J=/tmp/$stack-cookies.txt; rm -f $J
H=(-H 'Content-Type: application/json' -H "Origin: http://localhost:$port" -b $J -c $J)
curl -s -o /dev/null -w 'sign-in %{http_code}\n' "${H[@]}" -X POST http://localhost:$port/api/auth/sign-in/email -d "{\"email\":\"$AUTO_ONTOLOGY_ADMIN_EMAIL\",\"password\":\"$AUTO_ONTOLOGY_ADMIN_PASSWORD\"}"
curl -s -w ' <- compile on\n' "${H[@]}" -X PUT http://localhost:$port/api/configurations/semantic-compilation -d '{"enabled":true}'
until docker logs $stack-ingestion-service 2>&1 | grep -q -E 'semantic: finished|semantic: .*failed'; do sleep 20; done
docker logs $stack-ingestion-service 2>&1 | grep -E 'semantic: finished|semantic: .*failed' | tail -1 | cut -c1-200
echo "length failures: $(docker logs $stack-ingestion-service 2>&1 | grep -c 'LengthFinishReasonError: Could not parse')"
curl -s -w ' <- compile off\n' "${H[@]}" -X PUT http://localhost:$port/api/configurations/semantic-compilation -d '{"enabled":false}'
echo "auto_ontology_$stack $(docker exec postgres psql -U postgres -d auto_ontology_$stack -Atc 'select count(*) from catalog_table' -c 'select count(*) from term' -c 'select count(*) from column_attribute' | tr '\n' ' ') restarts=$(docker inspect -f '{{.RestartCount}}' $stack-ingestion-service)"
docker compose -p $stack --env-file .env --env-file stacks/$stack.env stop 2>&1 | tail -1
