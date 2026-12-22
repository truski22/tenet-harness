#!/usr/bin/env bash
# Start or stop a throwaway PostgreSQL server for the test suite.
#
#   eval "$(scripts/test-postgres.sh start)"   # exports TENET_TEST_POSTGRES_URL (and TENET_TEST_POSTGRES_DIR)
#   scripts/test-postgres.sh stop
#
# Uses the local PostgreSQL binaries when they are installed (a private cluster in a temporary directory,
# never the system one), else Docker. CI sets TENET_TEST_POSTGRES_URL to its service container instead.
set -euo pipefail

bindir() {
  if command -v pg_config > /dev/null && [ -x "$(pg_config --bindir)/initdb" ]; then
    pg_config --bindir
    return
  fi
  find /usr/lib/postgresql -maxdepth 3 -name initdb -path '*/bin/*' 2> /dev/null | sort -V | tail -1 | xargs -r dirname
}

free_port() { python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])'; }

start() {
  local bin port dir as=()
  bin="$(bindir)"
  port="$(free_port)"
  if [ -n "$bin" ]; then
    dir="$(mktemp -d)"
    if [ "$(id -u)" = 0 ]; then  # PostgreSQL refuses to run as root
      chown postgres "$dir"
      as=(runuser -u postgres --)
    fi
    "${as[@]}" "$bin/initdb" -D "$dir/data" -U tenet -A trust -E UTF8 --locale=C.UTF-8 --no-sync > "$dir/initdb.log"
    "${as[@]}" "$bin/pg_ctl" -D "$dir/data" -l "$dir/server.log" -w \
      -o "-p $port -k $dir -c listen_addresses=127.0.0.1 -c fsync=off" start > /dev/null
    echo "export TENET_TEST_POSTGRES_DIR='$dir'"
  elif command -v docker > /dev/null && docker info > /dev/null 2>&1; then
    dir="docker:$(docker run -d --rm -e POSTGRES_USER=tenet -e POSTGRES_HOST_AUTH_METHOD=trust \
      -p "127.0.0.1:$port:5432" postgres:16-alpine)"
    for _ in $(seq 60); do
      docker exec "${dir#docker:}" pg_isready -U tenet > /dev/null 2>&1 && break
      sleep 1
    done
    echo "export TENET_TEST_POSTGRES_DIR='$dir'"
  else
    echo "No PostgreSQL binaries or Docker found. Install PostgreSQL, or set TENET_TEST_POSTGRES_URL." >&2
    exit 1
  fi
  echo "export TENET_TEST_POSTGRES_URL='postgresql://tenet@127.0.0.1:$port/postgres'"
}

stop() {
  local dir="${TENET_TEST_POSTGRES_DIR:-}" as=()
  [ -n "$dir" ] || return 0
  if [[ "$dir" == docker:* ]]; then
    docker stop "${dir#docker:}" > /dev/null
    return
  fi
  [ "$(id -u)" = 0 ] && as=(runuser -u postgres --)
  "${as[@]}" "$(bindir)/pg_ctl" -D "$dir/data" -m immediate stop > /dev/null || true
  rm -rf "$dir"
}

"${1:?usage: test-postgres.sh start|stop}"
