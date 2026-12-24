#!/usr/bin/env bash
# Deploy reAlity|check on the deploy host from this checkout.
#   1. build the API image tagged with the current commit
#   2. build the frontend and copy it to $RC_SITE_DIR (default /srv/reality-check/site, read by caddy.service)
#   3. point $RC_SERVICE_DIR (default ~/services/reality-check) at the new image and restart the container
# Usage: deploy/deploy.sh   (needs sudo for /srv; runs builds under nice)
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
svc=${RC_SERVICE_DIR:-$HOME/services/reality-check}
site=${RC_SITE_DIR:-/srv/reality-check/site}
# Everything below runs as root on "$site", so refuse "/", "/srv" and the like.
case "$site" in
  /?*/?*) ;;
  *) echo "RC_SITE_DIR must be an absolute path at least two levels deep: $site" >&2; exit 1 ;;
esac
sha=$(git -C "$repo" rev-parse --short HEAD)

nice -n 10 docker build -q -t "reality-check-api:$sha" "$repo/api"
(cd "$repo/web" && nice -n 10 npm ci --no-audit --no-fund && nice -n 10 npm run build)

sudo mkdir -p "$site"
sudo rsync -a --delete "$repo/web/dist/" "$site/"
# Recursive changes stay inside the site dir: its parent is whatever
# RC_SITE_DIR points into (with RC_SITE_DIR=$HOME/site, the home directory).
# The parent only needs to be traversable by caddy.
sudo chown -R root:root "$site"
sudo chmod -R a+rX "$site"
sudo chmod a+x "$(dirname "$site")"

mkdir -p "$svc"
if ! cmp -s "$repo/deploy/compose.yaml" "$svc/compose.yaml"; then
  [ -f "$svc/compose.yaml" ] && cp "$svc/compose.yaml" "$svc/compose.yaml.bak"
  cp "$repo/deploy/compose.yaml" "$svc/compose.yaml"
fi
echo "RC_IMAGE_TAG=$sha" > "$svc/.env"
(cd "$svc" && docker compose up -d)

for _ in $(seq 1 12); do
  if curl -fsS http://127.0.0.1:8087/api/health >/dev/null 2>&1; then
    echo "deployed reality-check-api:$sha"; exit 0
  fi
  sleep 5
done
echo "API did not become healthy" >&2; exit 1
