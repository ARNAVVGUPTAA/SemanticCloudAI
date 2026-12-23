#!/bin/sh
set -eu
cd "$(dirname "$0")"
umask 077
if [ ! -s .whatsapp/token ]; then
  echo "Start the updated server with .venv/bin/python server.py in another terminal first." >&2
  exit 1
fi
if [ ! -s .whatsapp/allowed ] || [ "${1:-}" = "--configure" ]; then
  printf 'Enter your own number and any approved friends (country codes, digits only, space-separated): '
  read -r numbers
  printf '%s\n' "$numbers" | grep -Eq '^[1-9][0-9]{6,14}( +[1-9][0-9]{6,14})*$' || {
    echo 'Invalid numbers. No changes made.' >&2
    exit 1
  }
  printf '%s\n' "$numbers" >.whatsapp/allowed
fi
if [ ! -e .whatsapp/meta.env ]; then
  grep -v "^META_VERIFY_TOKEN=" meta.env.example > .whatsapp/meta.env
  node -e 'console.log("META_VERIFY_TOKEN="+require("node:crypto").randomBytes(32).toString("hex"))' >> .whatsapp/meta.env
fi
exec node --env-file=.whatsapp/meta.env bot.js
