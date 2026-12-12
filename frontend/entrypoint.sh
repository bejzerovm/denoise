#!/bin/sh
# Render nginx config + inject API_URL into the page from environment,
# then hand over to the official nginx entrypoint.
set -e

API_UPSTREAM="${API_UPSTREAM:-api:8000}"   # compose service name : port
API_URL="${API_URL:-/api}"                 # what the browser JS will call
CLIENT_MAX_BODY_SIZE="${CLIENT_MAX_BODY_SIZE:-64m}"  # batch uploads: N files * 10MB

sed -e "s|__API_UPSTREAM__|${API_UPSTREAM}|g" \
    -e "s|__CLIENT_MAX_BODY_SIZE__|${CLIENT_MAX_BODY_SIZE}|g" \
    /etc/nginx/templates/nginx.conf.template > /etc/nginx/conf.d/default.conf

# Expose API_URL to app.js without hardcoding localhost
echo "window.API_URL = '${API_URL}';" > /usr/share/nginx/html/config.js

exec "$@"
