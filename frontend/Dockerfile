# Lightweight nginx image for the static frontend.
FROM nginx:1.27-alpine

RUN rm -f /etc/nginx/conf.d/default.conf

COPY nginx.conf.template /etc/nginx/templates/nginx.conf.template
COPY entrypoint.sh /docker-entrypoint-custom.sh
COPY index.html style.css app.js favicon.svg /usr/share/nginx/html/

RUN chmod +x /docker-entrypoint-custom.sh

ENV API_UPSTREAM=api:8000 \
    API_URL=/api \
    CLIENT_MAX_BODY_SIZE=64m

EXPOSE 80

ENTRYPOINT ["/docker-entrypoint-custom.sh"]
CMD ["nginx", "-g", "daemon off;"]
