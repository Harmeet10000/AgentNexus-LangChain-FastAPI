# Build context is apps/console so the API image and console release stay independent.
FROM oven/bun:1.4.4-alpine AS builder

WORKDIR /console
COPY package.json bun.lock ./
RUN bun install --frozen-lockfile

COPY . .
RUN bun run build

FROM nginxinc/nginx-unprivileged:1.29-alpine

COPY deploy/nginx-console.conf /etc/nginx/conf.d/default.conf
COPY --from=builder /console/dist/ /usr/share/nginx/html/console/

EXPOSE 8080
