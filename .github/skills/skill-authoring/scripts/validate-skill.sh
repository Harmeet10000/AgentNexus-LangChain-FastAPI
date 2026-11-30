#!/usr/bin/env bash

if [ "$#" -ne 1 ]; then
  printf 'usage: %s <skill-directory>\n' "$(basename "$0")" >&2
  exit 2
fi

skill_dir=$1
skill_file="$skill_dir/SKILL.md"
errors=0

report() {
  printf 'FAIL: %s\n' "$1" >&2
  errors=$((errors + 1))
}

if [ ! -d "$skill_dir" ]; then
  report "directory not found: $skill_dir"
  exit 2
fi

if [ ! -f "$skill_file" ]; then
  report "missing SKILL.md in $skill_dir"
  exit 2
fi

if [ "$(sed -n '1p' "$skill_file")" != "---" ]; then
  report "SKILL.md must begin with ---"
fi

if [ -z "$(awk 'NR>1 && /^---[[:space:]]*$/ { print NR; exit }' "$skill_file")" ]; then
  report "frontmatter has no closing ---"
fi

name=$(awk '
  NR==1 && $0=="---" { fm=1; next }
  fm && /^---/ { exit }
  fm && /^name:/ { sub(/^name:[[:space:]]*/, ""); print; exit }
' "$skill_file")

if [ -z "$name" ]; then
  report "missing name in frontmatter"
else
  if [ "$name" != "$(basename "$skill_dir")" ]; then
    report "name '$name' must match directory '$(basename "$skill_dir")'"
  fi
  if ! printf '%s' "$name" | grep -Eq '^[a-z0-9]+(-[a-z0-9]+)*$'; then
    report "name must be lowercase alphanumeric with single hyphens"
  fi
  if [ "${#name}" -gt 64 ]; then
    report "name exceeds 64 characters"
  fi
fi

description=$(awk '
  NR==1 && $0=="---" { fm=1; next }
  fm && /^---/ { exit }
  fm && /^description:/ {
    sub(/^description:[[:space:]]*/, "")
    if ($0 == "|" || $0 == ">" || $0 == "|-" || $0 == ">-") { block=1; next }
    print
    exit
  }
  fm && block && /^[A-Za-z_-]+:/ { exit }
  fm && block { print }
' "$skill_file" | tr '\n' ' ' | sed 's/[[:space:]]*$//')

if [ -z "$description" ]; then
  report "missing or empty description in frontmatter"
elif [ "${#description}" -gt 1024 ]; then
  report "description exceeds 1024 characters"
fi

lines=$(wc -l < "$skill_file" | tr -d ' ')
if [ "$lines" -gt 500 ]; then
  report "SKILL.md has $lines lines (maximum 500)"
fi

while IFS= read -r link; do
  case "$link" in
    http://*|https://*|\#*) continue ;;
  esac
  if [ ! -e "$skill_dir/${link%%#*}" ]; then
    report "broken link: $link"
  fi
done < <(grep -oE '\]\([^)]+\)' "$skill_file" | sed 's/^](//; s/)$//')

if [ "$errors" -eq 0 ]; then
  printf 'OK: %s\n' "$skill_dir"
  exit 0
fi

printf '%d problem(s) found\n' "$errors" >&2
exit 1
