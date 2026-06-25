FROM ubuntu:22.04

CMD ["sh", "-c", "set -x; date; echo '--- files ---'; find /data -maxdepth 4 -type f -printf '%s %TY-%Tm-%TdT%TH:%TM %p\\n' | sort -n; latest=$(find /data/runs -mindepth 1 -maxdepth 1 -type d -printf '%T@ %p\\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2-); echo \"--- latest=${latest} ---\"; test -n \"$latest\" && ls -la \"$latest\"; echo '--- results tail ---'; test -n \"$latest\" && tail -20 \"$latest/results.csv\" 2>&1 || true; echo '--- boot.txt ---'; cat /data/logs/boot.txt 2>&1 || true"]
