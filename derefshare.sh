#!/bin/bash
#SBATCH -J derefshare
#SBATCH -p general
#SBATCH -t 06:00:00
#SBATCH -c 2
#SBATCH --mem=4g
#SBATCH -o /work/users/d/y/dyy12/XuLab/derefshare_%j.log
# Replace symlinks in sc_TF_share with verified real copies (targets untouched).
set -uo pipefail
SHARE=/work/users/d/y/dyy12/XuLab/sc_TF_share
MAN=/work/users/d/y/dyy12/XuLab/sc_TF_share_symlink_manifest.tsv
cd "$SHARE" || exit 1
[ -f "$MAN" ] || printf "link\ttarget_raw\ttarget_resolved\ttype\tnfiles\tbytes\tmd5_ok\tstatus\tdate\n" > "$MAN"

manifest_of() {  # md5 + size listing of all files under $1 (file or dir), relative paths
  if [ -d "$1" ]; then
    (cd -P "$1" && find -L . -type f -print0 | sort -z | xargs -0 -r md5sum)
  else
    md5sum < "$1" | sed 's/ .*//'
  fi
}
count_bytes() { find -L "$1" -type f -printf '%s\n' | awk '{n++; s+=$1} END{printf "%d\t%d\n", n, s}'; }

nok=0; nfail=0
while IFS= read -r -d '' S; do
  raw=$(readlink "$S"); T=$(readlink -f "$S")
  d=$(dirname "$S"); b=$(basename "$S"); tmp="$d/.$b.tmpcopy"
  case "$tmp" in *.tmpcopy) ;; *) echo "bad tmp $tmp"; exit 1;; esac
  [ -e "$tmp" ] && rm -rf -- "$tmp"
  if [ -d "$T" ]; then typ=dir; rsync -aL -- "$T/" "$tmp/"; rc=$?
  elif [ -f "$T" ]; then typ=file; rsync -aL -- "$T" "$tmp"; rc=$?
  else echo "MISSING target $S -> $T"; nfail=$((nfail+1)); continue; fi
  chmod -R u+rwX,go+rX,go-w -- "$tmp"
  src_cb=$(count_bytes "$T"); dst_cb=$(count_bytes "$tmp")
  if [ $rc -eq 0 ] && [ "$src_cb" = "$dst_cb" ] && [ "$(manifest_of "$T")" = "$(manifest_of "$tmp")" ]; then
    printf "%s\t%s\t%s\t%s\t%s\tyes\treplaced\t%s\n" "$S" "$raw" "$T" "$typ" "$src_cb" "$(date -Is)" >> "$MAN"
    rm -- "$S" && mv -- "$tmp" "$S" && nok=$((nok+1))
    echo "OK $S ($typ $src_cb)"
  else
    echo "FAIL $S rc=$rc src=[$src_cb] dst=[$dst_cb]"
    printf "%s\t%s\t%s\t%s\t%s\tno\tFAILED_kept_link\t%s\n" "$S" "$raw" "$T" "$typ" "$src_cb" "$(date -Is)" >> "$MAN"
    rm -rf -- "$tmp"; nfail=$((nfail+1))
  fi
done < <(find . -type l -print0 | sort -z)

echo "replaced=$nok failed=$nfail"
echo "remaining links: $(find . -type l | wc -l)"
echo "leftover tmp: $(find . -name '.*.tmpcopy' | wc -l)"
du -sh "$SHARE"
