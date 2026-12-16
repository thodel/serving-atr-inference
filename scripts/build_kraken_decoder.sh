#!/usr/bin/env bash
# Build the language-model decoder of the kraken engine (#309).
#
# Needs g++ only; touches no venv, so it is safe next to a running service. The
# service picks the new library up when it is restarted.
#
# Usage: bash scripts/build_kraken_decoder.sh
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../engines/kraken_svc/lm" && pwd)"
if command -v sha256sum >/dev/null; then SUM=(sha256sum); else SUM=(shasum -a 256); fi
HASH="$("${SUM[@]}" "${DIR}/ctc_lm.cpp" | cut -c1-16)"

# No -ffast-math and no -march=native: the same source reads the same text on every box.
"${CXX:-g++}" -std=c++17 -O3 -fPIC -shared -Wall -Wextra -Werror \
  "-DATR_SOURCE_HASH=\"${HASH}\"" -o "${DIR}/libctc_lm.so.new" "${DIR}/ctc_lm.cpp"
# Replaced by rename: a running process keeps the file it has mapped.
mv "${DIR}/libctc_lm.so.new" "${DIR}/libctc_lm.so"
echo "built ${DIR}/libctc_lm.so from source ${HASH}"
