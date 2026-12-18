# Bash 3.2+. Resolve a stable macOS signing identity and sign an .app bundle.
resolve_codesign_identity() {
    if [[ -n "${CODESIGN_IDENTITY:-}" ]]; then
        printf '%s\n' "$CODESIGN_IDENTITY"
        return 0
    fi
    if ! command -v security >/dev/null 2>&1; then
        printf '%s\n' "-"
        return 0
    fi

    local identities pattern match hash
    identities="$(/usr/bin/security find-identity -v -p codesigning 2>/dev/null || true)"
    if [[ $# -eq 0 ]]; then
        set -- "Developer ID Application:" "Apple Development:"
    fi
    for pattern in "$@"; do
        match="$(printf '%s\n' "$identities" | grep -F "$pattern" | head -n 1 || true)"
        if [[ -n "$match" ]]; then
            # Extract the 40-char SHA-1 fingerprint to avoid ambiguous CN matches.
            hash="$(printf '%s\n' "$match" | awk '{print $2}')"
            if [[ -n "$hash" ]]; then
                printf '%s\n' "$hash"
                return 0
            fi
        fi
    done

    printf '%s\n' "-"
}

describe_codesign_identity() {
    local identity=$1 label=""
    if [[ "$identity" == "-" ]]; then
        printf '%s\n' "-"
        return 0
    fi
    if command -v security >/dev/null 2>&1; then
        label="$(/usr/bin/security find-identity -v -p codesigning 2>/dev/null \
            | grep -F "$identity" | head -n 1 | sed -E 's/.*"([^"]+)".*/\1/' || true)"
    fi
    printf '%s\n' "${label:-$identity}"
}

sign_app_bundle() (
    set -euo pipefail
    local bundle=$1 identity=$2
    shift 2
    local deep=0 verify=0 identifier=""
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --deep) deep=1; shift ;;
            --verify) verify=1; shift ;;
            --identifier)
                [[ $# -ge 2 ]] || exit 2
                identifier=$2
                shift 2
                ;;
            *) echo "Unknown sign_app_bundle option: $1" >&2; exit 2 ;;
        esac
    done

    local -a args=(--force)
    if [[ "$deep" == 1 ]]; then args+=(--deep); fi
    if [[ -n "$identifier" ]]; then args+=(--identifier "$identifier"); fi
    args+=(--sign "$identity" "$bundle")
    /usr/bin/codesign "${args[@]}"
    if [[ "$verify" == 1 ]]; then
        /usr/bin/codesign --verify --deep --strict "$bundle"
    fi
)
