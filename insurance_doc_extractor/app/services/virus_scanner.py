"""
app/services/virus_scanner.py
──────────────────────────────
Layer 2: Basic file safety check.

Production note:
  In a real deployment replace `_simulated_scan()` with a call to:
    • ClamAV (open-source, self-hosted)  – via `clamd` Python client
    • VirusTotal API                      – hash-based lookup
    • AWS GuardDuty / GCP Security Center – cloud-native options
    • Any ICAP-compliant AV gateway

The interface contract (bytes → bool) stays the same — swap the
implementation without changing any other layer.
"""

import hashlib
from app.core.exceptions import InfectedFileError
from app.core.logging import get_logger

logger = get_logger(__name__)

# ── Known-bad file hashes (demo blocklist) ─────────────────────────────────
# In production this list would be fetched from a threat-intelligence feed.
_KNOWN_MALICIOUS_SHA256: set[str] = {
    # Example placeholder hashes — these match nothing real
    "0000000000000000000000000000000000000000000000000000000000000000",
}


def _simulated_scan(file_bytes: bytes) -> tuple[bool, str]:
    """
    Simulated AV scan.

    Rules (demo):
      • Hash blocklist check (fast, no false positives on real docs)
      • EICAR test string detection (standard AV test pattern)
      • Suspicious macro header detection in Office files

    Returns:
        (is_infected: bool, reason: str)
    """
    # 1. SHA-256 blocklist
    sha = hashlib.sha256(file_bytes).hexdigest()
    if sha in _KNOWN_MALICIOUS_SHA256:
        return True, f"Blocklisted file hash: {sha[:16]}..."

    # 2. EICAR test string (standard AV test — safe to scan for)
    eicar_signature = b"X5O!P%@AP[4\\PZX54(P^)7CC)7}$EICAR"
    if eicar_signature in file_bytes:
        return True, "EICAR test pattern detected"

    # 3. Suspicious Office macro headers (basic heuristic)
    # Real macros in .xlsm / .docm would contain 'vbaProject.bin'
    if b"vbaProject.bin" in file_bytes:
        return True, "Possible macro-enabled Office file detected"

    return False, ""


async def scan_file(file_bytes: bytes) -> None:
    """
    Run the virus/malware scan on the file bytes.

    Raises:
        InfectedFileError — if the scan flags the file as malicious.

    Side-effects:
        Logs outcome (without logging file content).
    """
    # NOTE: We deliberately do NOT log file_bytes or its content here.
    size_kb = len(file_bytes) // 1024
    logger.info("Starting virus scan on file (%d KB)", size_kb)

    is_infected, reason = _simulated_scan(file_bytes)

    if is_infected:
        # Log reason (safe — no document content), but not the bytes.
        logger.warning("Virus scan flagged file: reason='%s'", reason)
        raise InfectedFileError(f"Scan result: {reason}")

    logger.info("Virus scan passed (%d KB)", size_kb)
