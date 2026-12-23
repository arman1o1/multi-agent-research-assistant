"""Document parsing tools: web pages and PDFs."""

from __future__ import annotations

import ipaddress
import logging
import socket
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

from src.config import get_settings

logger = logging.getLogger(__name__)

_MAX_REDIRECTS = 5
_FETCH_TIMEOUT_SECONDS = 15.0

_BLOCKED_HOSTNAMES = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "0.0.0.0",
        "metadata.google.internal",
        "metadata.goog",
    }
)


def _is_disallowed_ip(ip_str: str) -> bool:
    """Return True if an IP address is non-public (private, loopback, CGNAT, etc.)."""
    addr = ipaddress.ip_address(ip_str)
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    return (
        not addr.is_global
        or addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    )


def _resolve_public_target(url: str) -> tuple[str, str, int] | str:
    """Validate URL and resolve a pinned public IP address.

    Returns:
        ``(resolved_ip, hostname, port)`` if safe and resolvable, else an error message string.
    """
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https"):
        return f"Error: Disallowed URL scheme '{parsed.scheme}'. Only http and https are allowed."

    hostname = (parsed.hostname or "").strip().lower().rstrip(".")
    if not hostname:
        return "Error: URL must include a valid hostname."
    if "%" in hostname:
        return f"Error: Access denied. Scoped host '{hostname}' is not allowed."

    if (
        hostname in _BLOCKED_HOSTNAMES
        or hostname.endswith(".localhost")
        or hostname.endswith(".local")
        or hostname.endswith(".internal")
    ):
        return f"Error: Access denied. Host '{hostname}' is not a public web address."

    try:
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
    except ValueError:
        return f"Error: Invalid port in URL '{url}'."

    # Check literal IP addresses directly
    try:
        if _is_disallowed_ip(hostname):
            return f"Error: Access denied. IP address '{hostname}' is not public."
        return (hostname, hostname, port)
    except ValueError:
        pass

    # Resolve DNS once and verify every resolved address is public (fail closed)
    try:
        addr_infos = socket.getaddrinfo(hostname, port, proto=socket.IPPROTO_TCP)
    except OSError as exc:
        return f"Error: Could not resolve host '{hostname}': {exc}"

    if not addr_infos:
        return f"Error: Could not resolve host '{hostname}'."

    first_ip: str | None = None
    for info in addr_infos:
        resolved_ip = str(info[4][0])
        if "%" in resolved_ip:
            return (
                f"Error: Access denied. Host '{hostname}' resolved to "
                f"scoped address '{resolved_ip}'."
            )
        try:
            if _is_disallowed_ip(resolved_ip):
                return (
                    f"Error: Access denied. Host '{hostname}' resolved to "
                    f"non-public address '{resolved_ip}'."
                )
        except ValueError:
            return (
                f"Error: Access denied. Host '{hostname}' resolved to "
                f"unparseable address '{resolved_ip}'."
            )
        if first_ip is None:
            first_ip = resolved_ip

    assert first_ip is not None
    return (first_ip, hostname, port)


def validate_public_url(url: str) -> str | None:
    """Validate that a URL is a safe public HTTP(S) target (SSRF protection).

    Returns:
        An error message string if disallowed or unresolvable, or ``None`` if allowed.
    """
    result = _resolve_public_target(url)
    return result if isinstance(result, str) else None


def _build_pinned_url(original_url: str, pinned_ip: str, port: int) -> tuple[str, str]:
    """Build an IP-pinned URL and Host header value for TOCTOU-safe fetching."""
    parsed = urlparse(original_url)
    default_port = 443 if parsed.scheme == "https" else 80
    ip_literal = f"[{pinned_ip}]" if ":" in pinned_ip else pinned_ip
    host_header = parsed.hostname or ""
    if port != default_port:
        pinned_netloc = f"{ip_literal}:{port}"
        host_header = f"{host_header}:{port}"
    else:
        pinned_netloc = ip_literal
    path = parsed.path or "/"
    query = f"?{parsed.query}" if parsed.query else ""
    return f"{parsed.scheme}://{pinned_netloc}{path}{query}", host_header


def _fetch_public_html(url: str) -> tuple[str | None, str | None]:
    """Fetch HTML while validating every redirect hop and pinning resolved IPs.

    Returns:
        ``(html, error_message)`` – exactly one is non-None on completion.
    """
    import httpx

    current_url = url.strip()
    with httpx.Client(
        follow_redirects=False,
        timeout=_FETCH_TIMEOUT_SECONDS,
        headers={"User-Agent": "MultiAgentResearchAssistant/0.2"},
    ) as client:
        for _ in range(_MAX_REDIRECTS + 1):
            resolved = _resolve_public_target(current_url)
            if isinstance(resolved, str):
                return None, resolved
            pinned_ip, hostname, port = resolved
            pinned_url, host_header = _build_pinned_url(current_url, pinned_ip, port)

            parsed = urlparse(current_url)
            extensions: dict[str, Any] = {}
            if parsed.scheme == "https":
                extensions["sni_hostname"] = hostname

            response = client.get(
                pinned_url,
                headers={"Host": host_header},
                extensions=extensions,
            )

            if response.is_redirect and "location" in response.headers:
                current_url = urljoin(current_url, response.headers["location"])
                continue

            if response.status_code >= 400:
                return None, f"Error: HTTP {response.status_code} fetching URL: {current_url}"

            return response.text, None

    return None, f"Error: Too many redirects while fetching URL: {url}"


def read_webpage(url: str) -> str:
    """Extract clean text content from a web page.

    Args:
        url: The URL of the web page to read.

    Returns:
        Extracted text content from the page, truncated to the configured limit.
    """
    validation_error = validate_public_url(url)
    if validation_error is not None:
        logger.warning("Blocked URL in read_webpage: %s (%s)", url, validation_error)
        return validation_error

    try:
        import trafilatura

        downloaded, fetch_error = _fetch_public_html(url)
        if fetch_error is not None:
            if fetch_error.startswith("Error: Access denied") or fetch_error.startswith(
                "Error: Disallowed"
            ):
                logger.warning("Blocked redirect in read_webpage: %s (%s)", url, fetch_error)
            return fetch_error
        if downloaded is None:
            return f"Error: Could not fetch URL: {url}"

        text = trafilatura.extract(
            downloaded,
            include_links=True,
            include_tables=True,
            favor_recall=True,
        )

        if not text:
            return f"Error: Could not extract text from: {url}"

        max_chars = get_settings().max_content_chars
        if len(text) > max_chars:
            text = text[:max_chars] + f"\n\n[... truncated at {max_chars} characters]"

        return text

    except Exception as e:
        logger.error("Failed to read webpage %s: %s", url, e)
        return f"Error reading webpage: {e}"


def _resolve_workspace_root() -> Path:
    """Return the configured workspace root, defaulting to the current working directory."""
    configured = get_settings().workspace_dir.strip()
    if configured:
        return Path(configured).resolve()
    return Path.cwd().resolve()


def read_pdf(file_path: str) -> str:
    """Extract text content from a PDF file within the project workspace.

    Args:
        file_path: Path to the PDF file on disk.

    Returns:
        Extracted text content from the PDF, truncated to the configured limit.
    """
    try:
        workspace_dir = _resolve_workspace_root()
        resolved_path = Path(file_path).resolve()
        try:
            resolved_path.relative_to(workspace_dir)
        except ValueError:
            return "Error: Access denied. File path must be within the project workspace."

        if resolved_path.suffix.lower() != ".pdf":
            return f"Error: File must be a PDF (.pdf): {file_path}"

        if not resolved_path.is_file():
            return f"Error: PDF file not found: {file_path}"

        import pymupdf

        doc: Any = pymupdf.open(str(resolved_path))
        pages: list[str] = []
        try:
            for page_num, page in enumerate(doc):
                text = page.get_text()
                if text.strip():
                    pages.append(f"--- Page {page_num + 1} ---\n{text}")
        finally:
            doc.close()

        if not pages:
            return f"Error: No text content found in PDF: {file_path}"

        full_text = "\n\n".join(pages)
        max_chars = get_settings().max_content_chars
        if len(full_text) > max_chars:
            full_text = full_text[:max_chars] + f"\n\n[... truncated at {max_chars} characters]"

        return full_text

    except Exception as e:
        logger.error("Failed to read PDF %s: %s", file_path, e)
        return f"Error reading PDF: {e}"
