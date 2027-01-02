"""HTTPS beside the ordinary address, for the other computers on the network.

Browsers give the microphone only to `localhost` or an https page, so when the game is open to the network it also
listens with a certificate it makes for itself on first start (kept in data/tls/). Each browser warns once about it.
"""
from __future__ import annotations

import asyncio
import contextlib
import datetime
import ipaddress
import logging
import os
import socket
from pathlib import Path

logger = logging.getLogger(__name__)

LOOPBACK = {"127.0.0.1", "localhost", "::1"}
_VALID_DAYS = 825  # the longest some browsers accept


def wanted(cfg) -> bool:
    return bool(cfg.https_port) and cfg.host not in LOOPBACK and not cfg.debug


PAGES = {"/", "/spectate", "/importer"}

# Sent instead of the page to another computer on plain http. Done in the browser, not with a redirect header, because
# the http page's stored player id has to go along (after "#", never sent to a server) or the player loses their
# character on the new address. Only the port comes from the server.
_HOP = """<!doctype html><meta charset="utf-8"><title>Amelia Project</title>
<p>Moving to the secure address. Your browser may warn you once about the game's own certificate: choose
<b>Advanced</b>, then continue.</p>
<p><a id="go">Continue</a></p>
<script>
var id = localStorage.getItem("dnd_client_id");
var to = "https://" + location.hostname + ":%d" + location.pathname + location.search +
         (id ? "#client=" + encodeURIComponent(id) : "");
document.getElementById("go").href = to;
location.replace(to);
</script>
"""


def hop_page(request) -> str | None:
    """The page that moves this visitor to https, or None to serve them as asked. Only browser pages move, and only
    for other computers: localhost already counts as secure, and the API stays reachable for scripts."""
    port = getattr(request.app.state, "https_port", None)
    client = request.client.host if request.client else ""
    if (not port or request.url.scheme != "http" or request.method != "GET" or request.url.path not in PAGES
            or client.startswith("127.") or client.removeprefix("::ffff:").startswith("127.") or client == "::1"):
        return None
    return _HOP % int(port)


def _own_addresses() -> list[str]:
    found = {"127.0.0.1"}
    with contextlib.suppress(OSError):
        found.update(socket.gethostbyname_ex(socket.gethostname())[2])
    with contextlib.suppress(OSError), socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.connect(("192.0.2.1", 1))  # a documentation address; sends nothing, only picks which of ours would be used
        found.add(s.getsockname()[0])
    return sorted(found)


def ensure_certificate(folder: str | Path) -> tuple[str, str]:
    """(certificate, key) paths. Made once and reused, so a browser that has accepted it is not asked again."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    folder = Path(folder)
    cert_path, key_path = folder / "cert.pem", folder / "key.pem"
    now = datetime.datetime.now(datetime.timezone.utc)
    if cert_path.is_file() and key_path.is_file():
        old = x509.load_pem_x509_certificate(cert_path.read_bytes())
        if old.not_valid_after_utc > now + datetime.timedelta(days=7):
            return str(cert_path), str(key_path)

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Amelia Project (this computer)")])
    names = [x509.DNSName("localhost"), x509.DNSName(socket.gethostname() or "localhost")]
    names += [x509.IPAddress(ipaddress.ip_address(a)) for a in _own_addresses()]
    cert = (x509.CertificateBuilder()
            .subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(days=1))
            .not_valid_after(now + datetime.timedelta(days=_VALID_DAYS))
            .add_extension(x509.SubjectAlternativeName(names), critical=False)
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
            .sign(key, hashes.SHA256()))

    folder.mkdir(parents=True, exist_ok=True)
    key_path.unlink(missing_ok=True)
    with os.fdopen(os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
        f.write(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                  serialization.NoEncryption()))
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    return str(cert_path), str(key_path)


def _port_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET, socket.SOCK_STREAM) as s:
        if os.name != "nt":
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
        except OSError:
            return False
    return True


def serve(app, cfg, folder: str | Path = "data/tls") -> bool:
    """Run the game on both addresses. False, having run nothing, when https cannot be offered."""
    import uvicorn

    if not _port_free(cfg.host, cfg.https_port):
        logger.warning("Port %s is in use, so there is no https address this time.", cfg.https_port)
        return False
    try:
        cert, key = ensure_certificate(folder)
    except Exception:
        logger.warning("Could not make a certificate, so there is no https address.", exc_info=True)
        return False

    plain = uvicorn.Server(uvicorn.Config(app, host=cfg.host, port=cfg.port, log_level="info"))
    # lifespan off: the plain server has already started the app, and starting it twice would load everything twice.
    secure = uvicorn.Server(uvicorn.Config(app, host=cfg.host, port=cfg.https_port, ssl_certfile=cert,
                                           ssl_keyfile=key, lifespan="off", log_level="info"))
    secure.capture_signals = contextlib.nullcontext  # Ctrl+C belongs to the plain server, which then stops this one

    async def _both():
        first = asyncio.create_task(plain.serve())
        while not plain.started and not first.done():
            await asyncio.sleep(0.05)
        if first.done():
            return await first
        app.state.https_port = cfg.https_port
        second = asyncio.create_task(secure.serve())
        try:
            await first
        finally:
            secure.should_exit = True
            await second

    asyncio.run(_both())
    return True
