"""TLS for hosts that, at times, accept only RSA key exchange."""

import ssl
from typing import Any

from requests.adapters import DEFAULT_POOLBLOCK, HTTPAdapter

RSA_KEY_EXCHANGE = ("AES256-GCM-SHA384", "AES128-GCM-SHA256")


def rsa_fallback_context() -> ssl.SSLContext:
    """The default verifying context, with TLS 1.2 RSA key exchange offered after its own."""
    context = ssl.create_default_context()
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    default = [c["name"] for c in context.get_ciphers() if c["protocol"] == "TLSv1.2"]
    context.set_ciphers(":".join(["@SECLEVEL=2", *default, *RSA_KEY_EXCHANGE]))
    return context


class RsaFallbackAdapter(HTTPAdapter):
    """Every pool, direct or through a proxy, handshakes with the fallback context."""

    def init_poolmanager(
        self, connections: int, maxsize: int, block: bool = DEFAULT_POOLBLOCK, **pool_kwargs: Any
    ) -> None:
        self._context = rsa_fallback_context()
        super().init_poolmanager(
            connections, maxsize, block=block, ssl_context=self._context, **pool_kwargs
        )

    def proxy_manager_for(self, proxy: str, **proxy_kwargs: Any) -> Any:
        return super().proxy_manager_for(proxy, ssl_context=self._context, **proxy_kwargs)
