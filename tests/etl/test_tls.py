import ssl

import requests
from django.conf import settings
from requests.adapters import HTTPAdapter
from urllib3.util.ssl_ import create_urllib3_context

from apps.etl.adapters.mops import MopsClient, MopsSummaryClient
from apps.etl.ratelimit import RateLimit, RateLimiter
from apps.etl.tls import RSA_KEY_EXCHANGE, RsaFallbackAdapter, rsa_fallback_context

LIMIT = RateLimit(min_interval=6.0, max_retries=0, backoff_base=0.0, backoff_max=0.0, cooldown=0.0)


def tls12_names(context: ssl.SSLContext) -> list[str]:
    return [cipher["name"] for cipher in context.get_ciphers() if cipher["protocol"] == "TLSv1.2"]


def limiter() -> RateLimiter:
    return RateLimiter(LIMIT, sleep=lambda _: None)


def test_the_fallback_context_keeps_the_default_ciphers_first_and_adds_rsa_key_exchange() -> None:
    default = tls12_names(create_urllib3_context())
    names = tls12_names(rsa_fallback_context())
    assert not set(RSA_KEY_EXCHANGE) & set(default)
    assert names == [*default, *RSA_KEY_EXCHANGE]


def test_the_fallback_context_still_verifies_the_server_on_tls_12_or_later() -> None:
    context = rsa_fallback_context()
    assert context.verify_mode == ssl.CERT_REQUIRED
    assert context.check_hostname
    assert not context.hostname_checks_common_name
    assert context.minimum_version == ssl.TLSVersion.TLSv1_2


def test_the_fallback_context_is_otherwise_the_one_requests_would_build() -> None:
    context, usual = rsa_fallback_context(), create_urllib3_context()
    assert context.options == usual.options
    assert (
        context.cert_store_stats()
        == usual.cert_store_stats()
        == {"x509": 0, "crl": 0, "x509_ca": 0}
    )


def test_the_fallback_adapter_hands_its_context_to_every_pool() -> None:
    adapter = RsaFallbackAdapter()
    context = adapter.poolmanager.connection_pool_kw["ssl_context"]
    assert tls12_names(context)[-len(RSA_KEY_EXCHANGE) :] == list(RSA_KEY_EXCHANGE)
    proxied = adapter.proxy_manager_for("http://proxy.example:3128")
    assert proxied.connection_pool_kw["ssl_context"] is context


def test_only_the_summary_host_falls_back_to_rsa_key_exchange() -> None:
    session = requests.Session()
    summaries = MopsSummaryClient.build(limiter(), session)
    documents = MopsClient.build(limiter(), session)
    base = str(settings.MOPS_BASE_URL).rstrip("/")
    summary_adapter = summaries.session.get_adapter(f"{base}/mops/web/ajax_t163sb05")
    assert isinstance(summary_adapter, RsaFallbackAdapter)
    others = [
        f"{documents.base_url}/server-java/t57sb01",
        f"{str(settings.MOPS_API_BASE_URL).rstrip('/')}/mops/api/t05st10_ifrs",
        f"{base}.example/mops/web/ajax_t163sb05",
    ]
    for url in others:
        adapter = session.get_adapter(url)
        assert type(adapter) is HTTPAdapter, url


def test_a_summary_client_built_without_a_session_falls_back_too() -> None:
    client = MopsSummaryClient.build(limiter())
    adapter = client.session.get_adapter(f"{client.base_url}/mops/web/t163sb04")
    assert isinstance(adapter, RsaFallbackAdapter)
