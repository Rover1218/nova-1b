from __future__ import annotations

import pytest

from llmdata.pii import scrub_pii

NOTHING = {"emails": 0, "ips": 0, "keys": 0}


def test_emails_are_replaced():
    text, counts = scrub_pii("contact: Jane <jane.doe@example.co.uk> or git@github.com")
    assert text == "contact: Jane <<EMAIL>> or <EMAIL>"
    assert counts == {"emails": 2, "ips": 0, "keys": 0}


@pytest.mark.parametrize("keep", ["@property", "lodash@4.17.21", "user@localhost", "x = a@b", "foo@bar.c"])
def test_things_that_are_not_emails_are_kept(keep):
    assert scrub_pii(keep) == (keep, NOTHING)


def test_public_ipv4_is_replaced_but_private_and_loopback_are_kept():
    text, counts = scrub_pii("server 8.8.8.8, db 10.0.0.5, local 127.0.0.1, lan 192.168.1.20, ping 1.1.1.1.")
    assert text == "server <IP>, db 10.0.0.5, local 127.0.0.1, lan 192.168.1.20, ping <IP>."
    assert counts == {"emails": 0, "ips": 2, "keys": 0}


@pytest.mark.parametrize("keep", ["999.1.1.1", "1.2.3", "v1.2.3.4.5", "0.0.0.0", "255.255.255.255"])
def test_things_that_are_not_public_addresses_are_kept(keep):
    assert scrub_pii(keep) == (keep, NOTHING)


@pytest.mark.parametrize("keep", [
    'AssemblyVersion("1.0.0.0")',
    'AssemblyFileVersion("3.2.1.7")',
    "<Version>2.1.0.0</Version>",
    "Version=4.0.0.4, Culture=neutral",
    "ver=3.9.1.2",
    "network 52.14.88.0",
])
def test_four_part_version_numbers_are_not_mistaken_for_addresses(keep):
    assert scrub_pii(keep) == (keep, NOTHING)


def test_addresses_next_to_ordinary_words_are_still_replaced():
    text, counts = scrub_pii("host = 52.14.88.10; server 8.8.8.8")
    assert text == "host = <IP>; server <IP>"
    assert counts["ips"] == 2


@pytest.mark.parametrize("keep", ["icon@2x.png", "logo@3x.svg", "x@c.js", "bg@1.5x.webp", "img@2x.rs", "y@d.tsx"])
def test_asset_file_names_are_not_mistaken_for_emails(keep):
    assert scrub_pii(keep) == (keep, NOTHING)


@pytest.mark.parametrize("email", [
    "jovan@kompanija.rs",    # Serbia: .rs is also a Rust file extension
    "juan@empresa.com.py",   # Paraguay
    "ana@firma.md",          # Moldova
    "bob@shop.sh",           # Saint Helena
    "dev@cdn.example.png",   # multi-label domains are never treated as asset names
])
def test_real_emails_on_country_domains_that_look_like_file_extensions_are_replaced(email):
    assert scrub_pii(email) == ("<EMAIL>", {"emails": 1, "ips": 0, "keys": 0})


@pytest.mark.parametrize("secret", [
    "AKIAIOSFODNN7EXAMPLE",
    "ghp_" + "a1B2" * 9,
    "github_pat_" + "a1B2_" * 12,
    "AIza" + "x" * 35,
    "hf_" + "AbC1" * 9,
    "KGAT_" + "0f1e2d3c" * 4,
    "xoxb-123456789012-abcdefghij",
    "sk-proj-" + "a1" * 20,
    "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA\n-----END RSA PRIVATE KEY-----",
])
def test_known_secret_key_formats_are_replaced(secret):
    text, counts = scrub_pii(f"token = '{secret}'\n")
    assert text == "token = '<KEY>'\n"
    assert counts == {"emails": 0, "ips": 0, "keys": 1}


@pytest.mark.parametrize("keep", ["sk-spinner-double-bounce-delay", "AKIA", "ghp_short", "hf_hub_download"])
def test_ordinary_identifiers_are_kept(keep):
    assert scrub_pii(keep) == (keep, NOTHING)


def test_text_without_personal_data_is_returned_unchanged():
    code = "def add(a, b):\n    return a + b\n"
    assert scrub_pii(code) == (code, NOTHING)
