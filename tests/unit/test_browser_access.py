from app.core.browser_access import approve, approval_path, credential_stamp, private_listener, redeem


def test_approval_is_single_use_bound_to_request_and_credential(tmp_path):
    key = "synthetic-server-credential"
    code, other = "a" * 32, "b" * 32
    assert not redeem(tmp_path, key, code, now=1000)
    approve(tmp_path, key, code, now=1000)
    assert not redeem(tmp_path, key, other, now=1001)
    approval_path(tmp_path, other).write_bytes(approval_path(tmp_path, code).read_bytes())
    assert not redeem(tmp_path, key, other, now=1001)
    assert not redeem(tmp_path, "rotated-key", code, now=1001)
    assert key.encode() not in approval_path(tmp_path, code).read_bytes()
    assert credential_stamp(key) != credential_stamp("rotated-key")
    assert redeem(tmp_path, key, code, now=1001)
    assert not redeem(tmp_path, key, code, now=1001)


def test_expired_and_malformed_approval_fail_closed(tmp_path):
    code = "b" * 32
    approve(tmp_path, "key", code, now=1000)
    assert not redeem(tmp_path, "key", code, now=1120)
    approval_path(tmp_path, code).write_text("1120.forged", encoding="ascii")
    assert not redeem(tmp_path, "key", code, now=1001)


def test_listener_requires_explicit_loopback_and_web_protections():
    assert private_listener("127.0.0.1", True, True)
    assert not private_listener(None, True, True)
    assert not private_listener("0.0.0.0", True, True)
    assert not private_listener("127.0.0.1", False, True)
    assert not private_listener("127.0.0.1", True, False)
