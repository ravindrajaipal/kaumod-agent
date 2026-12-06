import unittest

from apex_core.ui.server import (
    HOST, PORT, _resolve_bind_host, _resolve_port, ApexHTTPHandler
)

class UIHardeningTests(unittest.TestCase):
    def test_loopback_default_and_rejected_remote_hosts(self):
        self.assertEqual(HOST, "127.0.0.1")
        self.assertEqual(_resolve_bind_host("localhost"), "127.0.0.1")
        for host in ("0.0.0.0", "::1", "192.168.1.4", "example.com", ""):
            with self.subTest(host=host), self.assertRaises(ValueError):
                _resolve_bind_host(host)

    def test_port_validation(self):
        self.assertTrue(1 <= PORT <= 65535)
        for value in ("0", "65536", "x", ""):
            with self.subTest(value=value), self.assertRaises(ValueError):
                _resolve_port(value)

    def test_same_origin_and_originless_cli(self):
        handler = ApexHTTPHandler.__new__(ApexHTTPHandler)
        handler.headers = {"Host": "127.0.0.1:8080", "Origin": "http://127.0.0.1:8080"}
        self.assertTrue(handler._is_same_origin())
        handler.headers = {"Host": "localhost:8080"}
        self.assertTrue(handler._is_same_origin())

    def test_cross_origin_and_dns_rebinding_are_rejected(self):
        handler = ApexHTTPHandler.__new__(ApexHTTPHandler)
        for headers in (
            {"Host": "127.0.0.1:8080", "Origin": "https://attacker.example"},
            {"Host": "127.0.0.1:8080", "Origin": "http://127.0.0.1:9000"},
            {"Host": "evil.example:8080"},
            {"Host": "127.0.0.1.attacker.example:8080"},
            {"Host": "127.0.0.1:8080", "Origin": "null"},
        ):
            with self.subTest(headers=headers):
                handler.headers = headers
                self.assertFalse(handler._is_same_origin())

if __name__ == "__main__":
    unittest.main()
